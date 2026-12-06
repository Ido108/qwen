"""Watching the open takes through GET /api/jobs/{id} (design 12.5): retries, user cancels, finished videos."""
from __future__ import annotations
import time
from ..job_api import JobApiError
from . import estimate, files, submit

POLL_SECONDS = 10
sleep = time.sleep          # tests replace it with the fake queue's tick
NOT_SAVED = submit.NOT_SAVED


def open_takes(p) -> list[tuple[int, int]]:
    return [(int(key), take['take']) for key, history in files.takes(p).items() for take in history
            if take['status'] in submit.OPEN]


def update(p, ctx, index: int, number: int) -> None:
    """One take: adopt a cut-off submission, follow its job, retry a failure once, then a new take with a new seed,
    then the part needs Ido."""
    if files.takes(p)[str(index)][number - 1]['status'] == 'submitting':
        submit.adopt_or_resubmit(p, ctx, index, number)
    follow = None
    with files.lock(p):
        data = files.takes(p)
        history = data[str(index)]
        take = history[number - 1]
        if take['status'] not in submit.OPEN:
            return
        try:
            job = ctx.jobs.job(take['job_id'])
        except (KeyError, JobApiError) as error:
            if getattr(error, 'status', 404) != 404:
                raise           # the server did not answer: the take stays open for the next poll
            job = {'status': 'failed', 'message': NOT_SAVED}
        status = job['status']
        if status == 'succeeded':
            try:
                video = ctx.jobs.video_path(job)
            except JobApiError as error:
                if error.status != 404:
                    raise
                status, job = 'failed', {'status': 'failed', 'message': NOT_SAVED}
        if status in ('queued', 'running'):
            if take['status'] == status:
                return
            take.update(status=status, started_at=job.get('started_at') or take['started_at'])
        elif status == 'succeeded':
            take.update(status='succeeded', video_path=str(video),
                        started_at=job.get('started_at') or take['started_at'],
                        finished_at=job.get('finished_at') or ctx.clock())
            estimate.learn(take, job)
            ctx.log({'event': 'take_finished', 'part': index, 'take': number, 'job_id': take['job_id']})
        elif status == 'cancelled':
            take.update(status='cancelled', cancelled_by=take.get('cancelled_by') or 'user',
                        finished_at=job.get('finished_at') or ctx.clock())
            ctx.log({'event': 'take_cancelled', 'part': index, 'take': number, 'by': take['cancelled_by']})
        else:
            previous = take.setdefault('previous_job_ids', [])
            message, new_id = job.get('message', ''), None
            if not previous and message != NOT_SAVED:
                # One retry with the same seed (the server reuses the request), also after the app closed.
                try:
                    new_id = ctx.jobs.retry(take['job_id'])
                except (KeyError, JobApiError) as error:
                    if getattr(error, 'status', 404) >= 500:
                        raise
                    message = getattr(error, 'detail', None) or message   # the server refused the retry
            if new_id:
                previous.append(take['job_id'])
                take.update(job_id=new_id, status='queued')
                ctx.log({'event': 'job_retried', 'part': index, 'take': number, 'job_id': new_id})
            else:
                take.update(status='failed', message=message, finished_at=ctx.clock())
                failed = 0          # failed renders in a row at the end of the history, this one included
                for t in reversed(history):
                    if t['status'] != 'failed' or not t.get('job_id'):
                        break
                    failed += 1
                pinned = next((x.pinned_take for x in files.script(p).parts if x.index == index), None)
                follow = 'new' if failed < 2 and pinned is None else 'needs_you'
                ctx.log({'event': 'take_failed', 'part': index, 'take': number, 'message': take['message']})
        files.save_takes(p, data)
    if follow == 'new':
        submit.submit_take(p, ctx, index, 'filler' if take.get('reason') == 'filler' else 'failure')
    elif follow == 'needs_you':
        submit.set_needs_you(p, index, take['message'] or 'This part could not be rendered.')


def poll_once(p, ctx) -> int:
    """Update every open take once; returns how many stay open."""
    for index, number in open_takes(p):
        update(p, ctx, index, number)
    return len(open_takes(p))


def wait_all(p, ctx) -> None:
    """Poll every 10 s until no take is open. Pause or cancel stops at this safe point (InterruptedError); the jobs
    go on in the queue and the next run picks them up."""
    while poll_once(p, ctx):
        if ctx.cancelled():
            raise InterruptedError('Stopped while parts are rendering.')
        sleep(POLL_SECONDS)
