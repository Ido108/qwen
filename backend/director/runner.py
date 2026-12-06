"""One background thread per running project (design 0.1, 17): start, pause, cancel, part rewrites at safe points,
the activity snapshot for the launcher, and resume after a restart.

The Director is not a queue job: it only enqueues ordinary jobs, so it never waits on its own child in the serial
queue. Two projects may run at once; one project never has two runners.
"""
from __future__ import annotations
import dataclasses
import logging
import os
import threading
import time
from pathlib import Path
from .project import Project, ProjectMissing
from .schemas import Activity, ActivityProject, DirectorActivity
from .steps.base import Ctx
from . import pipeline

STOPPING_WAIT = 10.0      # seconds start() waits for a pausing run to finish its step

# Tests set this to `lambda project: Ctx(...)` with stand-ins; the runner binds log and cancelled to the run.
CTX_FACTORY = None

STEP_TEXT = {
    'ingest': 'Reading the audio', 'stems': 'Separating voices and music', 'transcribe': 'Reading the words',
    'diarize': 'Finding who speaks', 'beats': 'Finding the beat', 'voice_traits': 'Listening to the voices',
    'duet': 'Listening to the singers', 'script_write': 'Writing the script', 'voice_cast': 'Choosing the voices',
    'tts': 'Recording the voices', 'refs_analysis': 'Looking at the pictures', 'classify': 'Reading the piece',
    'structure': 'Finding the sections', 'cast': 'Choosing the cast', 'design': 'Designing the characters',
    'grid': 'Planning the parts', 'coverage': 'Planning the shots', 'timing': 'Timing the shots',
    'story': 'Writing the story', 'write': 'Writing the parts', 'validate': 'Checking the parts', 'fix': 'Writing the parts',
    'compose': 'Checking the parts', 'render': 'Rendering', 'qa': 'Checking the takes', 'redo': 'Rendering again',
    'assemble': 'Joining the video', 'captions': 'Adding captions', 'deliver': 'Saving the video',
}


class _Run:
    def __init__(self, project: Project, args: dict):
        self.project = project
        self.args = args
        self.stop = threading.Event()
        self.mode: str | None = None          # 'pause' or 'cancel'
        self.dirty = threading.Event()        # an edit arrived: walk the graph once more after this pass
        self.yielding = threading.Event()     # an edit arrived while render waits on jobs: leave render, walk again
        self.activity: Activity | None = None
        self.busy_parts: set[int] = set()
        self.thread: threading.Thread | None = None


_runs: dict[str, _Run] = {}
_guard = threading.Lock()


# ---- services (the real seams, or the stand-ins of QWEN_DIRECTOR_FAKE) ------------------------------------------

class _NoLlm:
    def connected(self) -> dict[str, bool]:
        return {role: False for role in ('analyze_audio', 'plan', 'write', 'check')}

    def call_json(self, *args, **kwargs):
        from ..llm.api import LlmError
        raise LlmError('NOT_CONNECTED', 'No model is connected.')


class _NoJobs:
    def queue(self) -> dict:
        return {}

    def __getattr__(self, name):
        def unavailable(*args, **kwargs):
            raise RuntimeError('Rendering is not available in this version of the app.')
        return unavailable


class _NoStems:
    def separate(self, *args, **kwargs):
        raise pipeline.StepBlocked('audio_tools', 'Voice separation is not installed.')

    def status(self, job_id: str) -> dict:
        return {'id': job_id, 'status': 'failed'}


_services: dict | None = None
_services_lock = threading.Lock()


def _fake_services() -> dict:
    """Dev only (QWEN_DIRECTOR_FAKE=1): the test stand-ins, with a ticker that moves the fake jobs along."""
    from tests.director_fakes import FakeJobApi, FakeLlm, FakeStems
    from .project import root
    jobs = FakeJobApi(root() / '.fake-videos')
    def tick():
        while True:
            time.sleep(float(os.environ.get('QWEN_DIRECTOR_FAKE_TICK', '3')))
            jobs.tick()
    threading.Thread(target=tick, name='director-fake-jobs', daemon=True).start()
    silent = root() / '.fake-videos' / 'silence.wav'
    return {'llm': FakeLlm(), 'jobs': jobs, 'stems': FakeStems(silent, silent)}


def _production_services() -> dict:
    services = {'llm': _NoLlm(), 'jobs': _NoJobs(), 'stems': _NoStems()}
    from . import llm_client, job_api
    if hasattr(llm_client, 'RealLlmClient'):
        services['llm'] = llm_client.RealLlmClient()
    if hasattr(job_api, 'LoopbackJobApi'):
        from .. import server
        port = os.environ.get('QWEN_SERVER_PORT', '47821')
        services['jobs'] = job_api.LoopbackJobApi(f'http://127.0.0.1:{port}', server.SESSION_TOKEN)
    for module in ('stems_runtime', 'stems_cache', 'stems_worker'):
        try:
            found = getattr(__import__(f'{__package__}.analysis.{module}', fromlist=['ProductionStems']), 'ProductionStems', None)
        except ImportError:
            continue
        if found:
            services['stems'] = found()
            break
    return services


def services() -> dict:
    global _services
    with _services_lock:
        if _services is None:
            _services = _fake_services() if os.environ.get('QWEN_DIRECTOR_FAKE') == '1' else _production_services()
        return _services


def base_ctx(project: Project) -> Ctx:
    if CTX_FACTORY:
        return CTX_FACTORY(project)
    found = services()
    return Ctx(llm=found['llm'], jobs=found['jobs'], stems=found['stems'])


def jobs_queue(project: Project) -> dict:
    """The queue snapshot for the part rows (positions and steps); empty when it cannot be read."""
    try:
        return base_ctx(project).jobs.queue() or {}
    except Exception:
        return {}


# ---- part rewrites (notes with parts, border moves) --------------------------------------------------------------

def parts_text(parts: list[int]) -> str:
    """Part numbers as the page shows them (index + 1)."""
    parts = sorted({p + 1 for p in parts})
    if len(parts) == 1:
        return f'Part {parts[0]}'
    if parts == list(range(parts[0], parts[-1] + 1)):
        return f'Parts {parts[0]} to {parts[-1]}'
    return 'Parts ' + ', '.join(map(str, parts[:-1])) + f' and {parts[-1]}'


def _stub_rewrite(project: Project, parts: list[int], issue: str) -> list[int]:
    def change(script):
        for part in script.get('parts', []):
            if part['index'] in parts:
                part['writer_prompt'] = part['writer_prompt'].rstrip() + f' {issue}'
        return script
    project.update('plan/script.json', change, {'parts': []})
    return list(parts)


def rewrite_parts(project: Project, ctx: Ctx, parts: list[int], issue: str) -> list[int]:
    """WP3 fix.rewrite with the note as the issue; the stub plan gets a stub rewrite."""
    if isinstance(pipeline.STEPS['write'], pipeline.StubStep):
        done = _stub_rewrite(project, parts, issue)
    else:
        from .steps import fix
        done = list(fix.rewrite(project, ctx, parts, {i: [issue] for i in parts}) or [])
    if done:
        pipeline.record_outputs(project, 'fix', ['plan/script.json'])
    return done


def queue_part_job(project: Project, parts: list[int], issue: str, message: str | None = None,
                   rebaseline: bool = False) -> None:
    job = {'parts': sorted(set(parts)), 'issue': issue, 'message': message, 'rebaseline': rebaseline}
    project.update_state(lambda s: {**s, 'part_jobs': (s.get('part_jobs') or []) + [job]})


def _part_jobs(project: Project, run: _Run, ctx: Ctx) -> bool:
    """Runs every waiting part rewrite. Returns True when one asked to accept the new inputs of held steps."""
    rebaseline = False
    while (project.state().get('part_jobs') or []):
        if ctx.cancelled():
            return rebaseline
        job = project.state()['part_jobs'][0]
        run.busy_parts = set(job['parts'])
        run.activity = Activity(step='fix', text='Writing the parts', started_at=time.time())
        try:
            done = rewrite_parts(project, ctx, job['parts'], job['issue'])
        finally:
            run.busy_parts = set()
        if job.get('message'):
            project.mark_applied([job['message']], f'fix/{len(project.events()[0])}')
            project.add_message('director', f'{parts_text(done)} {"was" if len(done) == 1 else "were"} rewritten.'
                                if done else 'Saved for the next writing.')
        rebaseline = rebaseline or bool(job.get('rebaseline'))
        project.update_state(lambda s: {**s, 'part_jobs': (s.get('part_jobs') or [])[1:]})
    return rebaseline


# ---- the thread --------------------------------------------------------------------------------------------------

def _log(project: Project, run: _Run, event: dict) -> None:
    project.event(event)
    if event.get('type') == 'step' and event.get('state') == 'running':
        run.activity = Activity(step=event['step'], text=STEP_TEXT.get(event['step'], ''), started_at=time.time())
    elif isinstance(event.get('activity'), str) and run.activity:
        run.activity = run.activity.model_copy(update={'text': event['activity']})


def _work(run: _Run) -> None:
    project = run.project
    outcome = 'failed'
    try:
        ctx = dataclasses.replace(base_ctx(project), log=lambda event: _log(project, run, event),
                                  cancelled=lambda: run.stop.is_set() or run.yielding.is_set())
        args = run.args
        rebaseline = [False]
        def between():
            rebaseline[0] = _part_jobs(project, run, ctx) or rebaseline[0]
        while True:
            run.dirty.clear()
            run.yielding.clear()
            if project.state().get('rerender'):
                args = {**args, 'force': tuple(args.get('force', ())) + ('render',)}
            outcome = 'stopped' if ctx.cancelled() else pipeline.run(project, ctx, between=between, **args)
            if outcome == 'stopped' and run.yielding.is_set() and not run.stop.is_set():
                # Render left its wait for an edit (design 12.5: a queued job of a changed part is replaced at once,
                # Render again and notes do not wait for the whole wave): walk again from the top.
                args = {}
                continue
            if rebaseline[0] and outcome in ('done', 'waiting', 'until'):
                pipeline.rebaseline_held(project)
                rebaseline[0] = False
            args = {}
            if outcome == 'done' and (run.dirty.is_set() or project.state().get('part_jobs')):
                continue
            break
    except Exception as error:
        logging.exception('Director project %s stopped', project.id)
        project.event({'type': 'error', 'message': str(error)})
        outcome = 'failed'
    finally:
        with _guard:
            _runs.pop(project.id, None)
        if outcome == 'stopped':
            project.set_state('cancelled' if run.mode == 'cancel' else 'paused', waiting_for=None)
        elif outcome == 'done':
            project.set_state('done', waiting_for=None, blocked=None)
        elif outcome == 'until':
            project.set_state('paused', waiting_for=None)
        elif outcome == 'failed':
            project.set_state('failed', waiting_for=None)
        # 'waiting' and 'blocked' were written by the pipeline with their gate or reason.


def start(project_id: str, **args) -> bool:
    """Starts the runner. False when this project already runs (the caller answers 409). A run that was asked to
    pause or cancel and is still finishing its step is waited for a little, so Continue right after Pause works."""
    project = Project.open(project_id)
    with _guard:
        old = _runs.get(project_id)
    if old and old.stop.is_set() and old.thread:
        old.thread.join(STOPPING_WAIT)
    with _guard:
        if project_id in _runs:
            return False
        run = _Run(project, {k: v for k, v in args.items() if v})
        _runs[project_id] = run
    project.set_state('running', blocked=None, waiting_for=None)
    run.activity = Activity(step=None, text='Starting', started_at=time.time())
    run.thread = threading.Thread(target=_work, args=(run,), name=f'director-{project_id}', daemon=True)
    run.thread.start()
    return True


def kick(project_id: str) -> None:
    """An edit that the running pass should pick up: walk once more when it ends, or at once when render is only
    waiting on jobs (it stops at its next safe point and the walk starts again; open takes are adopted)."""
    with _guard:
        run = _runs.get(project_id)
    if run:
        run.dirty.set()
        if run.activity and run.activity.step == 'render':
            run.yielding.set()


def running(project_id: str) -> bool:
    with _guard:
        return project_id in _runs


def busy_parts(project_id: str) -> set[int]:
    with _guard:
        run = _runs.get(project_id)
    if not run:
        return set()
    if run.activity and run.activity.step in ('story', 'write'):
        return {-1}            # the whole plan is being written
    return set(run.busy_parts)


def live_activity(project_id: str) -> Activity | None:
    with _guard:
        run = _runs.get(project_id)
    return run.activity if run else None


def stop(project_id: str, mode: str, wait: float = 5.0) -> bool:
    with _guard:
        run = _runs.get(project_id)
    if not run:
        return False
    run.mode = mode
    run.stop.set()
    if run.thread and wait:
        run.thread.join(wait)
    return True


def wait(project_id: str, timeout: float = 30.0) -> None:
    with _guard:
        run = _runs.get(project_id)
    if run and run.thread:
        run.thread.join(timeout)


def cancel_jobs(project: Project) -> list[str]:
    """Cancels the project's own open jobs, recorded as cancelled by the Director (never resubmitted by a mistake
    taken for Ido's cancel)."""
    if not isinstance(pipeline.STEPS['render'], pipeline.StubStep):
        from .render import submit
        return submit.cancel_open(project, base_ctx(project))
    jobs = base_ctx(project).jobs
    cancelled = []
    for key, takes in project.takes().items():
        for take in takes:
            if take['status'] in ('submitting', 'queued', 'running') and take.get('job_id'):
                try:
                    jobs.cancel(take['job_id'])
                except Exception:
                    logging.warning('Director could not cancel job %s', take['job_id'])
                    continue
                cancelled.append(take['job_id'])
                def change(data, key=key, number=take['take']):
                    for item in data.get(key, []):
                        if item['take'] == number:
                            item.update(status='cancelled', cancelled_by='director')
                    return data
                project.update_takes(change)
    return cancelled


def activity() -> dict:
    """The `director` field of GET /api/activity: projects that analyze, write, render or assemble right now."""
    with _guard:
        runs = list(_runs.values())
    projects = []
    for run in runs:
        try:
            if run.project.manifest().state != 'running':
                continue
            projects.append(ActivityProject(id=run.project.id, title=run.project.input.title,
                                            step=run.activity.step if run.activity else None))
        except (OSError, ValueError):
            continue
    return DirectorActivity(running=len(projects), projects=projects).model_dump()


def _wait_for_server(timeout: float = 120.0) -> None:
    import httpx
    port = os.environ.get('QWEN_SERVER_PORT', '47821')
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(f'http://127.0.0.1:{port}/api/health', timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)


def resume_all_on_startup(background: bool = True) -> None:
    """Starts again every project that was running when the app closed; done steps are skipped by hash and open
    takes are adopted by the render step (design 17)."""
    def resume():
        projects = []
        for project in Project.all():
            try:
                if project.manifest().state == 'running':
                    projects.append(project.id)
            except (OSError, ValueError):
                continue
        if not projects:
            return
        if background and CTX_FACTORY is None:
            _wait_for_server()      # the render step talks to this server over HTTP
        for project_id in projects:
            try:
                project = Project.open(project_id)
                project.set_state('paused')     # start() moves it to running again
                start(project_id)
            except (ProjectMissing, OSError, ValueError):
                logging.exception('Could not resume Director project %s', project_id)
    if background:
        threading.Thread(target=resume, name='director-resume', daemon=True).start()
    else:
        resume()
