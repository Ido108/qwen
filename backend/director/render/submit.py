"""Takes: payloads (12.4), submission written before the POST, waves and the re-render policy (12.5), adoption of a
take cut off between the write and the POST (17), cancelling and Ido's Render again."""
from __future__ import annotations
import math
import shutil
from pathlib import Path
from ..job_api import JobApiError
from ..plan import composer
from ..schemas import Grid, ScriptPart, Words
from ..steps.base import canonical_json, sha256_bytes
from . import RenderBlocked, files, keyframes, lineup, pieces

OPEN = ('submitting', 'queued', 'running')
ENDPOINTS = {'multi-reference': '/api/multi-reference/generate', 'video': '/api/video/generate'}
GB = 1024 ** 3
NOT_SAVED = 'This generation is no longer saved.'


def videos_dir() -> Path:
    from ...common import VIDEOS_DIR
    return VIDEOS_DIR


def free_bytes(folder: Path) -> int:
    return shutil.disk_usage(folder).free


def seed_for(p, index: int, take: int) -> int:
    return files.seed_base(p) + index * 10 + take


def preview_order(grid: Grid) -> list[int]:
    """First impressions early: part 0, the first chorus (or the first speech part), the last part, then by index."""
    parts = grid.parts
    if not parts:
        return []
    middle = next((x.index for x in parts if x.section == 'chorus'), None)
    if middle is None:
        middle = next((x.index for x in parts if x.kind == 'speech'), None)
    order = list(dict.fromkeys(i for i in (parts[0].index, middle, parts[-1].index) if i is not None))
    return order + [x.index for x in parts if x.index not in order]


def cancelled_by_user(history: list[dict]) -> bool:
    return bool(history) and history[-1].get('cancelled_by') == 'user'


def needs_new_take(part: ScriptPart, history: list[dict]) -> str | None:
    """Why a wave gives this part a new take: 'first' (no take yet), 'prompt' (its prompt changed while the job was
    still queued, or the job failed), 'resubmit' (the server refused the last POST for a reason that is gone, or the
    Director cancelled the last job: a project cancel, then Run again). A running or finished take is never replaced
    by a prompt change; a part Ido cancelled or pinned never gets one."""
    if not part.validation.ok or part.needs_rewrite or part.pinned_take is not None or not part.final_prompt:
        return None
    if not history:
        return 'first'
    last = history[-1]
    if cancelled_by_user(history):
        return None
    if last['status'] == 'cancelled':
        return 'resubmit' if last['final_prompt_hash'] == part.final_prompt_hash else 'prompt'
    if last['final_prompt_hash'] == part.final_prompt_hash:
        return 'resubmit' if last['status'] == 'failed' and not last.get('job_id') and last.get('blocked') else None
    if last['status'] in ('queued', 'failed'):
        return 'prompt'
    return None


def other_audio(p, ctx, part: ScriptPart, history: list[dict]) -> str | None:
    """'prompt' when the last take was made for another stretch of the song (the grid moved after a plan rewrite):
    its prompt differs and its audio guide is not the part's guide now, so its picture and lips belong elsewhere."""
    if not history or not part.final_prompt or part.pinned_take is not None or cancelled_by_user(history):
        return None
    last = history[-1]
    if (last.get('final_prompt_hash') == part.final_prompt_hash or last.get('reason') == 'filler'
            or last['status'] not in ('succeeded', 'running', 'queued') or not last.get('audio_upload')):
        return None
    gpart = next((x for x in files.grid(p).parts if x.index == part.index), None)
    if gpart is None:
        return None
    if last.get('frames') != gpart.render:
        return 'prompt'
    piece = pieces.audio_piece(p, gpart, part.audio_source, ctx.ffmpeg, quiet_of(p, part, gpart))
    record = files.read(p, 'pieces/uploads.json', {}).get(pieces.file_hash(piece))
    return 'prompt' if not record or record.get('id') != last['audio_upload'] else None


def quiet_of(p, part: ScriptPart, gpart) -> list[tuple[float, float]]:
    """The pauses and held notes inside the singing of a lip sync part: such a part hears only the voice
    (pieces.audio_piece, composer.word_pauses)."""
    if not part.lipsync or part.audio_source in ('silence', 'music'):
        return []
    data = files.read(p, 'analysis/words.json', None)
    if not data:
        return []
    words = Words.model_validate(data).words
    return composer.word_pauses(words, gpart.start, gpart.render / 24)


def _filler_prompt(part: ScriptPart, prefix: str) -> str:
    place = part.setting or 'the place of this scene'
    return (f'{prefix}One wide shot of {place}, with no people and no animals in view, the camera drifts slowly. '
            'No logos, no text, no letters anywhere.')


def payload_for(p, ctx, index: int, take: int, reason: str, first_frame: str | None = None) -> dict:
    """{kind, endpoint, payload, audio_upload, ref_uploads, ref_files, final_prompt_hash} of a new take. `first_frame`:
    the drawn first frame of the keyframe technique (keyframes.first_frame)."""
    script, grid, options, inp = files.script(p), files.grid(p), files.options(p), files.project_input(p)
    part = next(x for x in script.parts if x.index == index)
    gpart = next(x for x in grid.parts if x.index == index)
    filler = reason == 'filler'
    prompt = _filler_prompt(part, script.style.prefix) if filler else part.final_prompt
    guide = None
    if not (inp.audio is None and options.voice_mode == 'model'):
        piece = pieces.audio_piece(p, gpart, 'music' if filler else part.audio_source, ctx.ffmpeg,
                                   [] if filler else quiet_of(p, part, gpart))
        guide = pieces.upload(p, ctx.jobs, piece, f'{inp.title or "Director"} part {index + 1:02d}.wav',
                              'pieces/uploads.json', 'audio')['id']
    common = {'prompt': prompt, 'width': options.width, 'height': options.height, 'frames': gpart.render,
              'seed': seed_for(p, index, take), 'randomize_seed': False, 'quality': options.quality,
              'steps': options.steps, 'audio': True, 'audio_guide': guide, 'audio_length': False,
              'output_dir': str(videos_dir())}
    ref_files, ref_uploads = [], []
    if first_frame:
        kind = 'video'
        payload = {'workflow': 'create', 'model_id': options.t2v_model, 'mode': 'image', 'first_frame': first_frame,
                   'last_frame': None, 'enhance': False, 'loras': [], **common,
                   'prompt': keyframes.video_prompt(prompt)}
    elif part.engine == 'ref2va' and not filler:
        reference = part.reference
        if not reference or not reference.files or not all(files.path(p, f).is_file() for f in reference.files):
            reference = lineup.part_reference(p, part, files.cast(p), options)
        ref_files = reference.files
        ref_uploads = [pieces.upload(p, ctx.jobs, files.path(p, f), Path(f).name, 'refs/uploads.json', 'image')['id']
                       for f in ref_files]
        kind = 'multi-reference'
        payload = {'model_id': options.ref_model, 'image_labels': reference.image_labels,
                   'reference_images': ref_uploads, 'audio_references': [], 'fps': 24, **common}
        if part.first_frame:
            payload['first_frame'] = part.first_frame
    else:
        kind = 'video'
        # a filler (a place with no people) of a piece with only character parts runs on the chosen reference model
        payload = {'workflow': 'create', 'model_id': options.t2v_model or options.ref_model, 'mode': 'text',
                   'first_frame': None,
                   'last_frame': None, 'enhance': False, 'loras': [], **common}
    return {'kind': kind, 'endpoint': ENDPOINTS[kind], 'payload': payload, 'audio_upload': guide,
            'ref_uploads': ref_uploads, 'ref_files': ref_files,
            'final_prompt_hash': sha256_bytes(prompt.encode()) if filler else part.final_prompt_hash}


def _post(ctx, kind: str, payload: dict) -> str:
    return ctx.jobs.submit_reference(payload) if kind == 'multi-reference' else ctx.jobs.submit_video(payload)


def _post_take(p, ctx, data: dict, index: int, take: dict) -> str | None:
    """POST a take that is written as `submitting`; its job id, or None when the server refused it (the take is then
    failed with the server's message and the part needs Ido). A 503 (the cloud endpoint is not ready) blocks the
    project and the part is submitted again later."""
    try:
        job_id = _post(ctx, take['kind'], take['payload'])
    except (JobApiError, ValueError) as error:
        status = getattr(error, 'status', 400)
        take.update(status='failed', message=getattr(error, 'detail', str(error)), blocked=status == 503,
                    finished_at=ctx.clock())
        files.save_takes(p, data)
        ctx.log({'event': 'submit_failed', 'part': index, 'take': take['take'], 'message': take['message']})
        if status == 503:
            raise RenderBlocked('app_rendering_cloud', take['message'])
        set_needs_you(p, index, take['message'])
        return None
    take.update(job_id=job_id, status='queued')
    files.save_takes(p, data)
    return job_id


def submit_take(p, ctx, index: int, reason: str) -> int:
    """Append a take as `submitting` with its full payload and write takes.json BEFORE the POST; then its job id.
    A refused POST marks the take failed with the server's message (the part then needs Ido); a 503 (the cloud
    endpoint is not ready) blocks the project."""
    own = next((x.first_frame for x in files.script(p).parts if x.index == index), None) if reason != 'filler' else None
    try:
        # outside the lock: it waits until the image model drew the frame (none is drawn for Ido's own picture)
        first_frame = own if own and keyframes.used(files.options(p)) else keyframes.first_frame(p, ctx, index, reason)
    except keyframes.KeyframeFailed as error:
        set_needs_you(p, index, str(error))
        ctx.log({'event': 'keyframe_failed', 'part': index, 'message': str(error)})
        return len(files.takes(p).get(str(index), []))
    with files.lock(p):
        data = files.takes(p)
        history = data.setdefault(str(index), [])
        number = len(history) + 1
        built = payload_for(p, ctx, index, number, reason, first_frame)
        take = {'take': number, 'status': 'submitting', 'job_id': None, 'kind': built['kind'],
                'endpoint': built['endpoint'], 'payload': built['payload'], 'seed': built['payload']['seed'],
                'payload_hash': sha256_bytes(canonical_json(built['payload']).encode()),
                'final_prompt_hash': built['final_prompt_hash'], 'plan_revision': getattr(p, 'revision', 0),
                'audio_upload': built['audio_upload'], 'ref_uploads': built['ref_uploads'],
                'ref_files': built['ref_files'], 'video_path': None, 'frames': built['payload']['frames'],
                'submitted_at': ctx.clock(), 'started_at': 0.0, 'finished_at': 0.0, 'cancelled_by': None,
                'checks': None, 'qa': None, 'accepted_by_user': False, 'chosen': False, 'reason': reason}
        history.append(take)
        files.save_takes(p, data)
        if reason == 'filler':
            state = files.state(p)
            files.part_state(state, index)['filler_take'] = number
            files.save_state(p, state)
        job_id = _post_take(p, ctx, data, index, take)
        if job_id is None:
            return number
        state = files.state(p)
        part_state = files.part_state(state, index)
        if part_state.pop('needs_you', None) is not None:
            files.save_state(p, state)
    ctx.log({'event': 'job_submitted', 'part': index, 'take': number, 'job_id': job_id, 'reason': reason})
    return number


def set_needs_you(p, index: int, message: str) -> None:
    with files.lock(p):
        state = files.state(p)
        files.part_state(state, index)['needs_you'] = message
        files.save_state(p, state)


def check_disk(p) -> None:
    """1 GB free in the videos folder per 20 parts (design 17)."""
    parts = len(files.grid(p).parts)
    need = max(1, math.ceil(parts / 20)) * GB
    folder = videos_dir()
    folder.mkdir(parents=True, exist_ok=True)
    if free_bytes(folder) < need:
        raise RenderBlocked('disk_space', f'The videos drive needs at least {need // GB} GB of free space.')


def missing_models(options, script) -> list[str]:
    """The models a render of this script needs that Ido has not chosen (none is chosen for him)."""
    people = any(x.engine == 'ref2va' for x in script.parts)
    if keyframes.used(options):
        need = [('image_model', 'the image model for the first frames'), ('t2v_model', 'the video model')]
    else:
        need = [('ref_model', 'the video model for the parts with characters')] if people else []
        if not people or any(x.engine != 'ref2va' for x in script.parts):
            need.append(('t2v_model', 'the video model for the parts without characters'))
    return [label for key, label in need if not getattr(options, key)]


def check_models(p, script) -> None:
    missing = missing_models(files.options(p), script)
    if missing:
        raise RenderBlocked('choose_model', f'Choose {" and ".join(missing)}, then continue.')


def _job_status(ctx, job_id: str) -> str | None:
    """The job's status, None when the server no longer has it (404)."""
    try:
        return ctx.jobs.job(job_id)['status']
    except (KeyError, JobApiError) as error:
        if getattr(error, 'status', 404) != 404:
            raise
        return None


def submit_wave(p, ctx, indexes: list[int] | None = None) -> list[int]:
    """Every part that needs a take, all at once, in the preview order. A queued job whose prompt changed is
    cancelled (cancelled_by: director) and submitted again."""
    check_disk(p)
    script = files.script(p)
    parts = {x.index: x for x in script.parts}
    check_models(p, script)
    submitted = []
    if keyframes.used(files.options(p)):
        keyframes.queue_all(p, ctx, [i for i in preview_order(files.grid(p)) if i in parts and
                                     (indexes is None or i in indexes) and
                                     needs_new_take(parts[i], files.takes(p).get(str(i), [])) is not None])
    for index in preview_order(files.grid(p)):
        if (indexes is not None and index not in indexes) or index not in parts:
            continue
        if ctx.cancelled():
            break
        history = files.takes(p).get(str(index), [])
        why = needs_new_take(parts[index], history) or other_audio(p, ctx, parts[index], history)
        if why is None:
            continue
        last = history[-1] if history else None
        if last and last['status'] == 'queued':
            current = _job_status(ctx, last['job_id'])
            if current not in ('queued', None):
                continue        # it started meanwhile: a running take is never cancelled by a prompt change
            if current:
                ctx.jobs.cancel(last['job_id'])
            with files.lock(p):
                data = files.takes(p)
                data[str(index)][-1].update(**({'status': 'cancelled', 'cancelled_by': 'director'} if current else
                                               {'status': 'failed', 'message': NOT_SAVED}), finished_at=ctx.clock())
                files.save_takes(p, data)
        submit_take(p, ctx, index, why)
        submitted.append(index)
    return submitted


def find_job(ctx, take: dict) -> dict | None:
    """The job of a take that was cut off between its write and its POST: same seed, model, frames and output folder
    in the queue or the history (the prompt is not compared: the server rewrites @Image mentions)."""
    payload = take['payload']
    folder = Path(payload['output_dir']).resolve()
    queue = ctx.jobs.queue()
    candidates = ([queue['active']] if queue.get('active') else []) + queue.get('pending', []) + \
        queue.get('recent', []) + ctx.jobs.history(take['kind'])
    for job in candidates:
        request = job.get('request') or {}
        if (job.get('kind') == take['kind'] and request.get('seed') == take['seed']
                and request.get('model_id') == payload['model_id'] and request.get('frames') == payload['frames']
                and request.get('output_dir') and Path(request['output_dir']).resolve() == folder):
            return job
    return None


def adopt_or_resubmit(p, ctx, index: int, number: int) -> None:
    with files.lock(p):
        data = files.takes(p)
        take = data[str(index)][number - 1]
        if take['status'] != 'submitting' or take.get('job_id'):
            return
        job = find_job(ctx, take)
        if job:
            take.update(job_id=job['id'], status='queued')
            files.save_takes(p, data)
            event = {'event': 'take_adopted', 'part': index, 'take': number, 'job_id': job['id']}
        elif _post_take(p, ctx, data, index, take):
            event = {'event': 'job_submitted', 'part': index, 'take': number, 'job_id': take['job_id'],
                     'reason': 'resume'}
        else:
            return
    ctx.log(event)


def cancel_open(p, ctx) -> list[str]:
    """Cancel the project: its queued and running jobs, recorded as cancelled by the Director."""
    cancelled = []
    with files.lock(p):
        data = files.takes(p)
        for history in data.values():
            for take in history:
                if take['status'] in ('queued', 'running') and take.get('job_id'):
                    try:
                        ctx.jobs.cancel(take['job_id'])
                    except JobApiError as error:
                        if error.status != 404:
                            raise
                    if _job_status(ctx, take['job_id']) in ('succeeded', 'failed'):
                        continue        # it ended before the cancel: the next poll keeps a finished take
                    take.update(status='cancelled', cancelled_by='director', finished_at=ctx.clock())
                    cancelled.append(take['job_id'])
        files.save_takes(p, data)
    return cancelled


def rerender(p, ctx, index: int, reason: str | None = None) -> int:
    """Ido's Render again: always a new take, outside the QA budget, also for a part he cancelled or pinned."""
    number = submit_take(p, ctx, index, 'user')
    ctx.log({'event': 'rerender', 'part': index, 'take': number, 'note': reason})
    return number
