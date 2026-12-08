"""HTTP API of the Director (design 6): /api/director/*, behind the app's local-only middleware and its session
token on every mutation. Errors: 404 "This project is not saved.", 409 when the Director is busy with a part,
400 with the validation text."""
from __future__ import annotations
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import imageio_ffmpeg
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError
from .. import common
from . import pipeline, runner
from .project import (Project, ProjectMissing, has_hard_problem, parts_view, project_view, root, snap_render, summary,
                      trash)
from .schemas import (ApproveBody, BorderBody, BorderEdit, CancelBody, CancelResponse, CastBody, CastEdit,
                      CreateProjectBody, CreatedProject, DirectorSettings, DirectorSettingsBody, EventsResponse, Grid,
                      MessageBody, MessageRef, MessageResponse, Options, PartBody, PartEdit, PartResponse,
                      PatchProjectBody, PickBody, ProjectList, ProjectView, RerenderBody, RerenderResponse,
                      RewriteBody, RunBody, SectionsBody, SpeakersBody, StateResponse, SwapBody, SwapResponse, TakeBody)

router = APIRouter(prefix='/api/director')
NOT_SAVED = 'This project is not saved.'
BUSY = 'The Director is busy with this part. Pause it first.'
NO_PLACE = 'Choose a place nearer a pause or a beat.'
NO_STORE = {'Cache-Control': 'no-store'}


def _project(project_id: str) -> Project:
    try:
        return Project.open(project_id)
    except ProjectMissing:
        raise HTTPException(404, NOT_SAVED)


def _view(project: Project, full: bool = False) -> ProjectView:
    takes = project.takes()
    open_job = any(t['status'] in ('submitting', 'queued', 'running') for items in takes.values() for t in items)
    return project_view(project, full, runner.live_activity(project.id), runner.jobs_queue(project) if open_job else None)


def _part(project: Project, index: int):
    found = next((p for p in parts_view(project, runner.jobs_queue(project)) if p.index == index), None)
    if found is None:
        raise HTTPException(404, 'This part is not in the plan.')
    return found


def _busy(project: Project, *indexes: int) -> None:
    busy = runner.busy_parts(project.id)
    if -1 in busy or busy & set(indexes):
        raise HTTPException(409, BUSY)


def _continue(project: Project) -> None:
    """A change that needs writing: picked up by the running pass, or a new pass when the project waits or is done."""
    if runner.running(project.id):
        runner.kick(project.id)
    elif project.manifest().state in ('waiting', 'done'):
        runner.start(project.id)


def _mark(project: Project, indexes, kind: str) -> None:
    """needs_rewrite lasts until the part's prompt changes; outdated until the part gets a new take."""
    script = {p['index']: p for p in (project.read('plan/script.json') or {}).get('parts', [])}
    value_for = lambda i: script.get(i, {}).get('final_prompt_hash', '') if kind == 'needs_rewrite' else time.time()
    def change(state):
        marks = state.get('marks') or {}
        for index in indexes:
            marks[str(index)] = {**marks.get(str(index), {}), kind: value_for(index)}
        return {**state, 'marks': marks}
    if indexes:
        project.update_state(change)


def _grid_parts(project: Project) -> list[dict]:
    return (project.view('plan/grid.json') or {}).get('parts', [])


def _parts_between(project: Project, start: float, end: float) -> list[int]:
    return [p['index'] for p in _grid_parts(project) if p['start'] < end and p['end'] > start]


# ---- projects ---------------------------------------------------------------------------------------------------

@router.post('/projects', status_code=201, response_model=CreatedProject)
def create_project(body: CreateProjectBody):
    project = Project.create(body)
    manifest = project.manifest()
    return CreatedProject(id=project.id, state=manifest.state, revision=manifest.revision)


@router.get('/projects', response_model=ProjectList)
def list_projects(limit: int = Query(20, ge=1, le=200)):
    found = []
    for project in Project.all():
        try:
            found.append(summary(project))
        except (OSError, ValueError, ValidationError):
            continue
    found.sort(key=lambda s: s.created_at, reverse=True)
    return ProjectList(projects=found[:limit])


@router.get('/projects/{project_id}', response_model=ProjectView, response_model_by_alias=True)
def get_project(project_id: str, since_revision: int | None = None, full: bool = False,
                analysis_revision: int | None = None):
    project = _project(project_id)
    manifest = project.manifest()
    if since_revision is not None and manifest.revision == since_revision:
        return Response(status_code=204, headers=NO_STORE)
    full = full or (analysis_revision is not None and analysis_revision != manifest.analysis_revision)
    return _view(project, full)


@router.patch('/projects/{project_id}', response_model=ProjectView, response_model_by_alias=True)
def patch_project(project_id: str, body: PatchProjectBody):
    project = _project(project_id)
    value = project.input
    update = {key: getattr(body, key) for key in ('title', 'brief', 'exact_words') if getattr(body, key) is not None}
    options = value.options.model_dump(by_alias=True)
    if body.options:
        options.update(body.options)
    if body.stop_after:
        options['stop_after'] = body.stop_after
    try:
        update['options'] = Options.model_validate(options)
    except ValidationError as error:
        raise HTTPException(400, str(error))
    project.save_input(value.model_copy(update=update))
    manifest = project.manifest()
    # A project waiting at a gate that the new stop_after removes goes on at once (design 3.4).
    if manifest.state == 'waiting' and manifest.waiting_for and not pipeline.gate_needed(manifest.waiting_for, project):
        runner.start(project.id)
    return _view(project)


@router.delete('/projects/{project_id}')
def delete_project(project_id: str):
    project = _project(project_id)
    if runner.running(project.id):
        raise HTTPException(409, 'Pause the project before deleting it.')
    trash(project)
    return {'ok': True}


# ---- running ----------------------------------------------------------------------------------------------------

@router.post('/projects/{project_id}/run', status_code=202, response_model=StateResponse)
def run_project(project_id: str, body: RunBody | None = None):
    project = _project(project_id)
    body = body or RunBody()
    if not runner.start(project.id, until=body.until, only=body.only, start=body.from_):
        raise HTTPException(409, 'The Director is already working on this project.')
    return StateResponse(state='running')


@router.post('/projects/{project_id}/pause', response_model=StateResponse)
def pause_project(project_id: str):
    project = _project(project_id)
    if runner.stop(project.id, 'pause', wait=0):
        project.set_state('paused', waiting_for=None)
        return StateResponse(state='paused')
    return StateResponse(state=project.manifest().state)


@router.post('/projects/{project_id}/cancel', response_model=CancelResponse)
def cancel_project(project_id: str, body: CancelBody | None = None):
    project = _project(project_id)
    runner.stop(project.id, 'cancel', wait=2)
    cancelled = runner.cancel_jobs(project) if (body or CancelBody()).cancel_jobs else []
    project.set_state('cancelled', waiting_for=None)
    project.event({'type': 'cancelled', 'jobs': cancelled})
    return CancelResponse(cancelled_jobs=cancelled)


@router.post('/projects/{project_id}/approve', response_model=StateResponse)
def approve(project_id: str, body: ApproveBody):
    project = _project(project_id)
    project.update_state(lambda s: {**s, 'approved': {**(s.get('approved') or {}), body.gate: time.time()}})
    project.event({'type': 'approved', 'gate': body.gate})
    manifest = project.manifest()
    if manifest.state == 'waiting' and manifest.waiting_for == body.gate:
        runner.start(project.id)
        return StateResponse(state='running')
    return StateResponse(state=manifest.state)


@router.post('/projects/{project_id}/plan/rewrite', status_code=202, response_model=StateResponse)
def rewrite_plan(project_id: str, body: RewriteBody):
    project = _project(project_id)
    if runner.running(project.id):
        raise HTTPException(409, BUSY)
    if body.note and body.note.strip():
        project.add_message('user', body.note.strip())

    def change(edits, extra):
        for key, part in list(edits.parts.items()):
            if part.locked and body.keep_locked:
                continue
            kept = {k: v for k, v in part.model_dump(exclude_unset=True).items() if k not in ('writer_prompt', 'locked')}
            edits.parts[key] = PartEdit.model_validate(kept)
    project.update_edits(change)
    if project.input.options.stop_after != 'never':
        project.update_state(lambda s: {**s, 'approved': {k: v for k, v in (s.get('approved') or {}).items() if k != 'approve_render'}})
    runner.start(project.id, release=True, force=('story', 'write'))
    return StateResponse(state='running')


# ---- analysis and cast edits ----------------------------------------------------------------------------------

@router.put('/projects/{project_id}/speakers', response_model=ProjectView, response_model_by_alias=True)
def put_speakers(project_id: str, body: SpeakersBody):
    project = _project(project_id)
    raw = project.read('analysis/speakers.json') or {}
    suggested = {(s['from'], s['into']) for s in (raw.get('suggestions') or {}).get('speaker_merges', [])}
    lines = {line.id: line for line in project.lines()}
    for merge in body.merges or []:
        if (merge.from_, merge.into) not in suggested:
            raise HTTPException(400, 'Only a suggested merge can be accepted.')
    changed = [item.line for item in (body.line_speaker or []) + (body.line_voice or [])]
    if any(line not in lines for line in changed):
        raise HTTPException(400, 'This line is not in the transcript.')

    def change(edits, extra):
        edits.speakers.renames.update(body.renames or {})
        edits.speakers.line_speaker.update({item.line: item.speaker for item in body.line_speaker or []})
        edits.speakers.line_voice.update({item.line: item.voice for item in body.line_voice or []})
        known = {(m.from_, m.into) for m in edits.speakers.merges_accepted}
        edits.speakers.merges_accepted += [m for m in body.merges or [] if (m.from_, m.into) not in known]
    project.update_edits(change)
    merged = {m.from_ for m in body.merges or []}
    touched = {i for line in changed for i in _parts_between(project, lines[line].start, lines[line].end)}
    touched |= {i for line in lines.values() if line.speaker in merged for i in _parts_between(project, line.start, line.end)}
    if project.exists('plan/script.json'):
        _mark(project, sorted(touched), 'needs_rewrite')
    if changed or merged:
        runner.kick(project.id)
    return _view(project)


@router.put('/projects/{project_id}/sections', response_model=ProjectView, response_model_by_alias=True)
def put_sections(project_id: str, body: SectionsBody):
    project = _project(project_id)
    sections = sorted(body.sections, key=lambda s: s.start)
    if any(s.end <= s.start for s in sections):
        raise HTTPException(400, 'A section must end after it starts.')
    before = {round(s['start'], 3) for s in (project.view('analysis/structure.json') or {}).get('sections', [])}
    project.update_edits(lambda edits, extra: setattr(edits, 'sections', sections))
    changed = before ^ {round(s.start, 3) for s in sections}
    if project.takes():
        _mark(project, sorted({i for t in changed for i in _parts_between(project, t - 0.05, t + 0.05)}), 'needs_rewrite')
    runner.kick(project.id)
    return _view(project)


@router.put('/projects/{project_id}/cast')
def put_cast(project_id: str, body: CastBody):
    project = _project(project_id)
    known = {c['id'] for c in (project.read('plan/cast.json') or {}).get('characters', [])}
    look_keys = {'image_ids', 'look', 'wardrobe', 'identity_marks', 'height_px', 'gender', 'age'}
    changed = []
    for patch in body.characters:
        if patch.id not in known:
            raise HTTPException(400, f'{patch.id} is not in the cast.')
        if look_keys & patch.model_fields_set:
            changed.append(patch.id)

    def change(edits, extra):
        for patch in body.characters:
            sent = patch.model_dump(exclude_unset=True, exclude={'id'})
            old = edits.cast[patch.id].model_dump(exclude_unset=True) if patch.id in edits.cast else {}
            edits.cast[patch.id] = CastEdit.model_validate({**old, **sent})
        if body.speaker_map is not None:
            extra['speaker_map'] = {**extra.get('speaker_map', {}), **body.speaker_map}
    project.update_edits(change)
    script = (project.view('plan/script.json') or {}).get('parts', [])
    _mark(project, [p['index'] for p in script if set(p.get('cast', [])) & set(changed)], 'outdated')
    runner.kick(project.id)
    return {'cast': project.view('plan/cast.json')}


@router.post('/projects/{project_id}/cast/{char_id}/pick', response_model=ProjectView, response_model_by_alias=True)
def pick_design(project_id: str, char_id: str, body: PickBody):
    project = _project(project_id)
    if char_id not in {c['id'] for c in (project.read('plan/cast.json') or {}).get('characters', [])}:
        raise HTTPException(404, 'This character is not in the cast.')
    if body.image_id is not None:
        _upload_path(body.image_id)
        return _set_picture(project, char_id, body.image_id, None)
    if not re.fullmatch(r'[0-9a-f]{32}', body.job_id or ''):
        raise HTTPException(400, 'This design is not saved.')
    status = common.read_json(common.JOBS_DIR / body.job_id / 'status.json') if (common.JOBS_DIR / body.job_id / 'status.json').is_file() else {}
    image = Path(status.get('output_path') or '')
    if status.get('status') != 'succeeded' or not image.is_file():
        raise HTTPException(400, 'This design is not saved.')
    # Created characters keep the design reference, so the People person no longer drives the render (store.cast_of).
    image_id = (f'design:{body.job_id}' if project.input.options.create_characters
                else runner.base_ctx(project).jobs.upload_image(image)['id'])
    return _set_picture(project, char_id, image_id, body.job_id)


def _upload_path(image_id: str) -> Path:
    try:
        path = common.resolve_image(image_id)
    except (ValueError, OSError):
        path = None
    if not path or not Path(path).is_file():
        raise HTTPException(400, 'This picture is not saved.')
    return Path(path)


def _set_picture(project: Project, char_id: str, image_id: str, job_id: str | None) -> ProjectView:
    def change(edits, extra):
        old = edits.cast[char_id].model_dump(exclude_unset=True) if char_id in edits.cast else {}
        edits.cast[char_id] = CastEdit.model_validate({**old, 'image_ids': [image_id]})
    project.update_edits(change)
    project.update_state(lambda s: {**s, 'picks': {**(s.get('picks') or {}), char_id: job_id}})
    script = (project.view('plan/script.json') or {}).get('parts', [])
    _mark(project, [p['index'] for p in script if char_id in p.get('cast', [])], 'outdated')
    return _view(project)


@router.post('/projects/{project_id}/cast/{char_id}/swap', response_model=SwapResponse, response_model_by_alias=True)
def swap_person(project_id: str, char_id: str, body: SwapBody):
    """Head swap on the character's own picture: the pose, outfit, framing and background stay, the person changes.
    The result is a normal image job; picking it (POST .../pick with its job id) makes it the character's picture."""
    from PIL import Image
    from ..image_people import analyze_image
    from .plan import store
    from .plan.stepkit import ANIME, CARTOON, ending_of
    project = _project(project_id)
    cast = store.cast_of(project)
    character = next((c for c in (cast.characters if cast else []) if c.id == char_id), None)
    if character is None:
        raise HTTPException(404, 'This character is not in the cast.')
    if not character.reference.image_ids:
        raise HTTPException(400, 'This character has no picture yet.')
    head = body.image_id
    _upload_path(head)
    current = character.reference.image_ids[0]
    jobs = runner.base_ctx(project).jobs
    # a design is read from its job's saved output (job-<id>.png), as a result used as an input
    scene = f'job-{current[7:]}.png' if current.startswith('design:') else current
    scene_path = _upload_path(scene)
    faces = analyze_image(scene_path)
    if not faces['faces']:
        raise HTTPException(400, 'No face found in the character picture.')
    face = max(faces['faces'], key=lambda f: f['box'][2] * f['box'][3])
    with Image.open(scene_path) as picture:
        width, height = picture.size
    fit = min(1.0, 2688 / max(width, height))
    size = lambda v: max(256, int(v * fit) // 16 * 16)
    ending = ending_of(project)
    drawn = ending in (ANIME, CARTOON) or 'look like the reference characters' in ending
    job_id = jobs.submit_image({
        'tool_id': 'head-swap', 'images': [scene, head], 'image_labels': ['person', 'person'],
        'swap_selection': {'scene_image': scene, 'scene_revision': faces['revision'], 'assignments': {face['id']: '2'}},
        'swap_style_mode': 'non-realistic' if drawn else 'realistic',
        'custom_size': True, 'width': size(width), 'height': size(height),
        'seed': body.seed or 0, 'randomize_seed': body.seed is None,
        'source': f'Director: {character.name}'})
    return {'job_id': job_id}


# ---- parts ------------------------------------------------------------------------------------------------------

@router.put('/projects/{project_id}/parts/{index}', response_model=PartResponse, response_model_by_alias=True)
def put_part(project_id: str, index: int, body: PartBody):
    project = _project(project_id)
    _part(project, index)
    _busy(project, index)
    if body.cast is not None:
        known = {c['id'] for c in (project.read('plan/cast.json') or {}).get('characters', [])}
        if set(body.cast) - known:
            raise HTTPException(400, 'Choose characters from the cast.')

    def change(edits, extra):
        old = edits.parts[str(index)].model_dump(exclude_unset=True) if str(index) in edits.parts else {}
        edits.parts[str(index)] = PartEdit.model_validate({**old, **body.model_dump(exclude_unset=True)})
    project.update_edits(change)
    # A changed prompt, cast, lip sync, audio or engine is validated and composed now (design 3.5), also when the
    # project waits at a gate or is done. Lock and the pinned take change nothing to compute.
    if body.model_fields_set - {'locked', 'pinned_take'}:
        _continue(project)
    else:
        runner.kick(project.id)
    part = _part(project, index)
    return PartResponse(part=part, validation=part.validation)


def _candidates(project: Project) -> list[float]:
    """Where a part border may go (design 10.8): line starts, plus beats for music or the speech cut candidates."""
    found = {round(line.start, 3) for line in project.lines()}
    beats = project.read('analysis/beats.json')
    if beats and beats.get('beat'):
        t = beats.get('phase', 0.0)
        while t <= beats.get('seconds', 0):
            found.add(round(t, 3))
            t += beats['beat']
    else:
        found |= {round(c['t'], 3) for c in (project.read('analysis/speakers.json') or {}).get('cut_candidates', [])}
    return sorted(found)


def _move_border(grid: Grid, after: int, t: float, candidates: list[float]) -> Grid:
    """The rule of gridding.move_border for the stub plan: snap within 1.0 s, both parts stay on the grid, a section
    start never moves."""
    parts = grid.parts
    if after + 1 >= len(parts):
        raise ValueError(NO_PLACE)
    near = [c for c in candidates if abs(c - t) <= 1.0]
    if not near or parts[after + 1].cut_reason == 'section':
        raise ValueError(NO_PLACE)
    a, b = parts[after], parts[after + 1]
    snapped = min(near, key=lambda c: abs(c - t))
    frame = round(snapped * 24)
    keep_a, keep_b = frame - a.first_frame, b.first_frame + b.keep - frame
    if min(keep_a, keep_b) < 22 or max(snap_render(keep_a), snap_render(keep_b)) > 362:
        raise ValueError(NO_PLACE)
    parts[after] = a.model_copy(update={'end': round(frame / 24, 3), 'keep': keep_a, 'render': snap_render(keep_a)})
    parts[after + 1] = b.model_copy(update={'start': round(frame / 24, 3), 'first_frame': frame, 'keep': keep_b,
                                            'render': snap_render(keep_b), 'cut_reason': 'border'})
    return grid


@router.post('/projects/{project_id}/parts/{index}/border', response_model=ProjectView, response_model_by_alias=True)
def move_border(project_id: str, index: int, body: BorderBody):
    project = _project(project_id)
    data = project.view('plan/grid.json')
    if not data:
        raise HTTPException(404, 'This part is not in the plan.')
    _busy(project, index, index + 1)
    try:
        if isinstance(pipeline.STEPS['grid'], pipeline.StubStep):
            grid = _move_border(Grid.model_validate(data), index, body.end, _candidates(project))
        else:
            from .steps.grid import move_border as grid_move
            grid = grid_move(project, Grid.model_validate(data), index, body.end)
    except ValueError as error:
        raise HTTPException(400, str(error) or NO_PLACE)
    project.write('plan/grid.json', grid)
    pipeline.record_outputs(project, 'grid', ['plan/grid.json'])
    moved = grid.parts[index + 1].start
    project.update_edits(lambda edits, extra: edits.borders.append(BorderEdit(after=index, t=moved)))
    _mark(project, [index, index + 1], 'needs_rewrite')
    runner.queue_part_job(project, [index, index + 1],
                          f'The border between these parts moved to {moved:.2f} s. Rewrite their shots for the new lengths.',
                          rebaseline=True)
    _continue(project)
    return _view(project)


@router.post('/projects/{project_id}/parts/{index}/rerender', status_code=202, response_model=RerenderResponse)
def rerender(project_id: str, index: int, body: RerenderBody | None = None):
    project = _project(project_id)
    _part(project, index)
    key = str(index)
    project.update_state(lambda s: {**s, 'rerender': {**(s.get('rerender') or {}), key: {'at': time.time(),
                                                                                       'reason': (body.reason if body else None)}}})
    project.event({'type': 'rerender', 'part': index})
    number = len(project.takes().get(key, [])) + 1
    if runner.running(project.id):
        runner.kick(project.id)
    else:
        runner.start(project.id)
    return RerenderResponse(take=number)


def _take(project: Project, index: int, number: int) -> dict:
    _part(project, index)
    take = next((t for t in project.takes().get(str(index), []) if t['take'] == number), None)
    if not take:
        raise HTTPException(404, 'This take is not saved.')
    return take


@router.post('/projects/{project_id}/parts/{index}/choose', response_model=PartResponse, response_model_by_alias=True)
def choose_take(project_id: str, index: int, body: TakeBody):
    project = _project(project_id)
    take = _take(project, index, body.take)
    if take['status'] != 'succeeded':
        raise HTTPException(400, 'This take is not ready.')
    if has_hard_problem(take):
        raise HTTPException(409, 'This take has a problem that cannot be used.')

    def change(edits, extra):
        old = edits.parts[str(index)].model_dump(exclude_unset=True) if str(index) in edits.parts else {}
        edits.parts[str(index)] = PartEdit.model_validate({**old, 'pinned_take': body.take})
    project.update_edits(change)
    if not isinstance(pipeline.STEPS['qa'], pipeline.StubStep):
        from .render import qa
        qa.choose(project, index, body.take)       # the chosen flag and renders/state.json follow the pin
    project.event({'type': 'chosen', 'part': index, 'take': body.take})
    return PartResponse(part=_part(project, index))


@router.post('/projects/{project_id}/parts/{index}/accept', response_model=PartResponse, response_model_by_alias=True)
def accept_take(project_id: str, index: int, body: TakeBody):
    project = _project(project_id)
    take = _take(project, index, body.take)
    if has_hard_problem(take):
        raise HTTPException(409, 'This take has a problem that cannot be used.')
    if take['status'] != 'succeeded':
        raise HTTPException(400, 'This take is not ready.')

    if isinstance(pipeline.STEPS['qa'], pipeline.StubStep):
        def change(data):
            for item in data.get(str(index), []):
                item['chosen'] = item['take'] == body.take
                if item['take'] == body.take:
                    item['accepted_by_user'] = True
            return data
        project.update_takes(change)
    else:
        from .render import qa
        try:
            qa.accept(project, index, body.take)     # also clears needs_you in renders/state.json
        except ValueError:
            raise HTTPException(409, 'This take has a problem that cannot be used.')
    project.event({'type': 'accepted', 'part': index, 'take': body.take})
    return PartResponse(part=_part(project, index))


# ---- chat ---------------------------------------------------------------------------------------------------------

@router.post('/projects/{project_id}/messages', status_code=202, response_model=MessageResponse)
def post_message(project_id: str, body: MessageBody):
    project = _project(project_id)
    parts = sorted(set(body.parts)) if body.parts else None
    if parts:
        known = {p['index'] for p in _grid_parts(project)}
        if set(parts) - known:
            raise HTTPException(400, 'Choose parts from the plan.')
        _busy(project, *parts)
    message = project.add_message('user', body.text.strip(), parts)
    if parts:
        runner.queue_part_job(project, parts, body.text.strip(), message=message.id)
        _continue(project)
    else:
        project.add_message('director', 'Saved for the next writing.')
    return MessageResponse(message=MessageRef(id=message.id, at=message.at))


@router.get('/projects/{project_id}/events', response_model=EventsResponse)
def get_events(project_id: str, after: int = Query(0, ge=0)):
    events, next_index = _project(project_id).events(after)
    return EventsResponse(events=events, next=next_index)


# ---- files --------------------------------------------------------------------------------------------------------

def _file(path: Path, missing: str, media_type: str, **extra) -> FileResponse:
    if not path.is_file():
        raise HTTPException(404, missing)
    return FileResponse(path, media_type=media_type, **extra)


@router.get('/projects/{project_id}/parts/{index}/sheet')
def part_sheet(project_id: str, index: int, take: int = Query(..., ge=1)):
    project = _project(project_id)
    return _file(project.path(f'renders/sheets/p{index:02d}_t{take}.jpg'), 'This check sheet is not saved.', 'image/jpeg')


def _cut(project: Project, start: float, end: float, target: str, media_type: str) -> FileResponse:
    source = project.audio_source()
    if not source or not source.is_file():
        raise HTTPException(404, 'The audio of this project is not saved.')
    out = project.path(f'samples/{target}')
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        codec = ['-c:a', 'libmp3lame', '-b:a', '128k'] if out.suffix == '.mp3' else ['-ac', '2', '-ar', '48000']
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-y', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{max(0.1, end - start):.3f}',
                   '-i', str(source), *codec, str(out)]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=60,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        except (OSError, subprocess.SubprocessError):
            out.unlink(missing_ok=True)
            raise HTTPException(404, 'The audio of this project is not saved.')
    return FileResponse(out, media_type=media_type)


@router.get('/projects/{project_id}/samples/{speaker}')
def speaker_sample(project_id: str, speaker: str):
    project = _project(project_id)
    if not re.fullmatch(r'S\d+', speaker):
        raise HTTPException(404, 'This speaker is not in the transcript.')
    turns = [t for t in (project.view('analysis/speakers.json') or {}).get('turns', []) if t['speaker'] == speaker]
    if not turns:
        raise HTTPException(404, 'This speaker is not in the transcript.')
    turn = max(turns, key=lambda t: t['end'] - t['start'])
    end = min(turn['end'], turn['start'] + 12)
    return _cut(project, turn['start'], end, f'{speaker}_{turn["start"]:.2f}_{end:.2f}.mp3', 'audio/mpeg')


@router.get('/projects/{project_id}/lines/{line}/audio')
def line_audio(project_id: str, line: str):
    project = _project(project_id)
    found = next((item for item in project.lines() if item.id == line), None)
    if not found:
        raise HTTPException(404, 'This line is not in the transcript.')
    return _cut(project, found.start, found.end, f'{line}_{found.start:.2f}_{found.end:.2f}.wav', 'audio/wav')


PREVIEW_EVERY = 60.0     # seconds: the partial preview is rebuilt at most this often (design 14)


def _preview_stale(project: Project, path: Path) -> bool:
    finished = max((t.get('finished_at') or 0 for takes in project.takes().values() for t in takes
                    if t['status'] == 'succeeded'), default=0)
    if not finished or not project.exists('plan/grid.json'):
        return False     # nothing to show yet
    if not path.is_file():
        return True
    built = path.stat().st_mtime
    return finished > built and time.time() - built >= PREVIEW_EVERY


@router.get('/projects/{project_id}/preview')
def preview(project_id: str):
    project = _project(project_id)
    path = project.path('final/preview.mp4')
    if _preview_stale(project, path):
        try:
            from .render import assemble
            path = Path(assemble.assemble(project, partial=True))
        except ImportError:
            pass
    return _file(path, 'Nothing is rendered yet.', 'video/mp4', headers=NO_STORE)


@router.get('/projects/{project_id}/final')
def final_video(project_id: str, download: bool = False):
    project = _project(project_id)
    name = re.sub(r'[^\w\- ]+', '', project.input.title).strip() or project.id
    return _file(project.path('final/clean.mp4'), 'The video is not finished yet.', 'video/mp4',
                 **({'filename': f'{name}.mp4'} if download else {}))


@router.post('/projects/{project_id}/show-in-folder')
def show_in_folder(project_id: str):
    project = _project(project_id)
    path = project.path('final/clean.mp4')
    if os.name == 'nt':
        subprocess.Popen(['explorer.exe', '/select,', str(path)] if path.is_file() else ['explorer.exe', str(project.folder)])
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', '-R', str(path)] if path.is_file() else ['open', str(project.folder)])
    else:
        subprocess.Popen(['xdg-open', str(project.folder)])
    return {'ok': True}


# ---- settings and audio tools (the logic is the analysis package's; this is the HTTP layer) -----------------------

def _settings_module():
    try:
        from . import settings
    except ImportError:
        return None
    return settings if hasattr(settings, 'status') else None


def _fallback_settings() -> DirectorSettings:
    saved = common.read_json(root() / 'director-settings.json') if (root() / 'director-settings.json').is_file() else {}
    return DirectorSettings(elevenlabs_source=saved.get('elevenlabs_source', 'own'))


@router.get('/settings', response_model=DirectorSettings)
def get_settings():
    settings = _settings_module()
    return DirectorSettings.model_validate(settings.status()) if settings else _fallback_settings()


@router.put('/settings', response_model=DirectorSettings)
def put_settings(body: DirectorSettingsBody):
    settings = _settings_module()
    if settings:
        return DirectorSettings.model_validate(settings.save(body))
    if body.elevenlabs_key:
        raise HTTPException(503, 'The ElevenLabs key cannot be saved in this version of the app.')
    current = _fallback_settings()
    if body.elevenlabs_source:
        current.elevenlabs_source = body.elevenlabs_source
        common.write_json(root() / 'director-settings.json', {'elevenlabs_source': current.elevenlabs_source})
    return current

