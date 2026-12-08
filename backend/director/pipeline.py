"""The step graph runner (design 2, 3.2, 3.4, 17).

`run()` walks STEP_NAMES in graph order. A step is skipped when its input hash, code version and recorded output
hashes all match; it is re-run otherwise. Gates stop the walk where `stop_after` says. A step that cannot go on
because Ido must do something raises an exception with a `blocked_reason` attribute (or StepBlocked, or an
LlmError NOT_CONNECTED / OAUTH_RECONNECT_REQUIRED, which means connect_llm): the project becomes `blocked`.

STEPS holds the real step of each name (`backend/director/steps/<name>.py`, attribute STEP) when its package has
merged, else a stub that writes small, valid artifacts so the orchestrator, the endpoints and the page work before
the merge (and in QWEN_DIRECTOR_FAKE mode).
"""
from __future__ import annotations
import importlib
import os
import time
import traceback
from pathlib import Path
from ..llm.api import LlmError
from .analysis.files import StepBlocked as AnalysisBlocked
from .project import Project, snap_render
from .render import RenderBlocked
from .schemas import STEP_NAMES, Blocked, StepState
from .steps.base import Ctx, Step, canonical_json, input_hash, sha256_bytes, sha256_file

# Writing steps never re-run by themselves once the plan exists (design 3.2, 3.5): a changed input shows "plan out of
# date" until Ido presses "Write the plan again".
HELD_AFTER_PLAN = ('coverage', 'story', 'write')
LLM_BLOCK_CODES = ('NOT_CONNECTED', 'OAUTH_RECONNECT_REQUIRED')


class StepBlocked(Exception):
    def __init__(self, reason: str, message: str = ''):
        super().__init__(message or reason)
        self.blocked_reason = reason
        self.message = message


def legacy_hash(step, p) -> str | None:
    """The hash this step had when input.json was hashed whole (before plan/store.RENDER_ONLY)."""
    from .plan import store
    store.LEGACY['on'] = True
    try:
        return input_hash(step, p)
    finally:
        store.LEGACY['on'] = False


# ---- stub steps (replaced by the real modules as the packages merge) -------------------------------------------

def _stub_duration(p: Project) -> float:
    audio = p.input.audio
    if audio and audio.end:
        return round(max(1.0, audio.end - audio.start), 3)
    return 20.0


def _connected(ctx: Ctx, role: str) -> None:
    if not ctx.llm.connected().get(role):
        raise LlmError('NOT_CONNECTED', 'No model is connected.')


class StubStep:
    """A placeholder with the Step contract. `make(p, ctx)` returns {relpath: data} to write."""

    def __init__(self, name: str, needs: tuple[str, ...], make, applies=lambda p: True, role: str | None = None):
        self.name, self.needs, self._make, self._applies, self.role = name, needs, make, applies, role
        self.code_version = 1
        self.stub = True

    def applies(self, p: Project) -> bool:
        return self._applies(p)

    def inputs(self, p: Project) -> dict:
        inp = p.input
        upstream = {}
        for need in self.needs:
            state = p.step_state(need)
            upstream[need] = dict(state.outputs) if state else {}
        edits = p.edits()
        return {'upstream': upstream, 'brief': inp.brief, 'format': inp.format, 'audio': inp.audio and inp.audio.model_dump(),
                'parts': {k: v.model_dump(exclude_unset=True) for k, v in edits.parts.items()} if self.name in ('validate', 'compose') else None,
                'takes': _take_states(p) if self.name in ('qa', 'assemble') else None}

    def run(self, p: Project, ctx: Ctx) -> dict[str, Path]:
        if self.role:
            _connected(ctx, self.role)
        written = {}
        for rel, data in (self._make(p, ctx) or {}).items():
            written[rel] = p.write(rel, data)
        return written


def _take_states(p: Project) -> str:
    """The takes without the fields qa writes itself, so qa does not re-run because of its own verdicts."""
    return sha256_bytes(canonical_json({k: [(t['take'], t['status'], t.get('job_id')) for t in v] for k, v in p.takes().items()}).encode())


def _has_audio(p: Project) -> bool:
    return p.input.audio is not None


def _music(p: Project) -> bool:
    fmt = (p.read('analysis/classify.json') or {}).get('format') or p.input.format
    return _has_audio(p) and fmt in ('auto', 'music_clip')


def _stub_words(p: Project, ctx: Ctx) -> dict:
    duration = _stub_duration(p)
    words = [{'i': i, 'text': 'la', 'start': round(1 + i * 1.5, 3), 'end': round(1.9 + i * 1.5, 3), 'type': 'word',
              'speaker': 'speaker_0'} for i in range(int((duration - 2) // 1.5))]
    return {'analysis/words.json': {'engine': 'stub', 'source': 'mix', 'duration': duration, 'words': words}}


def _stub_speakers(p: Project, ctx: Ctx) -> dict:
    words = (p.read('analysis/words.json') or {}).get('words', [])
    turns, lines = [], []
    for n in range(0, len(words), 3):
        group = words[n:n + 3]
        turns.append({'id': f'T{len(turns)}', 'speaker': 'S1', 'start': group[0]['start'], 'end': group[-1]['end'],
                      'words': [group[0]['i'], group[-1]['i']], 'text': ' '.join(w['text'] for w in group)})
        lines.append({'start': group[0]['start'], 'end': group[-1]['end'], 'voice': 'lead', 'n_words': len(group)})
    seconds = round(sum(t['end'] - t['start'] for t in turns), 3)
    return {'analysis/speakers.json': {'turns': turns, 'speakers': [{'id': 'S1', 'labels': ['speaker_0'], 'seconds': seconds,
                                                                     'turns': len(turns)}],
                                       'cut_candidates': [{'t': round(t['end'] + 0.3, 3), 'gap': 0.6} for t in turns],
                                       'song_lines': lines if _music(p) else []}}


def _stub_beats(p: Project, ctx: Ctx) -> dict:
    return {'analysis/beats.json': {'bpm': 120.0, 'phase': 0.0, 'seconds': _stub_duration(p), 'beat': 0.5, 'bar': 2.0}}


def _stub_traits(p: Project, ctx: Ctx) -> dict:
    return {'analysis/voice_traits.json': {'model': 'stub', 'auth_mode': 'stub', 'speakers': [
        {'id': 'S1', 'gender': 'unknown', 'age_range': '30-40', 'role': 'lead_singer' if _music(p) else 'host',
         'confidence': 0.8}]}}


def _stub_refs(p: Project, ctx: Ctx) -> dict:
    return {'analysis/refs.json': {'images': [{'image_id': r.image_id, 'faces': 1, 'kind': 'real_photo', 'look': r.label,
                                               'adult': True, 'adult_reason': 'adult build'} for r in p.input.references]}}


def _stub_classify(p: Project, ctx: Ctx) -> dict:
    fmt = p.input.format if p.input.format != 'auto' else ('music_clip' if _has_audio(p) else 'dialogue_scene')
    return {'analysis/classify.json': {'format': fmt, 'confidence': 0.9, 'why': 'stub', 'user_forced': p.input.format != 'auto'}}


def _stub_structure(p: Project, ctx: Ctx) -> dict:
    duration = _stub_duration(p)
    label = 'verse' if _music(p) else 'segment'
    return {'analysis/structure.json': {'sections': [{'label': 'intro', 'start': 0.0, 'end': round(duration / 3, 3)},
                                                     {'label': label, 'start': round(duration / 3, 3), 'end': duration}]}}


def _stub_cast(p: Project, ctx: Ctx) -> dict:
    refs = p.input.references or []
    characters = [{'id': f'C{i + 1}', 'name': r.name or r.label or f'Person {i + 1}', 'kind': 'real_person' if r.person_id else 'user_character',
                   'reference': {'image_ids': [r.image_id], 'person_id': r.person_id, 'stamp': i + 1},
                   'voice': {'speaker': 'S1' if i == 0 else None}, 'confidence': 0.9, 'why': 'stub'}
                  for i, r in enumerate(refs)] or [{'id': 'C1', 'name': 'Lead', 'kind': 'invented', 'voice': {'speaker': 'S1'},
                                                     'confidence': 0.9, 'why': 'stub'}]
    return {'plan/cast.json': {'characters': characters, 'speaker_map': {'S1': 'C1'}}}


def _stub_grid(p: Project, ctx: Ctx) -> dict:
    total = round(_stub_duration(p) * 24)
    sections = [s for s in (p.view('analysis/structure.json') or {}).get('sections', [])]
    starts = sorted({round(s['start'] * 24) for s in sections} | {0})
    bounds = []
    for a, b in zip(starts, starts[1:] + [total]):
        while b - a > 140:
            bounds.append((a, a + 120))
            a += 120
        if b > a:
            bounds.append((a, b))
    parts = [{'index': i, 'start': round(a / 24, 3), 'end': round(b / 24, 3), 'first_frame': a, 'keep': b - a,
              'render': snap_render(b - a), 'kind': 'sung' if _music(p) else 'speech',
              'cut_reason': 'start' if i == 0 else 'line'} for i, (a, b) in enumerate(bounds)]
    return {'plan/grid.json': {'parts': parts}}


def _stub_timing(p: Project, ctx: Ctx) -> dict:
    parts = (p.view('plan/grid.json') or {}).get('parts', [])
    return {'plan/timing.json': {'parts': [{'index': g['index'], 'render': g['render'], 'keep': g['keep'], 'shots': 1,
                                            'shots_requested': 1,
                                            'table': [{'shot': 1, 'from_frame': 0, 'to_frame': g['render'], 'from': 0.0,
                                                       'to': round(g['render'] / 24, 3)}]} for g in parts]}}


def _stub_story(p: Project, ctx: Ctx) -> dict:
    parts = (p.view('plan/grid.json') or {}).get('parts', [])
    return {'plan/story.json': {'arc': p.input.brief[:200] or 'stub', 'parts': [
        {'index': g['index'], 'idea': f'part {g["index"]}', 'setting': 'a city street'} for g in parts]}}


def _stub_write(p: Project, ctx: Ctx) -> dict:
    parts = (p.view('plan/grid.json') or {}).get('parts', [])
    old = {s['index']: s for s in (p.read('plan/script.json') or {}).get('parts', [])}
    edits = p.edits().parts
    written = []
    for g in parts:
        locked = old.get(g['index']) if (edits.get(str(g['index'])) and edits[str(g['index'])].locked) else None
        written.append(locked or {'index': g['index'], 'engine': 't2v', 'cast': ['C1'], 'audio_source': 'music', 'shots': 1,
                                  'setting': 'a city street', 'idea': f'part {g["index"]}',
                                  'writer_prompt': f'Shot 1: {{C1}} walks down a city street at dusk, part {g["index"]}.'})
    return {'plan/script.json': {'playbook': 'stub', 'playbook_version': 1, 'parts': written}}


def _stub_compose(p: Project, ctx: Ctx) -> dict:
    script = p.view('plan/script.json') or {'playbook': 'stub', 'playbook_version': 1, 'parts': []}
    for part in script['parts']:
        part['final_prompt'] = part['writer_prompt'].replace('{C1}', 'the man')
        part['final_prompt_hash'] = sha256_bytes(part['final_prompt'].encode())
        part['validation'] = {'ok': bool(part['writer_prompt'].strip()), 'issues': []}
    return {'plan/script.json': script}


def _open_status(status: str) -> bool:
    return status in ('submitting', 'queued', 'running')


def _stub_render(p: Project, ctx: Ctx) -> dict:
    """Submits one Text to video job per part that needs a take (no take, Render again, or a changed prompt while the
    take only waits), then waits for every open take. A part Ido cancelled is never submitted again by itself."""
    script = {s['index']: s for s in (p.read('plan/script.json') or {}).get('parts', [])}
    grid = (p.read('plan/grid.json') or {}).get('parts', [])
    options = p.options
    if not options.t2v_model:
        raise StepBlocked('choose_model', 'Choose the video model, then continue.')
    requests = p.state().get('rerender') or {}
    for g in grid:
        if ctx.cancelled():
            return {}
        key, part = str(g['index']), script.get(g['index'], {})
        takes = p.takes().get(key, [])
        newest = takes[-1] if takes else None
        asked = requests.get(key)
        if newest and newest['status'] == 'queued' and newest.get('final_prompt_hash') != part.get('final_prompt_hash'):
            ctx.jobs.cancel(newest['job_id'])
            p.update_takes(lambda d: _set_take(d, key, newest['take'], status='cancelled', cancelled_by='director'))
            newest = None
        if newest and not asked and (newest['status'] != 'cancelled' or newest.get('cancelled_by') == 'user'):
            continue
        number = len(takes) + 1
        payload = {'prompt': part.get('final_prompt') or 'A city street at dusk.', 'model_id': options.t2v_model,
                   'width': options.width, 'height': options.height, 'frames': g['render'],
                   'seed': options.seed_base + g['index'] * 10 + number, 'randomize_seed': False}
        take = {'take': number, 'status': 'submitting', 'kind': 'video', 'endpoint': '/api/video/generate', 'payload': payload,
                'seed': payload['seed'], 'final_prompt_hash': part.get('final_prompt_hash', ''), 'frames': g['render'],
                'submitted_at': time.time()}
        p.update_takes(lambda d: {**d, key: d.get(key, []) + [take]})
        job_id = ctx.jobs.submit_video(payload)
        p.update_takes(lambda d: _set_take(d, key, number, status='queued', job_id=job_id))
        if asked:
            p.update_state(lambda s: {**s, 'rerender': {k: v for k, v in (s.get('rerender') or {}).items() if k != key}})
    while True:
        open_takes = [(k, t) for k, takes in p.takes().items() for t in takes if _open_status(t['status']) and t.get('job_id')]
        if not open_takes or ctx.cancelled():
            return {}
        for key, take in open_takes:
            job = ctx.jobs.job(take['job_id'])
            if job['status'] != take['status']:
                fields = {'status': job['status']}
                if job['status'] == 'cancelled' and take.get('cancelled_by') != 'director':
                    fields['cancelled_by'] = 'user'
                if job['status'] == 'succeeded':
                    fields.update(finished_at=time.time(), chosen=True)
                p.update_takes(lambda d: _set_take(d, key, take['take'], **fields))
        time.sleep(0.05)


def _set_take(data: dict, key: str, number: int, **fields) -> dict:
    for take in data.get(key, []):
        if take['take'] == number:
            take.update(fields)
    return data


def _stub_qa(p: Project, ctx: Ctx) -> dict:
    def judge(data):
        for takes in data.values():
            for take in takes:
                if take['status'] == 'succeeded' and not take.get('qa'):
                    take['qa'] = {'verdict': 'ok', 'checked_by': ['stub']}
        return data
    p.update_takes(judge)
    return {}


def _stub_assemble(p: Project, ctx: Ctx) -> dict:
    grid = (p.read('plan/grid.json') or {}).get('parts', [])
    frames = sum(g['keep'] for g in grid)
    return {'final/final.json': {'path': None, 'frames': frames, 'seconds': round(frames / 24, 3), 'parts': len(grid)}}


_NO = lambda p: False
_STUBS = {
    'ingest': ((), lambda p, c: {'audio/ingest.json': {'duration': _stub_duration(p)}}, None, None),
    'transcribe': (('ingest',), _stub_words, _has_audio, None),
    'diarize': (('transcribe',), _stub_speakers, _has_audio, None),
    'beats': (('ingest',), _stub_beats, _music, None),
    'voice_traits': (('diarize',), _stub_traits, _has_audio, 'analyze_audio'),
    'duet': (('voice_traits',), lambda p, c: {}, _NO, None),
    'script_write': (('ingest',), lambda p, c: {}, _NO, None),
    'voice_cast': (('script_write',), lambda p, c: {}, _NO, None),
    'tts': (('voice_cast',), lambda p, c: {}, _NO, None),
    'refs_analysis': (('ingest',), _stub_refs, None, None),
    'classify': (('diarize', 'refs_analysis'), _stub_classify, None, 'plan'),
    'structure': (('classify',), _stub_structure, None, 'plan'),
    'cast': (('structure', 'voice_traits', 'refs_analysis'), _stub_cast, None, 'plan'),
    'design': (('cast',), lambda p, c: {}, _NO, None),
    'grid': (('structure', 'cast'), _stub_grid, None, None),
    'coverage': (('grid',), lambda p, c: {}, _NO, None),
    'timing': (('grid',), _stub_timing, None, None),
    'story': (('timing', 'cast'), _stub_story, None, 'write'),
    'write': (('story',), _stub_write, None, 'write'),
    'validate': (('write',), lambda p, c: {}, _NO, None),
    'fix': (('validate',), lambda p, c: {}, _NO, None),
    'compose': (('write', 'fix'), _stub_compose, None, None),
    'render': (('compose',), _stub_render, None, None),
    'qa': (('render',), _stub_qa, None, None),
    'redo': (('qa',), lambda p, c: {}, _NO, None),
    'assemble': (('qa',), _stub_assemble, None, None),
    'captions': (('assemble',), lambda p, c: {}, _NO, None),
    'deliver': (('assemble',), lambda p, c: {}, _NO, None),
}


def _stub(name: str) -> StubStep:
    needs, make, applies, role = _STUBS[name]
    return StubStep(name, needs, make, applies or (lambda p: True), role)


def _load(name: str) -> Step:
    try:
        return importlib.import_module(f'{__package__}.steps.{name}').STEP
    except ModuleNotFoundError as error:
        if error.name != f'{__package__}.steps.{name}':
            raise
    return _stub(name)


def use_stubs(on: bool = True) -> None:
    """Puts the stub steps (on) or the real step modules (off) in STEPS, in place, for QWEN_DIRECTOR_FAKE and the
    orchestrator tests that need small plans and no fixture answers."""
    STEPS.update({name: _stub(name) if on else _load(name) for name in STEP_NAMES})


STEPS: dict[str, Step] = {}
use_stubs(os.environ.get('QWEN_DIRECTOR_FAKE') == '1')


# ---- gates ------------------------------------------------------------------------------------------------------

def _low_confidence(p: Project) -> bool:
    cast = p.view('plan/cast.json') or {}
    if any(c.get('on_screen', True) and c.get('confidence', 1) < 0.5 for c in cast.get('characters', [])):
        return True
    traits = (p.read('analysis/voice_traits.json') or {}).get('speakers', [])
    # The text-only fallback (no audio model) answers with confidence 0.5 or lower for every speaker (design 8.5).
    return bool(traits) and all(s.get('confidence', 1) <= 0.5 for s in traits)


def gate_after(name: str, p: Project) -> str | None:
    stop_after = p.input.options.stop_after
    if name == 'cast' and (stop_after == 'analysis' or (stop_after == 'plan' and _low_confidence(p))):
        return 'review_cast'
    if name == 'design' and stop_after != 'never':
        state = p.step_state('design')
        if state and state.state == 'done' and state.outputs:
            return 'design_pick'
    if name == 'compose' and stop_after in ('analysis', 'plan'):
        return 'approve_render'
    return None


def gate_needed(gate: str, p: Project) -> bool:
    """Would the walk still stop at this gate with the current stop_after (PATCH releases a gate it removed)."""
    step = {'review_cast': 'cast', 'design_pick': 'design', 'approve_render': 'compose'}[gate]
    return gate_after(step, p) == gate


def approved(gate: str, p: Project) -> bool:
    return gate in (p.state().get('approved') or {})


# ---- the walk ---------------------------------------------------------------------------------------------------

def _outputs_intact(p: Project, name: str, outputs: dict[str, str]) -> bool:
    """Every output exists with its recorded hash, or a later step (or an edit recorded on one) wrote that file since:
    plan/script.json is written by write, then fix and compose, and that must not re-run write."""
    steps = p.manifest().steps
    later = STEP_NAMES[STEP_NAMES.index(name) + 1:]
    for rel, digest in outputs.items():
        path = p.path(rel)
        if not path.is_file():
            return False
        current = sha256_file(path)
        if current != digest and not any(steps.get(n) and steps[n].outputs.get(rel) == current for n in later):
            return False
    return True


def blocked_reason(error: BaseException) -> str | None:
    if isinstance(error, LlmError) and error.code in LLM_BLOCK_CODES:
        return 'connect_llm'
    if isinstance(error, (AnalysisBlocked, RenderBlocked)):
        return error.reason
    return getattr(error, 'blocked_reason', None)


def _set_step(p: Project, name: str, analysis: bool = False, **fields) -> None:
    def change(m):
        state = m.steps.get(name) or StepState()
        for key, value in fields.items():
            setattr(state, key, value)
        m.steps[name] = state
    p.update_manifest(change, analysis)


def record_outputs(p: Project, name: str, rels: list[str]) -> None:
    """Accepts the current files as outputs of `name` (an endpoint or a part rewrite changed them), so the steps that
    wrote them first are not run again and the steps that read them see the change."""
    def change(m):
        state = m.steps.get(name) or StepState(state='skipped')
        state.outputs = {**state.outputs, **{rel: sha256_file(p.path(rel)) for rel in rels if p.path(rel).is_file()}}
        m.steps[name] = state
    p.update_manifest(change)


def rebaseline_held(p: Project) -> None:
    """After a part rewrite answered the edit that changed a writing step's inputs, its current inputs become the
    baseline, so the plan is not shown as out of date for a change that was already handled."""
    held = p.state().get('held') or {}
    for name, digest in held.items():
        _set_step(p, name, input_hash=digest)
    if held:
        p.update_state(lambda s: {**s, 'held': {}})


def run(p: Project, ctx: Ctx, *, until: str | None = None, only: str | None = None, start: str | None = None,
        release: bool = False, force: tuple[str, ...] = (), between=None) -> str:
    """Walks the graph once. Returns 'done', 'waiting', 'blocked', 'failed', 'stopped' (pause or cancel asked) or
    'until' (stopped after `until`). The project's state and step states are written as it goes. `between()` runs
    before every step: the safe point for part rewrites asked during the walk."""
    force = tuple(force) + ((start,) if start else ())
    write = p.step_state('write')
    plan_exists = bool(write and write.state == 'done')
    for name in STEP_NAMES:
        if between:
            between()
        if ctx.cancelled():
            return 'stopped'
        step = STEPS[name]
        if only and name != only:
            continue
        if start and STEP_NAMES.index(name) < STEP_NAMES.index(start):
            continue
        if not step.applies(p):
            current = p.step_state(name)
            if not current or current.state != 'skipped':
                _set_step(p, name, state='skipped', input_hash=None, outputs={}, error=None)
            continue
        digest = input_hash(step, p)
        current = p.step_state(name)
        intact = bool(current and current.state == 'done' and _outputs_intact(p, name, current.outputs))
        fresh = intact and current.input_hash == digest and current.code_version == step.code_version
        if intact and not fresh and current.code_version == step.code_version and legacy_hash(step, p) == current.input_hash:
            _set_step(p, name, input_hash=digest)
            fresh = True
        if fresh and name not in force:
            pass
        elif intact and plan_exists and name in HELD_AFTER_PLAN and not release and name not in force:
            if (p.state().get('held') or {}).get(name) != digest:
                p.update_state(lambda s: {**s, 'held': {**(s.get('held') or {}), name: digest}})
            continue
        else:
            outcome = _run_step(p, ctx, step, digest)
            if outcome != 'done':
                return outcome
        gate = gate_after(name, p)
        if gate and not approved(gate, p):
            p.set_state('waiting', waiting_for=gate)
            p.event({'type': 'gate', 'gate': gate})
            return 'waiting'
        if until and name == until:
            return 'until'
    return 'done'


def _run_step(p: Project, ctx: Ctx, step: Step, digest: str) -> str:
    name = step.name
    attempts = (p.step_state(name).attempts if p.step_state(name) else 0) + 1
    _set_step(p, name, state='running', attempts=attempts, started_at=ctx.clock(), finished_at=None, error=None)
    ctx.log({'type': 'step', 'step': name, 'state': 'running'})
    try:
        outputs = step.run(p, ctx) or {}
    except Exception as error:
        if ctx.cancelled() and isinstance(error, InterruptedError):
            # A step that stopped for pause or cancel is not done: the next run continues it (steps are idempotent).
            _set_step(p, name, state='pending')
            return 'stopped'
        reason = blocked_reason(error)
        if reason:
            _set_step(p, name, state='pending')
            p.set_state('blocked', blocked=Blocked(reason=reason, message=getattr(error, 'message', None) or str(error)))
            ctx.log({'type': 'blocked', 'step': name, 'reason': reason, 'message': str(error)})
            return 'blocked'
        _set_step(p, name, state='failed', error=str(error) or type(error).__name__, finished_at=ctx.clock())
        ctx.log({'type': 'error', 'step': name, 'message': str(error), 'trace': traceback.format_exc(limit=5)})
        return 'failed'
    if ctx.cancelled():
        # A step stopped by pause or cancel is not done: the next run continues it (steps are idempotent).
        _set_step(p, name, state='pending')
        return 'stopped'
    rels = {Path(rel).as_posix() for rel in outputs}
    # The analysis steps write their files directly, so the page learns of new analysis from this one bump.
    _set_step(p, name, analysis=any(rel.startswith('analysis/') for rel in rels), state='done', input_hash=digest, code_version=step.code_version, finished_at=ctx.clock(),
              outputs={rel: sha256_file(p.path(rel)) for rel in sorted(rels) if p.path(rel).is_file()}, error=None)
    p.update_state(lambda s: {**s, 'held': {k: v for k, v in (s.get('held') or {}).items() if k != name}})
    ctx.log({'type': 'step', 'step': name, 'state': 'done'})
    return 'done'


def status(p: Project) -> dict:
    manifest = p.manifest()
    return {name: (manifest.steps[name].state if name in manifest.steps else 'pending') for name in STEP_NAMES}


__all__ = ['STEPS', 'StepBlocked', 'StubStep', 'use_stubs', 'run', 'status', 'gate_after', 'gate_needed', 'approved',
           'record_outputs', 'rebaseline_held', 'blocked_reason', 'HELD_AFTER_PLAN', 'canonical_json']
