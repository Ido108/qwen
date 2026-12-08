"""A Director project folder (design 3): input, manifest, artifacts, events, chat, edits, takes, and the views built
from them (edits applied over the step outputs, and the ProjectView of the page).

Every write goes through this class so `revision` grows on each change (`analysis_revision` only for analysis/*),
and every read-modify-write of a shared file runs under the project's lock (the runner thread and the HTTP threads
both write).
"""
from __future__ import annotations
import json
import math
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from pydantic import BaseModel
from .. import common
from .schemas import (HARD_QA_CLASSES, PROJECT_ID_PATTERN, STEP_NAMES, Activity, AnalysisView, Cast, ChatMessage,
                      ChatView, CreateProjectBody, Edits, Estimate, FinalView, Input, LineView, Manifest, Options,
                      PartView, Progress, ProjectSummary, ProjectView, SpeakerSuggestions, SpeakerView, StepState,
                      StepView, TakeView, default_seed_base)
from .steps.base import sha256_file

ROOT: Path | None = None        # tests point this at a temp folder; production uses DATA_DIR/director


def root() -> Path:
    folder = ROOT or common.DATA_DIR / 'director'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class ProjectMissing(KeyError):
    pass


_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def _lock_for(folder: Path) -> threading.RLock:
    key = str(folder.resolve()).lower()
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def new_id(now: float) -> str:
    return 'd' + time.strftime('%Y%m%d-%H%M%S', time.localtime(now)) + '-' + secrets.token_hex(3)


def _dump(data):
    return data.model_dump(by_alias=True, mode='json') if isinstance(data, BaseModel) else data


class Project:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.id = self.folder.name
        self.lock = _lock_for(self.folder)

    @property
    def root(self) -> Path:
        """The project folder under the name the analysis, planning and render packages read (`p.root`)."""
        return self.folder

    # ---- create and open --------------------------------------------------------------------------------------

    @classmethod
    def create(cls, body: CreateProjectBody, now: float | None = None) -> 'Project':
        now = time.time() if now is None else now
        base = root()
        project_id = new_id(now)
        while (base / project_id).exists():
            project_id = new_id(now)
        project = cls(base / project_id)
        for sub in ('analysis', 'plan', 'renders', 'llm', 'audio', 'final'):
            (project.folder / sub).mkdir(parents=True, exist_ok=True)
        common.write_json(project.path('input.json'),
                          _dump(Input(**body.model_dump(by_alias=True), id=project_id, created_at=now)))
        common.write_json(project.path('manifest.json'), _dump(Manifest(id=project_id, revision=1, updated_at=now)))
        return project

    @classmethod
    def open(cls, project_id: str) -> 'Project':
        if not re.match(PROJECT_ID_PATTERN, project_id or ''):
            raise ProjectMissing(project_id)
        folder = root() / project_id
        if not (folder / 'manifest.json').is_file():
            raise ProjectMissing(project_id)
        return cls(folder)

    @staticmethod
    def all() -> list['Project']:
        return [Project(f) for f in root().iterdir()
                if f.is_dir() and re.match(PROJECT_ID_PATTERN, f.name) and (f / 'manifest.json').is_file()]

    # ---- files ------------------------------------------------------------------------------------------------

    def path(self, rel: str) -> Path:
        path = (self.folder / rel).resolve()
        if self.folder.resolve() not in path.parents:
            raise ValueError(f'{rel} is outside the project')
        return path

    def exists(self, rel: str) -> bool:
        return self.path(rel).is_file()

    def read(self, rel: str, default=None):
        try:
            return common.read_json(self.path(rel))
        except (OSError, ValueError):
            return default

    def read_model(self, rel: str, model: type[BaseModel]):
        data = self.read(rel)
        return None if data is None else model.model_validate(data)

    def write(self, rel: str, data) -> Path:
        path = self.path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            common.write_json(path, _dump(data))
            self.bump(analysis=rel.startswith('analysis/'))
        return path

    def update(self, rel: str, change, default=None):
        """Read, change and write one JSON file under the project lock. `change(data)` returns the new data."""
        with self.lock:
            data = change(self.read(rel, default))
            self.write(rel, data)
            return data

    def file_hash(self, rel: str) -> str | None:
        path = self.path(rel)
        return sha256_file(path) if path.is_file() else None

    def audio_source(self) -> Path | None:
        found = sorted((self.folder / 'audio').glob('source.*'))
        return found[0] if found else None

    # ---- manifest ---------------------------------------------------------------------------------------------

    def manifest(self) -> Manifest:
        return Manifest.model_validate(common.read_json(self.path('manifest.json')))

    def update_manifest(self, change, analysis: bool = False) -> Manifest:
        with self.lock:
            manifest = self.manifest()
            change(manifest)
            manifest.revision += 1
            if analysis:
                manifest.analysis_revision += 1
            manifest.updated_at = time.time()
            common.write_json(self.path('manifest.json'), _dump(manifest))
            return manifest

    def bump(self, analysis: bool = False) -> int:
        return self.update_manifest(lambda m: None, analysis).revision

    def set_state(self, state: str, **fields) -> Manifest:
        def change(m: Manifest):
            m.state = state
            for key, value in fields.items():
                setattr(m, key, value)
        return self.update_manifest(change)

    def step_state(self, name: str) -> StepState | None:
        return self.manifest().steps.get(name)

    # ---- input ------------------------------------------------------------------------------------------------

    @property
    def input(self) -> Input:
        return Input.model_validate(common.read_json(self.path('input.json')))

    def save_input(self, value: Input) -> None:
        self.write('input.json', value)

    @property
    def options(self) -> Options:
        """The saved options with the seed base filled in (design 3.3)."""
        options = self.input.options
        if options.seed_base is None:
            options = options.model_copy(update={'seed_base': default_seed_base(self.id)})
        return options

    # ---- events and chat --------------------------------------------------------------------------------------

    def event(self, event: dict) -> None:
        with self.lock:
            path = self.path('events.jsonl')
            count = 0
            if path.is_file():
                with path.open(encoding='utf-8') as file:
                    count = sum(1 for _ in file)
            line = json.dumps({'n': count + 1, 'at': time.time(), **event}, ensure_ascii=False, default=str)
            with path.open('a', encoding='utf-8') as file:
                file.write(line + '\n')

    def events(self, after: int = 0, limit: int = 500) -> tuple[list[dict], int]:
        path = self.path('events.jsonl')
        lines = path.read_text(encoding='utf-8').splitlines() if path.is_file() else []
        items = [json.loads(line) for line in lines[after:after + limit] if line.strip()]
        return items, after + len(items)

    def chat(self) -> list[ChatMessage]:
        path = self.path('chat.jsonl')
        if not path.is_file():
            return []
        return [ChatMessage.model_validate_json(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

    def _save_chat(self, messages: list[ChatMessage]) -> None:
        path = self.path('chat.jsonl')
        temp = path.with_name(path.name + '.tmp')
        temp.write_text(''.join(m.model_dump_json(by_alias=True, exclude_none=False) + '\n' for m in messages), encoding='utf-8')
        temp.replace(path)
        self.bump()

    def add_message(self, role: str, text: str, parts: list[int] | None = None) -> ChatMessage:
        with self.lock:
            messages = self.chat()
            message = ChatMessage(id=f'm_{len(messages) + 1:04d}', role=role, text=text, parts=parts, at=time.time())
            path = self.path('chat.jsonl')
            with path.open('a', encoding='utf-8') as file:
                file.write(message.model_dump_json(by_alias=True) + '\n')
            self.bump()
            return message

    def mark_applied(self, ids: list[str], applied_in: str) -> None:
        with self.lock:
            messages = self.chat()
            for message in messages:
                if message.id in ids:
                    message.applied_in = applied_in
            self._save_chat(messages)

    def pending_notes(self) -> list[ChatMessage]:
        """Notes for the whole piece that no writing call has used yet (design 11.4)."""
        return [m for m in self.chat() if m.role == 'user' and m.parts is None and not m.applied_in]

    # ---- edits, takes and orchestrator state ------------------------------------------------------------------

    def edits(self) -> Edits:
        return Edits.model_validate(self.read('plan/edits.json', {}))

    def edits_extra(self) -> dict:
        """Keys of edits.json outside the Edits model: `speaker_map` (the cast map set on the Cast panel)."""
        data = self.read('plan/edits.json', {})
        return {k: v for k, v in data.items() if k not in Edits.model_fields}

    def update_edits(self, change) -> Edits:
        with self.lock:
            edits = self.edits()
            extra = self.edits_extra()
            change(edits, extra)
            data = edits.model_dump(by_alias=True, mode='json', exclude_unset=False)
            # A part edit keeps only the keys Ido sent, so an explicit null stays different from "not edited".
            data['parts'] = {k: v.model_dump(by_alias=True, mode='json', exclude_unset=True) for k, v in edits.parts.items()}
            data['cast'] = {k: v.model_dump(by_alias=True, mode='json', exclude_unset=True) for k, v in edits.cast.items()}
            self.write('plan/edits.json', {**data, **extra})
            return edits

    def takes(self) -> dict[str, list[dict]]:
        return self.read('renders/takes.json', {}) or {}

    def update_takes(self, change) -> dict:
        return self.update('renders/takes.json', change, {})

    def state(self) -> dict:
        """WP5's own bookkeeping: approved gates, held steps, part marks, Render again requests (orchestrator.json)."""
        return self.read('orchestrator.json', {}) or {}

    def update_state(self, change) -> dict:
        return self.update('orchestrator.json', change, {})

    # ---- outputs with edits applied (design 4.17) -------------------------------------------------------------

    def view(self, rel: str):
        """An artifact with Ido's edits applied over it, so a re-run of a step never loses them."""
        data = self.read(rel)
        if data is None:
            return None
        edits = self.edits()
        if rel == 'plan/cast.json':
            # the picked design shows as the character's picture, as store.cast_of renders it
            designs = (self.read('plan/designs.json') or {}).get('characters', {})
            create = bool(((self.read('input.json') or {}).get('options') or {}).get('create_characters'))
            for character in data.get('characters', []):
                picked = (designs.get(character.get('id')) or {}).get('picked')
                reference = character.setdefault('reference', {})
                if picked and (create or not reference.get('image_ids')):
                    reference['image_ids'] = [f"design:{picked['job_id']}"]
                patch = edits.cast.get(character.get('id'))
                if not patch:
                    continue
                for key, value in patch.model_dump(mode='json', exclude_unset=True).items():
                    if key == 'image_ids':
                        character.setdefault('reference', {})['image_ids'] = value
                    elif key != 'height_px':
                        character[key] = value
            if 'speaker_map' in self.edits_extra():
                data['speaker_map'] = {**data.get('speaker_map', {}), **self.edits_extra()['speaker_map']}
            if 'review_cast' in (self.state().get('approved') or {}):
                data['confirmed_by_user'] = True
        elif rel == 'plan/script.json':
            for part in data.get('parts', []):
                patch = edits.parts.get(str(part.get('index')))
                if patch:
                    part.update(patch.model_dump(mode='json', exclude_unset=True))
        elif rel == 'analysis/structure.json' and edits.sections is not None:
            data['sections'] = [s.model_dump(mode='json') for s in edits.sections]
        elif rel == 'analysis/speakers.json':
            merges = {m.from_: m.into for m in edits.speakers.merges_accepted}
            for turn in data.get('turns', []):
                turn['speaker'] = merges.get(turn['speaker'], turn['speaker'])
            for key, speaker in edits.speakers.line_speaker.items():
                index = int(key[1:])
                if data.get('song_lines'):
                    if index < len(data['song_lines']):
                        data['song_lines'][index]['singer'] = speaker
                elif index < len(data.get('turns', [])):
                    data['turns'][index]['speaker'] = speaker
            for key, voice in edits.speakers.line_voice.items():
                index = int(key[1:])
                if index < len(data.get('song_lines', [])):
                    data['song_lines'][index]['voice'] = voice
            data['speakers'] = [s for s in data.get('speakers', []) if s['id'] not in merges]
            accepted = {(m.from_, m.into) for m in edits.speakers.merges_accepted}
            suggestions = data.get('suggestions', {}).get('speaker_merges', [])
            data.setdefault('suggestions', {})['speaker_merges'] = [s for s in suggestions if (s['from'], s['into']) not in accepted]
        return data

    def lines(self) -> list[LineView]:
        """The transcript rows of the page: song lines for music, turns for speech. `L<n>` is the row index."""
        speakers = self.view('analysis/speakers.json') or {}
        words = (self.read('analysis/words.json') or {}).get('words', [])
        turns = speakers.get('turns', [])

        def text_between(start: float, end: float) -> str:
            return ' '.join(w['text'] for w in words if w.get('type', 'word') == 'word'
                            and w['start'] >= start - 0.01 and w['end'] <= end + 0.01)

        def speaker_at(t: float) -> str | None:
            return next((turn['speaker'] for turn in turns if turn['start'] - 0.01 <= t <= turn['end'] + 0.01), None)

        if speakers.get('song_lines'):
            return [LineView(id=f'L{i}', start=line['start'], end=line['end'],
                             speaker=line.get('singer') or speaker_at((line['start'] + line['end']) / 2),
                             voice=line['voice'], text=text_between(line['start'], line['end']))
                    for i, line in enumerate(speakers['song_lines'])]
        return [LineView(id=f'L{i}', start=turn['start'], end=turn['end'], speaker=turn['speaker'],
                         text=turn.get('text') or text_between(turn['start'], turn['end']))
                for i, turn in enumerate(turns)]


# ---- the page's views (design 6) ------------------------------------------------------------------------------

def _voice_text(traits: dict | None) -> str | None:
    if not traits:
        return None
    bits = [traits['gender']] if traits.get('gender') not in (None, 'unknown') else []
    if traits.get('age_range'):
        bits.append('about ' + str(traits['age_range']).split('-')[0].strip())
    if traits.get('tone'):
        bits.append(traits['tone'])
    return ', '.join(bits) or None


def part_marks(project: Project, script_parts: dict[int, dict], takes: dict[str, list[dict]]) -> dict[int, dict]:
    """WP5 marks (needs_rewrite, outdated) set by edits; a mark ends when the part was rewritten or rendered again."""
    marks = {}
    for key, mark in (project.state().get('marks') or {}).items():
        index = int(key)
        part = script_parts.get(index, {})
        rewrite = 'needs_rewrite' in mark and mark['needs_rewrite'] == part.get('final_prompt_hash', '')
        newest = max((t.get('submitted_at') or 0 for t in takes.get(key, [])), default=0)
        outdated = 'outdated' in mark and newest <= mark['outdated']
        marks[index] = {'needs_rewrite': rewrite, 'outdated': outdated}
    return marks


def part_state(takes: list[dict], engine: str, pinned: int | None, max_redo: int) -> str:
    if not takes:
        return 'waiting'
    if pinned and any(t['take'] == pinned and t['status'] == 'succeeded' for t in takes):
        return 'passed'
    if any(t.get('accepted_by_user') for t in takes):
        return 'passed'
    newest = takes[-1]
    status = newest['status']
    if status in ('submitting', 'queued'):
        return 'queued'
    if status == 'running':
        return 'rendering'
    if status == 'cancelled':
        return 'cancelled' if newest.get('cancelled_by') == 'user' else 'waiting'
    if status == 'failed':
        return 'failed'
    if newest.get('kind') == 'video' and engine == 'ref2va':
        return 'filler'
    qa = newest.get('qa')
    if not qa:
        return 'checking'
    if qa.get('verdict') == 'ok':
        return 'passed'
    return 'needs_you' if len(takes) > max_redo else 'redo'


def chosen_take(takes: list[dict], pinned: int | None) -> int | None:
    if pinned:
        return pinned
    return next((t['take'] for t in reversed(takes) if t.get('chosen')), None)


def estimate(project: Project, grid: dict | None) -> Estimate | None:
    if not grid or not grid.get('parts'):
        return None
    options = project.options
    try:
        from .render import estimate as wp4_estimate
        from .schemas import Grid
        return Estimate.model_validate(wp4_estimate.estimate(Grid.model_validate(grid), options))
    except ImportError:
        pass
    frames = sum(p['render'] for p in grid['parts'])
    per_frame = 0.7 if options.quality == 'turbo' else 1.7   # design 12.6 prior at 1344x768
    return Estimate(render_frames=frames,
                    gpu_seconds=round(frames * per_frame * options.width * options.height / (1344 * 768)))


def final_view(project: Project, building: bool) -> FinalView:
    video = project.path('final/clean.mp4')
    info = project.read('final/final.json') or {}
    if not video.is_file():
        return FinalView(state='building' if building else 'none')
    if building:
        return FinalView(state='building', url=f'/api/director/projects/{project.id}/final', frames=info.get('frames'))
    finished = [t.get('finished_at') or 0 for takes in project.takes().values() for t in takes if t['status'] == 'succeeded']
    outdated = max(finished, default=0) > video.stat().st_mtime
    return FinalView(state='outdated' if outdated else 'ready', url=f'/api/director/projects/{project.id}/final',
                     frames=info.get('frames'))


def _render_state(project: Project) -> dict | None:
    """renders/state.json of the render package (needs_you, filler, Ido's choice), or None for the stub steps."""
    from . import pipeline
    if isinstance(pipeline.STEPS['render'], pipeline.StubStep):
        return None
    from .render import files as render_files
    return render_files.state(project)


def parts_view(project: Project, queue: dict | None = None) -> list[PartView]:
    grid = project.view('plan/grid.json') or {}
    render_state = _render_state(project)
    if render_state is not None:
        from .render.status import part_state as render_part_state
    script = {p['index']: p for p in (project.view('plan/script.json') or {}).get('parts', [])}
    timing = {p['index']: p for p in (project.read('plan/timing.json') or {}).get('parts', [])}
    takes = project.takes()
    edits = project.edits()
    marks = part_marks(project, script, takes)
    max_redo = project.options.max_redo_per_part
    queue = queue or {}
    pending = {job['id']: job for job in queue.get('pending', [])}
    active = queue.get('active') or {}
    views = []
    for part in grid.get('parts', []):
        index = part['index']
        written = script.get(index, {})
        part_takes = takes.get(str(index), [])
        patch = edits.parts.get(str(index))
        pinned = patch.pinned_take if patch and 'pinned_take' in patch.model_fields_set else written.get('pinned_take')
        chosen = chosen_take(part_takes, pinned)
        engine = written.get('engine', 'ref2va')
        sheet = lambda k: project.path(f'renders/sheets/p{index:02d}_t{k}.jpg').is_file()
        take_views = [TakeView(take=t['take'], status=t['status'], job_id=t.get('job_id'), qa=t.get('qa'),
                               chosen=t['take'] == chosen, seed=t['seed'],
                               poster_url=f'/api/jobs/{t["job_id"]}/poster' if t['status'] == 'succeeded' and t.get('job_id') else None,
                               sheet_url=f'/api/director/projects/{project.id}/parts/{index}/sheet?take={t["take"]}' if sheet(t['take']) else None)
                      for t in part_takes]
        newest = part_takes[-1] if part_takes else {}
        job_id = newest.get('job_id')
        position = pending.get(job_id, {}).get('position') if job_id else None
        running = active if job_id and active.get('id') == job_id else None
        mark = marks.get(index, {})
        views.append(PartView(
            index=index, start=part['start'], end=part['end'], keep=part['keep'], render=part['render'],
            kind=part['kind'], section=part.get('section'), cast=written.get('cast', []), lipsync=written.get('lipsync'),
            audio_source=written.get('audio_source', 'music'), engine=engine, shots=written.get('shots', 1),
            timing=timing.get(index, {}).get('table', []), writer_prompt=written.get('writer_prompt', ''),
            validation=written.get('validation'),
            state='rendering' if running else (part_state(part_takes, engine, pinned, max_redo) if render_state is None
                                               else render_part_state(part_takes, render_state.get('parts', {}).get(str(index), {}))),
            queue_position=position, step=running.get('step') if running else None,
            total_steps=running.get('total_steps') if running else None,
            needs_rewrite=bool(written.get('needs_rewrite') or mark.get('needs_rewrite')),
            outdated=bool(written.get('outdated') or mark.get('outdated')),
            takes=take_views, locked=bool(written.get('locked')), opening_picture=written.get('first_frame')))
    return views


def analysis_view(project: Project, words: bool) -> AnalysisView | None:
    word_data = project.read('analysis/words.json')
    speakers = project.view('analysis/speakers.json')
    classify = project.read('analysis/classify.json')
    if not (word_data or speakers or classify):
        return None
    beats = project.read('analysis/beats.json') or {}
    structure = project.view('analysis/structure.json') or {}
    traits = {s['id']: s for s in (project.read('analysis/voice_traits.json') or {}).get('speakers', [])}
    cast = project.view('plan/cast.json') or {}
    characters = {c['id']: c for c in cast.get('characters', [])}
    renames = project.edits().speakers.renames
    lines = project.lines()
    speaker_views = []
    for speaker in (speakers or {}).get('speakers', []):
        sid = speaker['id']
        character = cast.get('speaker_map', {}).get(sid)
        trait = traits.get(sid)
        unsure = (trait or {}).get('confidence', 1) < 0.5 or characters.get(character, {}).get('confidence', 1) < 0.5
        name = renames.get(sid) or (characters.get(character) or {}).get('name') or (trait or {}).get('likely_name') or sid
        speaker_views.append(SpeakerView(id=sid, name=name, voice=_voice_text(trait), seconds=speaker.get('seconds', 0.0),
                                         lines=sum(1 for line in lines if line.speaker == sid), character=character,
                                         check=unsure, sample_url=f'/api/director/projects/{project.id}/samples/{sid}'))
    return AnalysisView(duration=(word_data or {}).get('duration') or beats.get('seconds'),
                        language=(classify or {}).get('language') or (word_data or {}).get('language'),
                        format=(classify or {}).get('format'), bpm=beats.get('bpm'), speakers=speaker_views,
                        structure=structure.get('sections', []), lines=lines,
                        words=(word_data or {}).get('words', []) if words and word_data else None)


def project_view(project: Project, full: bool = False, activity: Activity | None = None,
                 queue: dict | None = None) -> ProjectView:
    manifest = project.manifest()
    value = project.input
    steps = [StepView(name=name, state=state.state, error=state.error,
                      seconds=round(state.finished_at - state.started_at, 1) if state.finished_at and state.started_at
                      and state.state == 'done' else None)
             for name in STEP_NAMES if (state := manifest.steps.get(name))]
    # A held writing step (its inputs changed after the plan was written) shows as pending: "plan out of date".
    held = project.state().get('held') or {}
    steps = [s.model_copy(update={'state': 'pending'}) if s.name in held and s.state == 'done' else s for s in steps]
    speakers = project.view('analysis/speakers.json') or {}
    grid = project.view('plan/grid.json')
    edits = project.edits()
    cast = project.view('plan/cast.json')
    building = bool(activity and activity.step in ('assemble', 'deliver'))
    return ProjectView(
        id=project.id, title=value.title, revision=manifest.revision, analysis_revision=manifest.analysis_revision,
        state=manifest.state, waiting_for=manifest.waiting_for, blocked=manifest.blocked,
        stop_after=value.options.stop_after, activity=activity, input=value, steps=steps,
        analysis=analysis_view(project, full),
        suggestions=SpeakerSuggestions.model_validate(speakers.get('suggestions') or {}),
        cast=Cast.model_validate(cast) if cast else None,
        parts=parts_view(project, queue),
        chat=[ChatView(id=m.id, role=m.role, text=m.text, parts=m.parts, applied=bool(m.applied_in) or m.role == 'director')
              for m in project.chat()],
        estimate=estimate(project, grid), final=final_view(project, building))


def summary(project: Project) -> ProjectSummary:
    manifest = project.manifest()
    value = project.input
    grid = project.read('plan/grid.json') or {}
    takes = project.takes()
    done = sum(1 for p in grid.get('parts', []) if any(t['status'] == 'succeeded' for t in takes.get(str(p['index']), [])))
    poster = next((f'/api/jobs/{t["job_id"]}/poster' for p in grid.get('parts', [])
                   for t in takes.get(str(p['index']), []) if t['status'] == 'succeeded' and t.get('job_id')), None)
    words = project.read('analysis/words.json') or {}
    duration = words.get('duration') or (sum(p['keep'] for p in grid.get('parts', [])) / 24 if grid.get('parts') else None)
    return ProjectSummary(id=project.id, title=value.title, state=manifest.state, waiting_for=manifest.waiting_for,
                          blocked=manifest.blocked, created_at=value.created_at, updated_at=manifest.updated_at,
                          format=value.format, poster_url=poster, duration=duration,
                          progress=Progress(done=done, total=len(grid.get('parts', []))))


def trash(project: Project) -> Path:
    target = root() / '.trash' / f'{project.id}-{int(time.time())}'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(project.folder), str(target))
    return target


def has_hard_problem(take: dict) -> bool:
    qa = take.get('qa') or {}
    problems = list(qa.get('problems') or []) + list((qa.get('second_check') or {}).get('problems') or [])
    return qa.get('severity') == 'hard' or any(p.get('class') in HARD_QA_CLASSES for p in problems)


def snap_render(keep: int, spare: int = 4) -> int:
    """The H3 grid (design 0.9): render = 5 + 17*ceil(max(0, keep + spare - 5)/17)."""
    return 5 + 17 * math.ceil(max(0, keep + spare - 5) / 17)
