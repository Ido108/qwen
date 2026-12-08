"""What the write, fix and rewrite calls get per part, and how a written part becomes a ScriptPart."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from ..schemas import Cast, GridPart, PartTiming, ScriptPart, Validation, WrittenPart
from . import briefs, gridding, store
from .composer import full_description
from .parts import audio_source, engine_for, referenced
from .stepkit import PlanData, call, is_music, load_coverage, load_story, timeline
from .validators import cast_in, fix_text_risks

PARALLEL = 3


def cast_facts(cast: Cast) -> list[dict]:
    return [{'token': '{' + c.id + '}', 'id': c.id, 'name': c.name, 'kind': c.kind, 'on_screen': c.on_screen,
             'description': full_description(c), 'identity_marks': c.identity_marks, 'has_reference': referenced(c)}
            for c in cast.characters]


class Writing:
    """The per-part facts of one project, built once for a writing step."""

    def __init__(self, p, data: PlanData | None = None):
        from ..steps.timing import plan_lipsync
        self.p = p
        self.data = data or PlanData(p)
        self.pb = self.data.playbook
        self.music = is_music(p)
        self.coverage = load_coverage(p)
        self.story = load_story(p)
        self.lipsync = plan_lipsync(p, self.data.grid, store.load(p, 'plan/cast.json', Cast) or Cast())
        self.no_audio_model = self.data.input.audio is None and self.data.input.options.voice_mode == 'model'
        coverage = store.load(p, 'plan/coverage.json') or {}
        self.setups = {s['code']: s for s in coverage.get('setups', [])}
        self.names = {c.id: c.name for c in self.data.cast.characters}
        self.lines = timeline(p, edits=True)

    def grid_part(self, index: int) -> GridPart:
        return next(part for part in self.data.grid.parts if part.index == index)

    def common(self, level: str) -> dict:
        words = self.pb.config['words']
        return {'format': self.pb.name, 'brief': self.data.input.brief, 'content_level': level,
                'ending_sentence': self.data.ending, 'words_per_part': [words['min'], words['max']],
                'cast': cast_facts(self.data.cast)}

    def part(self, index: int) -> dict:
        part, timing = self.grid_part(index), self.data.timing[index]
        lipsync = self.lipsync.get(index)
        cover = self.coverage.get(index, {})
        own = gridding.part_lines(part.start, part.end, self.lines)
        ids = [line['id'] for line in own]
        texts = [line['text'] for line in own] if len(own) == len(part.lines) else [''] * len(part.lines)
        speaker_name = lambda s: self.names.get(self.data.cast.speaker_map.get(s or '', ''), s)
        facts = {
            'index': index, 'start': part.start, 'end': part.end, 'seconds': round(part.end - part.start, 2),
            'kind': part.kind, 'section': part.section, 'words_for_meaning_only': part.words,
            'lines': [{**({'id': ids[n]} if len(ids) == len(part.lines) else {}), 'at': line.at, 'dur': line.dur,
                       'speaker': speaker_name(line.speaker), 'voice': line.voice, 'text_for_meaning_only': text}
                      for n, (line, text) in enumerate(zip(part.lines, texts))],
            'shots': timing.shots,
            'timing': [s.model_dump(by_alias=True, include={'shot', 'from_', 'to', 'visible_to', 'lines', 'voices'})
                       for s in timing.table],
            'story': {k: v for k, v in self.story.get(index, {}).items() if k in ('idea', 'setting', 'beat')},
            'lipsync': {'character': lipsync[0], 'shots': timing.lipsync_shots or [timing.lipsync_shot]} if lipsync else None,
            'neighbor_settings': [self.story.get(i, {}).get('setting') for i in (index - 1, index + 1)
                                  if i in self.story],
            'notes_for_this_part': [m.text for m in store.pending_messages(self.p, index) if m.parts],
        }
        if self.music:
            facts['coverage'] = {k: cover.get(k) for k in ('line_plan', 'setting', 'solo', 'back_and_forth')}
        elif cover:
            facts['coverage'] = {'setup': cover.get('setup'), 'voice_over': cover.get('voice_over'),
                                 'speaker_visible': cover.get('speaker_visible'),
                                 'shots': [{**s, 'description': self.setups.get(s['setup'], {})}
                                           for s in cover.get('shots', [])]}
        return facts

    def visible(self, index: int) -> list[str]:
        cover = self.coverage.get(index, {})
        seen = []
        for shot in cover.get('shots', []) if isinstance(cover.get('shots'), list) else []:
            for cid in self.setups.get(shot['setup'], {}).get('visible', []):
                if cid not in seen:
                    seen.append(cid)
        return seen

    def script_part(self, index: int, written: dict, previous: ScriptPart | None = None) -> ScriptPart:
        """A written part with the code-owned fields; Ido's part edits win."""
        timing = self.data.timing[index]
        edit = store.edits_of(self.p).parts.get(str(index))
        sent = edit.model_fields_set if edit else set()
        prompt = edit.writer_prompt if 'writer_prompt' in sent and edit.writer_prompt else (
            previous.writer_prompt if previous and edit and edit.locked else fix_text_risks(written.get('prompt', '')))
        if self.music or not self.visible(index):
            cast_ids = cast_in(prompt, self.data.cast)
        else:
            cast_ids = self.visible(index)
        if 'cast' in sent and edit.cast is not None:
            cast_ids = list(edit.cast)
        lipsync = self.lipsync.get(index)
        source = audio_source(lipsync, self.music, self.no_audio_model)
        values = {
            'index': index, 'cast': cast_ids, 'lipsync': lipsync[0] if lipsync else None, 'audio_source': source,
            'shots': timing.shots, 'lipsync_shot': timing.lipsync_shot,
            'lipsync_shots': timing.lipsync_shots or ([timing.lipsync_shot] if timing.lipsync_shot else []),
            'line_plan': written.get('line_plan') or [], 'setting': written.get('setting') or '',
            'idea': written.get('idea') or '', 'writer_prompt': prompt,
            'locked': bool(edit and edit.locked), 'pinned_take': edit.pinned_take if edit else None,
            'notes': [m.id for m in store.pending_messages(self.p, index)],
        }
        values['engine'] = engine_for(values['cast'], self.data.cast)
        if 'lipsync' in sent:
            values['lipsync'] = edit.lipsync
        if 'audio_source' in sent and edit.audio_source:
            values['audio_source'] = edit.audio_source
        if 'engine' in sent and edit.engine:
            values['engine'] = edit.engine
        if 'pictures' in sent:
            values['pictures'] = edit.pictures or {}
        if 'opening_picture' in sent:
            values['first_frame'] = edit.opening_picture
        if values['lipsync'] is None:
            values['lipsync_shot'] = None
            values['lipsync_shots'] = []
        return ScriptPart(**values, validation=Validation())

    def fixed(self, index: int, previous: ScriptPart | None) -> bool:
        """Locked parts and parts with an edited writer prompt are never written again."""
        edit = store.edits_of(self.p).parts.get(str(index))
        return bool(edit and ((edit.locked and previous) or ('writer_prompt' in edit.model_fields_set
                                                               and edit.writer_prompt)))


def run_groups(indexes: list[int], size: int, work) -> dict[int, dict]:
    """`work(group)` returns written parts; groups run up to 3 at a time. Answers merge by index."""
    groups = [indexes[i:i + size] for i in range(0, len(indexes), size)]
    out: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        for parts in pool.map(work, groups):
            for part in parts:
                out[part['index']] = part
    return out


def written(answer: dict | None, allowed: set[int]) -> list[dict]:
    parts = [WrittenPart.model_validate(part).model_dump() for part in (answer or {}).get('parts', [])]
    return [part for part in parts if part['index'] in allowed]


def call_fix(ctx, w: Writing, step: str, items: list[dict], level: str, notes: list[str]) -> list[dict]:
    """One fix call for parts that each carry `problems` and their current `prompt`."""
    data = {**w.common(level), 'parts': items}
    answer = call(ctx, 'write', step,
                  lambda lv: briefs.fix(w.pb, lv, {**data, 'content_level': lv}, notes), 'fix', level=level)
    return written(answer, {item['index'] for item in items})
