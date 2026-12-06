"""story (design 11.1): one call over the whole timeline decides the arc, the peaks and per part one idea and one
setting, so writers working in parallel groups never contradict each other."""
from __future__ import annotations
from ..plan import briefs, store
from ..plan.stepkit import PlanData, PlanStep, call, load_coverage, playbook_of
from ..plan.writing import cast_facts
from ..schemas import Story, StoryPart, Structure

READS = ('input.json', 'plan/grid.json', 'plan/timing.json', 'plan/coverage.json', 'plan/cast.json',
         'analysis/structure.json', 'analysis/classify.json')


class StoryStep(PlanStep):
    name = 'story'
    needs = ('timing',)
    reads = READS

    def extra_inputs(self, p) -> dict:
        return {'playbook': playbook_of(p).versions}

    def run(self, p, ctx):
        data = PlanData(p)
        pb = data.playbook
        structure = store.load(p, 'analysis/structure.json', Structure)
        coverage = load_coverage(p)
        names = {c.id: c.name for c in data.cast.characters}
        facts = {
            'format': pb.name, 'brief': data.input.brief, 'cast': cast_facts(data.cast),
            'sections': [s.model_dump() for s in store.sections_of(p)],
            'story_beats': [b.model_dump() for b in (structure.story_beats if structure else [])],
            'parts': [{'index': part.index, 'start': part.start, 'end': part.end, 'kind': part.kind,
                       'section': part.section, 'words_for_meaning_only': part.words,
                       'lines': [{'at': l.at, 'dur': l.dur, 'voice': l.voice,
                                  'speaker': names.get(data.cast.speaker_map.get(l.speaker or '', ''), l.speaker)}
                                 for l in part.lines],
                       'shots': data.timing[part.index].shots,
                       'coverage': {k: v for k, v in coverage.get(part.index, {}).items() if k != 'index'}}
                      for part in data.grid.parts],
        }
        notes = store.pending_notes(p)
        answer = call(ctx, 'write', self.name,
                      lambda level: briefs.story(pb, {**facts, 'content_level': level}, notes), 'story',
                      level=data.level)
        given = {part['index']: part for part in answer['parts']}
        sections = {part.index: part.section or '' for part in data.grid.parts}
        parts = [StoryPart.model_validate(given[i]) if i in given else
                 StoryPart(index=i, idea=f'the {sections[i]} goes on', setting=(coverage.get(i) or {}).get('setting', ''))
                 for i in sorted(sections)]
        story = Story(arc=answer['arc'], peaks=[i for i in answer.get('peaks', []) if i in sections], parts=parts)
        return {'plan/story.json': store.save(p, 'plan/story.json', story)}


STEP = StoryStep()
