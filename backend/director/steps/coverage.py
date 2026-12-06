"""coverage for songs (design 10.2, 4.10): per part the number of shots inside the playbook range, the line plan,
the setting, solo and back-and-forth. Speech formats get their coverage in the grid step."""
from __future__ import annotations
from ..plan import briefs, store
from ..plan.stepkit import PlanStep, call_or_none, is_music, playbook_of
from ..schemas import Cast, Coverage, Grid, MusicCoveragePart, Structure


def fallback_part(part, fewest: int) -> MusicCoveragePart:
    voices = [line.voice for line in part.lines if line.voice in ('lead', 'choir', 'both')]
    plan = [f'{v}: {"one character alone" if v == "lead" else "group"}' for v in voices[:fewest]]
    return MusicCoveragePart(index=part.index, shots=fewest, line_plan=plan)


class CoverageStep(PlanStep):
    name = 'coverage'
    needs = ('grid',)
    reads = ('input.json', 'plan/grid.json', 'plan/cast.json', 'analysis/structure.json', 'analysis/classify.json')

    def applies(self, p) -> bool:
        return is_music(p)

    def extra_inputs(self, p) -> dict:
        return {'playbook': playbook_of(p).versions}

    def run(self, p, ctx):
        pb = playbook_of(p)
        grid = store.load(p, 'plan/grid.json', Grid)
        cast = store.load(p, 'plan/cast.json', Cast) or Cast()
        structure = store.load(p, 'analysis/structure.json', Structure)
        facts = {
            'brief': store.input_of(p).brief,
            'cast': [c.model_dump(include={'id', 'name', 'kind', 'on_screen'}) for c in cast.characters],
            'story_beats': [b.model_dump() for b in (structure.story_beats if structure else [])],
            'parts': [{'index': part.index, 'seconds': round(part.end - part.start, 2), 'kind': part.kind,
                       'section': part.section, 'shots_range': list(pb.shots_for(part.end - part.start)),
                       'lines': [line.model_dump(include={'at', 'dur', 'voice'}) for line in part.lines]}
                      for part in grid.parts],
        }
        answer = call_or_none(ctx, 'plan', self.name, lambda level: briefs.coverage_music(pb, facts, []),
                              'coverage_music')
        planned = {part['index']: part for part in (answer or {}).get('parts', [])}
        parts = []
        for part in grid.parts:
            fewest, most = pb.shots_for(part.end - part.start)
            if part.index in planned:
                item = MusicCoveragePart.model_validate(planned[part.index])
                item.shots = min(most, max(fewest, item.shots))
                parts.append(item)
            else:
                parts.append(fallback_part(part, fewest))
        return {'plan/coverage.json': store.save(p, 'plan/coverage.json', Coverage(parts=parts))}


STEP = CoverageStep()
