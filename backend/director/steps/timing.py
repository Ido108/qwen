"""timing (design 10.7, 4.14): the per-shot frame table of every part, before anything is written. Pure code."""
from __future__ import annotations
from ..plan import gridding, store, timing
from ..plan.parts import NO_SING_REQUEST, SING_REQUEST, lipsync_plan
from ..plan.stepkit import PlanStep, is_music, load_coverage, playbook_of, timeline
from ..schemas import Cast, Grid, Timing


def shots_of(part, cover: dict, pb) -> int:
    fewest, _ = pb.shots_for(part.end - part.start)
    if pb.config.get('shots_from') == 'coverage' and isinstance(cover.get('shots'), list) and cover['shots']:
        return len(cover['shots'])
    if isinstance(cover.get('shots'), int):
        return cover['shots']
    return fewest


def plan_lipsync(p, grid: Grid, cast: Cast) -> dict:
    pb = playbook_of(p)
    data = store.input_of(p)
    option = data.options.lipsync
    if option == 'auto' and is_music(p) and NO_SING_REQUEST.search(data.brief or ''):
        option = 'none'             # the brief asks for a clip without singing (abstract, story only)
    elif option == 'auto' and is_music(p) and SING_REQUEST.search(data.brief or ''):
        option = 'speakers'         # 9.3: the brief asks the singer to sing
    return lipsync_plan(grid.parts, cast, option, pb.config['lipsync_default'], is_music(p), load_coverage(p),
                        data.options.lipsync_amount)


class TimingStep(PlanStep):
    name = 'timing'
    needs = ('coverage',)
    reads = ('input.json', 'plan/grid.json', 'plan/coverage.json', 'plan/cast.json', 'analysis/words.json',
             'analysis/speakers.json', 'analysis/singers.json', 'analysis/classify.json')

    def extra_inputs(self, p) -> dict:
        return {'playbook': playbook_of(p).versions}

    def run(self, p, ctx):
        pb = playbook_of(p)
        grid = store.load(p, 'plan/grid.json', Grid)
        cast = store.load(p, 'plan/cast.json', Cast) or Cast()
        coverage = load_coverage(p)
        lines = timeline(p)
        lipsync = plan_lipsync(p, grid, cast)
        # keyframe: one drawn first frame per part, so a part is one continuous shot (no cuts inside it)
        single = store.input_of(p).options.technique == 'keyframe'
        tables = []
        for part in grid.parts:
            ids = [l['id'] for l in gridding.part_lines(part.start, part.end, lines)]
            table = timing.shot_table(part, 1 if single else shots_of(part, coverage.get(part.index, {}), pb),
                                      ids if len(ids) == len(part.lines) else None)
            if lipsync.get(part.index):
                speaker = lipsync[part.index][1]
                own = [line for line in part.lines if line.speaker == speaker] or part.lines
                table.lipsync_shot = timing.lipsync_shot(table, max(own, key=lambda line: line.dur))
                # In a song the singer sings in every shot that holds one of his lines; in speech one shot.
                full = is_music(p) and store.input_of(p).options.lipsync_amount == 'full'
                sung = {timing.lipsync_shot(table, line) for line in own if line.voice in ('lead', 'both')}
                table.lipsync_shots = sorted(sung or {table.lipsync_shot}) if full else [table.lipsync_shot]
            tables.append(table)
        return {'plan/timing.json': store.save(p, 'plan/timing.json', Timing(parts=tables))}


STEP = TimingStep()
