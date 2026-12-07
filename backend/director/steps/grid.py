"""grid (design 10.2 to 10.4): parts on the H3 frame grid, pure code for songs. For the speech formats the coverage
plan (setups and an ordered shot list) decides the cuts, so this step makes that LLM call too (logged as `coverage`),
normalizes the shots on the cut candidates and writes plan/coverage.json with the grid."""
from __future__ import annotations
from ..plan import briefs, gridding, store
from ..plan.stepkit import PlanStep, call_or_none, is_music, playbook_of, timeline
from ..schemas import Beats, Cast, Coverage, Grid, Setup, Speakers, SpeechCoveragePart, Words

ROUNDS = 3


def shot_issues(shots: list[dict], cfg: dict) -> list[str]:
    issues = [f'the shot at {s["start"]} lasts {round(s["end"] - s["start"], 2)} s'
              for n, s in enumerate(shots) if s['end'] - s['start'] > cfg['max_shot'] + 1e-6
              or (n < len(shots) - 1 and s['end'] - s['start'] < cfg['min_shot'] - 1e-6)]
    issues += [f'two shots in a row from setup {a["setup"]} at {b["start"]}'
               for a, b in zip(shots, shots[1:]) if a['setup'] == b['setup']]
    return issues


def fallback_setups(cast: Cast, speaker_chars: dict[str, str]) -> dict[str, list[str]]:
    on_screen = [c.id for c in cast.characters if c.on_screen]
    setups = {'A': on_screen}
    for char in dict.fromkeys(v for v in speaker_chars.values() if v in on_screen):
        setups[f'C{char[1:]}'] = [char]
    listeners = [c for c in on_screen if c not in speaker_chars.values()] or on_screen[1:] or on_screen
    setups['R'] = listeners[:1]
    return setups


def _beats(p, duration: float) -> Beats:
    return store.load(p, 'analysis/beats.json', Beats) or Beats(bpm=120, phase=0.0, seconds=duration, beat=0.5, bar=2.0)


def border_candidates(p) -> list[float]:
    """Where a part border may go (design 10.8), the same for the grid step and the border route."""
    cfg = playbook_of(p).config['grid']
    words = store.load(p, 'analysis/words.json', Words)
    lines = timeline(p)
    duration = words.duration if words else (lines[-1]['end'] if lines else 0.0)
    if is_music(p):
        return gridding.border_candidates(True, lines, _beats(p, duration), (), duration, cfg)
    speakers = store.load(p, 'analysis/speakers.json', Speakers) or Speakers()
    return gridding.border_candidates(False, lines, None, [c.t for c in speakers.cut_candidates])


def move_border(p, grid: Grid, after: int, t: float) -> Grid:
    """One border move with the project's candidates, words and grid settings (raises ValueError for the 400)."""
    words = store.load(p, 'analysis/words.json', Words)
    return gridding.move_border(grid, after, t, border_candidates(p), words.words if words else None,
                                playbook_of(p).config['grid'])


class GridStep(PlanStep):
    name = 'grid'
    needs = ('design',)
    reads = ('input.json', 'analysis/words.json', 'analysis/speakers.json', 'analysis/singers.json', 'analysis/beats.json',
             'analysis/structure.json', 'analysis/classify.json', 'plan/cast.json', 'plan/script_text.json')

    def extra_inputs(self, p) -> dict:
        edits = store.edits_of(p)
        return {'playbook': playbook_of(p).versions,
                'sections': [s.model_dump() for s in edits.sections] if edits.sections is not None else None,
                'borders': [b.model_dump() for b in edits.borders]}

    def run(self, p, ctx):
        pb = playbook_of(p)
        cfg = pb.config['grid']
        words = store.load(p, 'analysis/words.json', Words)
        speakers = store.load(p, 'analysis/speakers.json', Speakers) or Speakers()
        sections = store.sections_of(p)
        lines = timeline(p)
        duration = words.duration if words else (lines[-1]['end'] if lines else 0.0)
        outputs = {}
        if is_music(p):
            beats = _beats(p, duration)
            parts = gridding.music_grid(words, beats, sections, cfg, lines, duration)
        else:
            parts, coverage = self.speech(p, ctx, pb, cfg, words, speakers, sections, lines, duration)
            outputs['plan/coverage.json'] = store.save(p, 'plan/coverage.json', coverage)
        candidates = border_candidates(p)
        grid = Grid(spare_min=cfg.get('spare_frames', 4), parts=parts)
        for border in store.edits_of(p).borders:
            try:
                grid = gridding.move_border(grid, border.after, border.t, candidates,
                                            words.words if words else None, cfg)
            except ValueError as error:
                ctx.log({'type': 'border_skipped', 'after': border.after, 't': border.t, 'message': str(error)})
        outputs['plan/grid.json'] = store.save(p, 'plan/grid.json', grid)
        return outputs

    def speech(self, p, ctx, pb, cfg, words, speakers, sections, lines, duration):
        cast = store.load(p, 'plan/cast.json', Cast) or Cast()
        speaker_chars = {k: v for k, v in cast.speaker_map.items() if v.startswith('C')}
        on_screen = {c.id for c in cast.characters if c.on_screen}
        candidates = gridding.speech_candidates(speakers, lines)
        forced = [s.start for s in sections]
        facts = {
            'format': pb.name, 'duration': duration, 'request': store.input_of(p).brief,
            'cast': [c.model_dump(include={'id', 'name', 'kind', 'on_screen', 'gender', 'look'}) for c in cast.characters],
            'speaker_characters': speaker_chars,
            'lines': [{'id': l['id'], 'speaker': l['speaker'], 'on': l['start'], 'off': l['end'], 'text': l['text']}
                      for l in lines],
            'cut_candidates': candidates, 'sections': [s.model_dump() for s in sections],
        }
        issues, shots, setups, blocking = [], None, {}, []
        for _ in range(ROUNDS):
            answer = call_or_none(ctx, 'plan', 'coverage',
                                  lambda level: briefs.coverage_speech(pb, facts, [], issues), 'coverage_speech')
            if answer is None:
                break
            setups = {s['code']: [v for v in s['visible'] if v in on_screen] for s in answer['setups']}
            if not setups:
                issues = ['no setups']
                continue
            shots = gridding.normalize_shots(answer['shots'], setups, lines, candidates, forced, duration, cfg)
            issues = shot_issues(shots, cfg)
            blocking = answer.get('blocking', [])
            if not issues:
                break
        if issues or not shots:
            ctx.log({'type': 'fallback', 'step': 'coverage', 'issues': issues})
            setups = fallback_setups(cast, speaker_chars)
            planned = gridding.fallback_shots(lines, setups, speaker_chars, duration, cfg)
            shots = gridding.normalize_shots(planned, setups, lines, candidates, forced, duration, cfg)
            answer = None
        parts, cover = gridding.speech_grid(shots, setups, lines, words.words if words else [], speaker_chars,
                                            sections, cfg, duration)
        described = {s['code']: s for s in (answer or {}).get('setups', [])}
        coverage = Coverage(blocking=blocking,
                            setups=[Setup(**{**described.get(code, {}), 'code': code, 'visible': visible})
                                    for code, visible in setups.items()],
                            parts=[SpeechCoveragePart(**c) for c in cover])
        return parts, coverage


STEP = GridStep()
