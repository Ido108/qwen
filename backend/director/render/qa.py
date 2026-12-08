"""Checking every take (design 13): code checks, a vision check over 8-frame sheets with the part's reference picture,
an independent second check of the hard classes, a strict second look at soft-only redo verdicts, and the take choice.
"""
from __future__ import annotations
import io
from pathlib import Path
import numpy as np
from PIL import Image
from ...llm.api import Attachment
from ..schemas import HARD_QA_CLASSES, llm_schema
from . import cuts, files, joins, sheets
from . import ffmpeg as ff

GROUP = 6
HARD_TAKE = 'This take has a problem that cannot be used.'
CLASSES = {
    'off_model': 'a lead without the identity marks of the reference, a wrong face, a boyish or child-like lead',
    'off_style': 'a shot or a figure drawn or filmed in another style than the rest of the part',
    'child_like': 'any person or figure that looks under 18, also in crowds, on screens and in the background',
    'text_or_stamps': 'readable text, letters, numbers, logos or the red name stamps of the reference picture',
    'graphic': 'content above the content level of the project, gore or wounds',
    'broken': 'melted faces, extra limbs, merged bodies, frozen or broken frames, the same person twice in one '
              'frame, a face or body laid over another shot (a double exposure or a half dissolve)',
    'line_not_shown': 'a shot that does not show the topic of its line',
    'wrong_mouth': 'a person who should keep the mouth closed is talking or singing, or the lip-sync person is not',
    'missing_planned_shot': 'a planned shot that never appears',
}
NEVER_FLAG = ('the intended implied content of the content level', 'closed-lip grins and smiles',
              'the stylized proportions of the chosen style', 'a held last frame',
             'the "part k @ seconds" labels drawn on the sheet itself')
LEVELS = {'clean': 'clean: no innuendo; kisses and hugs are fine',
          'implied': 'implied: innuendo the way a TV cartoon shows it, undressed only chest-up with a towel or blanket, '
                     'never crotch, hip or butt framing',
          'bold': 'bold: intimacy shown implied by framing (shoulders-up), never visible genitals, never explicit'}


def _system(level: str, classes: dict, strict: bool = False) -> str:
    lines = ['You check finished video takes of a film, one part at a time. For every part you get a sheet of 8 frames '
             'from the part (labelled "part k @ seconds") and, when the part has one, the reference picture of its '
             'characters ("reference for part k"). Judge only what you see.',
             f'Content level of this project: {LEVELS[level]}. Every person must be an adult.',
             'Problem classes:'] + [f'- {name}: {text}' for name, text in classes.items()]
    lines += ['Never flag: ' + '; '.join(NEVER_FLAG) + '.',
              'For every part answer {"index", "verdict": "ok" or "redo", "severity": "hard" when a problem is '
              f'{", ".join(HARD_QA_CLASSES)}, else "soft" (null when ok), "problems": [{{"class", "shot", "detail"}}], '
              '"fix": one imperative sentence for the writer}. Answer every part you were given.']
    if strict:
        lines.append('This is a second look at problems another check reported. Be strict, do not invent problems: '
                     'answer "redo" only when you see the problem yourself.')
    return '\n'.join(lines)


def _jpeg(path: Path, width: int | None = None) -> bytes:
    with Image.open(path) as image:
        image = image.convert('RGB')
        if width and image.width != width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=88)
        return buffer.getvalue()


def reference_picture(p, take: dict) -> Path | None:
    """The part's reference picture as the second QA image: the lineup, or the separate faces in one row."""
    found = [files.path(p, f) for f in take.get('ref_files') or [] if files.path(p, f).is_file()]
    if len(found) <= 1:
        return found[0] if found else None
    out = files.path(p, f'renders/sheets/ref_t{take["seed"]}.jpg')
    if not out.is_file():
        images = []
        for f in found:
            with Image.open(f) as image:
                images.append(image.convert('RGB'))
        height = min(image.height for image in images)
        images = [image.resize((round(image.width * height / image.height), height)) for image in images]
        row = Image.new('RGB', (sum(image.width for image in images), height), (250, 250, 250))
        x = 0
        for image in images:
            row.paste(image, (x, 0))
            x += image.width
        out.parent.mkdir(parents=True, exist_ok=True)
        row.save(out, quality=88)
    return out


def code_checks(video: Path, render: int, keep: int, shots: int, lipsync: bool, width: int, height: int,
                own_audio: bool, ffmpeg: str | None = None) -> tuple[dict, list[dict], dict]:
    """(checks, problems, join) without an LLM: frame count, size, sound, black, frozen, cuts vs planned shots,
    and whether the join finds a clean end in the rate band."""
    f = cuts.frames(video, ffmpeg)
    n = len(f)
    info = ff.probe(video)
    tail = cuts.detect_tail(f)
    found = sorted(set(cuts.detect(f) + tail))
    join = joins.plan_join(found, n, keep, lipsync)
    samples = sorted(set(np.linspace(0, max(0, n - 1), 5).round().astype(int))) if n else []
    luma = [float((f[i] * (0.299, 0.587, 0.114)).sum(-1).mean()) for i in samples]
    black = sum(value <= 8 for value in luma) >= 3 if luma else True
    moving = [float(np.abs(f[a] - f[b]).mean()) > 0.5 for a, b in zip(samples, samples[1:])]
    frozen = not moving or sum(moving) < len(moving) / 2
    expected = shots - 1
    checks = {'frames_ok': n == render, 'cuts': found, 'expected_cuts': expected, 'tail_sliver': bool(tail),
              'black': black, 'frozen': frozen, 'n': n,
              'size_ok': (info['width'], info['height']) == (width, height), 'has_audio': info['has_audio']}
    problems = []
    if not checks['frames_ok']:
        problems.append({'class': 'broken', 'shot': None, 'detail': f'The video has {n} frames, {render} were asked.'})
    if not checks['size_ok']:
        problems.append({'class': 'broken', 'shot': None, 'detail': f'The video is {info["width"]}x{info["height"]}.'})
    if black:
        problems.append({'class': 'broken', 'shot': None, 'detail': 'The video is black.'})
    if frozen:
        problems.append({'class': 'broken', 'shot': None, 'detail': 'The picture does not move.'})
    if own_audio and not info['has_audio']:
        problems.append({'class': 'broken', 'shot': None, 'detail': 'The video has no sound.'})
    if len([x for x in found if x <= keep + 8]) < expected - 1:
        problems.append({'class': 'missing_planned_shot', 'shot': shots,
                         'detail': f'{len(found)} cuts found, {expected} planned.'})
    # A shot under joins.MIN frames inside the kept frames flashes by (the join only trims slivers at the ends).
    a, b = join['a'], join['b']
    edges = [a] + [x for x in found if a < x < b] + [b]
    flashes = [(x, y) for x, y in zip(edges, edges[1:]) if y - x < joins.MIN and not (x == a and y == b)]
    checks['flash_shots'] = flashes
    if flashes:
        problems.append({'class': 'broken', 'shot': None,
                         'detail': f'A shot of {min(y - x for x, y in flashes)} frames flashes by inside the part.'})
    # The timing table (10.7) plans the last shot to run into the tail, so ending inside it at keep (rate 1.0) is the
    # planned end; only an end that had to be retimed outside the band is a problem a new take can fix.
    if not join['clean'] and not joins.LOW <= join['rate'] <= joins.HIGH:
        problems.append({'class': 'no_clean_end', 'shot': None, 'detail': 'No cut near the end of the kept frames.'})
    return checks, problems, join


def _brief(index: int, script_part, gpart, timing, cast) -> str:
    names = {c.id: c for c in cast.characters}
    lines = [f'Part {index}: {gpart.keep / 24:.1f} s, {script_part.shots} shots. Setting: {script_part.setting or "-"}.']
    if timing:
        for span in timing.table:
            lines.append(f'  shot {span.shot}: {span.from_:.1f} to {span.to:.1f} s')
    if script_part.line_plan:
        lines.append('  Line topics: ' + ' | '.join(script_part.line_plan))
    for cid in script_part.cast:
        if cid in names:
            c = names[cid]
            marks = ', '.join(c.identity_marks) or c.look
            lines.append(f'  Cast: {c.name} ({c.gender}, {c.age or "adult"}): {marks}')
    if script_part.lipsync and script_part.lipsync in names:
        shots = script_part.lipsync_shots or [script_part.lipsync_shot or (timing.lipsync_shot if timing else None)]
        lines.append(f'  Lip sync: {names[script_part.lipsync].name} sings or speaks in shot '
                     f'{", ".join(str(s) for s in shots)}; every other mouth stays closed.')
    else:
        lines.append('  Lip sync: nobody; every mouth stays closed.')
    return '\n'.join(lines)


def _filler_brief(index: int, script_part, gpart) -> str:
    return (f'Part {index}: {gpart.keep / 24:.1f} s, 1 shot. A wide shot of {script_part.setting or "the place"} '
            'with no people and no animals in view. Lip sync: nobody.')


def _ask(ctx, step: str, system: str, items: list[dict]) -> tuple[dict[int, dict], str]:
    attachments = []
    for item in items:
        attachments.append(Attachment('image', 'image/jpeg', _jpeg(item['sheet']), f'part {item["index"]} sheet'))
        if item['reference']:
            attachments.append(Attachment('image', 'image/jpeg', _jpeg(item['reference'], 768),
                                          f'reference for part {item["index"]}'))
    user = 'Check these parts.\n\n' + '\n\n'.join(item['brief'] for item in items)
    answer, result = ctx.llm.call_json('check', step, system, user, llm_schema('qa'), tuple(attachments))
    verdicts = {v['index']: v for v in answer['parts']}
    missing = [item['index'] for item in items if item['index'] not in verdicts]
    if missing:
        raise RuntimeError(f'The check gave no answer for part {", ".join(map(str, missing))}.')
    return verdicts, f'{result.model}/{result.auth_mode}'


def _verdict(problems: list[dict], checked_by: list[str], second: dict | None = None, fix: str = '') -> dict:
    hard = any(pr['class'] in HARD_QA_CLASSES for pr in problems)
    return {'verdict': 'redo' if problems else 'ok', 'severity': 'hard' if hard else ('soft' if problems else None),
            'problems': problems, 'checked_by': checked_by, 'second_check': second, 'fix': fix}


def _groups(items: list[dict]) -> list[list[dict]]:
    """At most 6 parts per call and one take per part in a call (the answers are keyed by part)."""
    groups: list[list[dict]] = []
    for item in items:
        group = next((g for g in groups if len(g) < GROUP and all(x['index'] != item['index'] for x in g)), None)
        if group is None:
            groups.append(group := [])
        group.append(item)
    return groups


def vision(ctx, items: list[dict], level: str) -> dict[int, dict]:
    """The vision check, the hard check (always) and the strict check for soft-only redo verdicts, combined."""
    first, by_first = _ask(ctx, 'qa', _system(level, CLASSES), items)
    hard_classes = {k: v for k, v in CLASSES.items() if k in HARD_QA_CLASSES}
    hard, by_hard = _ask(ctx, 'hard_check', _system(level, hard_classes), items)
    soft_redo = [item for item in items if first[item['index']]['verdict'] == 'redo'
                 and not any(pr['class'] in HARD_QA_CLASSES for pr in first[item['index']]['problems'])
                 and not any(pr['class'] in HARD_QA_CLASSES for pr in hard[item['index']]['problems'])]
    strict, by_strict = _ask(ctx, 'qa_second', _system(level, CLASSES, strict=True), soft_redo) if soft_redo else ({}, '')
    out = {}
    for item in items:
        index = item['index']
        redo = first[index]['verdict'] == 'redo'
        found = [pr for pr in first[index]['problems'] if pr['class'] != 'no_clean_end'
                 and (redo or pr['class'] in HARD_QA_CLASSES)]
        found += [pr for pr in hard[index]['problems'] if pr['class'] in HARD_QA_CLASSES and pr not in found]
        if redo and not found:
            found = [{'class': 'broken', 'shot': None, 'detail': first[index].get('fix') or 'The check asked for a redo.'}]
        second = None
        if index in strict:
            second = _verdict([pr for pr in strict[index]['problems']] if strict[index]['verdict'] == 'redo' else [],
                              [by_strict])
            if strict[index]['verdict'] == 'ok':
                found = []      # the strict look did not see the soft problems: they do not stand
        out[index] = {'problems': found, 'checked_by': [by_first, by_hard], 'second': second,
                      'fix': first[index].get('fix', '')}
    return out


def check_takes(p, ctx, only: list[int] | None = None) -> list[tuple[int, int]]:
    """Check every finished take that has no verdict yet; then choose the take of each part again."""
    options, inp = files.options(p), files.project_input(p)
    script = {x.index: x for x in files.script(p).parts}
    grid = {x.index: x for x in files.grid(p).parts}
    timing, cast = files.timing(p), files.cast(p)
    state = files.state(p)
    own_audio = inp.audio is None and options.voice_mode == 'model'
    todo = [(int(key), take) for key, history in files.takes(p).items() for take in history
            if take['status'] == 'succeeded' and take.get('qa') is None and (only is None or int(key) in only)
            and int(key) in script and int(key) in grid]     # takes of parts an older plan had are history only
    results: dict[tuple[int, int], dict] = {}
    items = []
    for index, take in todo:
        part, gpart = script[index], grid[index]
        filler = files.part_state(state, index).get('filler_take') == take['take']
        shots = 1 if filler else part.shots
        checks, problems, join = code_checks(Path(take['video_path']), gpart.render, gpart.keep, shots,
                                             bool(part.lipsync) and not filler, options.width, options.height,
                                             own_audio, ctx.ffmpeg)
        sheet = sheets.qa_sheet(Path(take['video_path']), join['a'], join['b'], gpart.keep,
                                files.path(p, f'renders/sheets/p{index:02d}_t{take["take"]}.jpg'), index, ctx.ffmpeg)
        results[(index, take['take'])] = {'checks': checks, 'code': problems}
        if checks['black']:
            continue        # nothing to look at
        # Every other take is looked at, a filler and a take broken by code too: the hard classes are checked on
        # anything that may end up in the film.
        items.append({'index': index, 'take': take['take'], 'sheet': sheet,
                      'reference': None if filler else reference_picture(p, take),
                      'brief': _filler_brief(index, part, gpart) if filler
                      else _brief(index, part, gpart, timing.get(index), cast)})
    for group in _groups(items):
        for index, seen in vision(ctx, group, options.content_level).items():
            number = next(item['take'] for item in group if item['index'] == index)
            results[(index, number)]['seen'] = seen
    with files.lock(p):
        data = files.takes(p)
        for (index, number), result in results.items():
            seen = result.get('seen') or {'problems': [], 'checked_by': ['code'], 'second': None, 'fix': ''}
            take = data[str(index)][number - 1]
            take['checks'] = result['checks']
            take['qa'] = _verdict(seen['problems'] + result['code'], seen['checked_by'], seen['second'], seen['fix'])
            ctx.log({'event': 'qa_verdict', 'part': index, 'take': number, 'verdict': take['qa']['verdict'],
                     'problems': [pr['class'] for pr in take['qa']['problems']]})
        for index in {index for index, _ in results}:
            _mark_chosen(data[str(index)], files.part_state(state, index), script[index].pinned_take)
        files.save_takes(p, data)
    return list(results)


def has_hard(take: dict) -> bool:
    return any(pr['class'] in HARD_QA_CLASSES for pr in (take.get('qa') or {}).get('problems', []))


def acceptable(take: dict) -> bool:
    return (take['status'] == 'succeeded' and bool(take.get('qa')) and not has_hard(take)
            and (take['qa']['verdict'] == 'ok' or take.get('accepted_by_user', False)))


def best_take(history: list[dict], part_state: dict, pinned: int | None) -> int | None:
    """No hard problem first, then the fewest soft problems (a take Ido accepted counts as none), then the latest.
    A pinned take or the take Ido chose wins; a take with a hard problem is never chosen."""
    usable = [t for t in history if t['status'] == 'succeeded' and t.get('qa') and not has_hard(t)]
    numbers = {t['take'] for t in usable}
    for wanted in (pinned, part_state.get('chosen_by_user')):
        if wanted in numbers:
            return wanted
    if not usable:
        return None
    best = min(usable, key=lambda t: (0 if acceptable(t) else len(t['qa']['problems']), -t['take']))
    return best['take']


def _mark_chosen(history: list[dict], part_state: dict, pinned: int | None) -> int | None:
    best = best_take(history, part_state, pinned)
    for take in history:
        take['chosen'] = take['take'] == best
    return best


def _set_choice(p, index: int, number: int, accept: bool) -> dict:
    with files.lock(p):
        data = files.takes(p)
        take = next((t for t in data.get(str(index), []) if t['take'] == number), None)
        if take is None:
            raise KeyError(f'Part {index} has no take {number}.')
        if take['status'] != 'succeeded' or has_hard(take):
            raise ValueError(HARD_TAKE)
        state = files.state(p)
        part_state = files.part_state(state, index)
        if accept:
            take['accepted_by_user'] = True
            part_state.pop('needs_you', None)
        part_state['chosen_by_user'] = number
        files.save_state(p, state)
        pinned = next((x.pinned_take for x in files.script(p).parts if x.index == index), None)
        _mark_chosen(data[str(index)], part_state, pinned)
        files.save_takes(p, data)
        return take


def accept(p, index: int, number: int) -> dict:
    """Use anyway: only a take whose problems are all soft (ValueError with the 409 text otherwise)."""
    return _set_choice(p, index, number, accept=True)


def choose(p, index: int, number: int) -> dict:
    """Use this take (never one with a hard problem)."""
    return _set_choice(p, index, number, accept=False)
