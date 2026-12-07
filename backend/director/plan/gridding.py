"""Parts on the MiniMax H3 frame grid (design 10.1 to 10.4, 10.8).

A part keeps `keep` frames of a render of `render = 17n + 5` frames (at least 4 spare frames, at most 362). Parts are
contiguous in frames and section starts are forced cuts. The music grid is the clip3 plan_slots.py rules with playbook
parameters; the speech grid normalizes the coverage shot list on the cut candidates.
"""
from __future__ import annotations
import math
from ..schemas import Beats, GridLine, GridPart, Section, Speakers, Word, Words

FPS = 24
MAX_RENDER = 362
MIN_KEEP = 22
BORDER_SNAP = 1.0


def snap_render(keep: int, spare: int = 4) -> int:
    return max(22, 5 + 17 * math.ceil(max(0, keep + spare - 5) / 17))


def frames(start: float, end: float) -> tuple[int, int]:
    first = round(start * FPS)
    return first, round(end * FPS) - first


# ---- the timeline lines (one list for every step and the page: ids L0, L1, ... in time order) -------------------

def timeline_lines(words: Words | None, speakers: Speakers | None, music: bool, edits=None) -> list[dict]:
    """Song lines for music (turns when the voice split is missing), turns for speech, each
    {id, start, end, speaker, voice, singer, text}, with Ido's line edits (SpeakerEdits) applied."""
    speakers = speakers or Speakers()
    label_to_speaker = {label: s.id for s in speakers.speakers for label in s.labels}
    spoken = [w for w in (words.words if words else []) if w.type == 'word']
    lines = []
    if music and speakers.song_lines:
        only = speakers.speakers[0].id if len(speakers.speakers) == 1 else None    # one singer: every lead line is his
        for line in speakers.song_lines:
            inside = [w for w in spoken if line.start - 0.01 <= w.start < line.end + 0.01]
            counts: dict[str, float] = {}
            for w in inside:
                key = label_to_speaker.get(w.speaker or '', w.speaker)
                if key:
                    counts[key] = counts.get(key, 0) + w.end - w.start
            lines.append({'start': line.start, 'end': line.end, 'voice': line.voice, 'singer': line.singer,
                          'speaker': line.singer or (max(counts, key=counts.get) if counts else None)
                          or (only if line.voice in ('lead', 'both') else None),
                          'text': ' '.join(w.text for w in inside)})
    else:
        lines = [{'start': t.start, 'end': t.end, 'speaker': t.speaker, 'voice': None, 'singer': None, 'text': t.text}
                 for t in speakers.turns]
    lines.sort(key=lambda line: line['start'])
    merges = {m.from_: m.into for m in (edits.merges_accepted if edits else [])}
    for n, line in enumerate(lines):
        line['id'] = f'L{n}'
        line['speaker'] = merges.get(line['speaker'], line['speaker'])
        if edits:
            line['speaker'] = edits.line_speaker.get(line['id'], line['speaker'])
            line['voice'] = edits.line_voice.get(line['id'], line['voice'])
    return lines


def part_lines(start: float, end: float, lines: list[dict]) -> list[dict]:
    """The lines of a part: those that start inside it."""
    return [line for line in lines if start - 1e-6 <= line['start'] < end - 1e-6]


# ---- building parts ----------------------------------------------------------------------------------------------

def _part(index: int, start: float, end: float, reason: str, words: list[Word], lines: list[dict],
          sections: list[Section], cfg: dict, kind: str | None = None) -> GridPart:
    first, keep = frames(start, end)
    spoken = [w for w in words if w.type == 'word']
    inside = [w for w in spoken if start <= (w.start + w.end) / 2 < end]
    sung = sum(max(0.0, min(w.end, end) - max(w.start, start)) for w in spoken)
    own = part_lines(start, end, lines)
    section = None
    for s in sections:
        if s.start <= start + 1e-6:
            section = s.label
    if kind is None:
        kind = 'sung' if sung > cfg.get('singing_seconds', 0.6) else 'instrumental'
    return GridPart(index=index, start=round(start, 3), end=round(end, 3), first_frame=first, keep=keep,
                    render=snap_render(keep, cfg.get('spare_frames', 4)), kind=kind, section=section,
                    words=' '.join(w.text for w in inside),
                    lines=[GridLine(at=round(l['start'] - start, 2), dur=round(l['end'] - l['start'], 2),
                                    speaker=l['speaker'], voice=l['voice']) for l in own],
                    speakers=sorted({l['speaker'] for l in own if l['speaker']}), sung_seconds=round(sung, 2),
                    cut_reason=reason)


def _guard(spans: list[tuple[float, float, str]], candidates: list[float], spare: int) -> list[tuple[float, float, str]]:
    """10.4: split a part whose render would pass 362 at the candidate nearest its middle; merge a part under 22 frames
    into the previous one (the next one for the first part)."""
    out = []
    todo = list(spans)
    while todo:
        start, end, reason = todo.pop(0)
        if snap_render(frames(start, end)[1], spare) > MAX_RENDER:
            middle = (start + end) / 2
            inner = [c for c in candidates if frames(start, c)[1] >= MIN_KEEP and frames(c, end)[1] >= MIN_KEEP]
            cut = min(inner, key=lambda c: abs(c - middle)) if inner else round(middle, 3)
            todo[:0] = [(start, cut, reason), (cut, end, 'candidate')]
            continue
        out.append((start, end, reason))
    merged: list[tuple[float, float, str]] = []
    for start, end, reason in out:
        if merged and frames(start, end)[1] < MIN_KEEP:
            merged[-1] = (merged[-1][0], end, merged[-1][2])
        elif merged and frames(*merged[-1][:2])[1] < MIN_KEEP:
            merged[-1] = (merged[-1][0], end, merged[-1][2])
        else:
            merged.append((start, end, reason))
    return merged


def line_starts(words: list[Word], gap: float) -> list[float]:
    starts, previous = [], None
    for word in words:
        if word.type != 'word':
            continue
        if previous is None or word.start >= previous.end + gap:
            starts.append(word.start)
        previous = word
    return starts


def music_grid(words: Words, beats: Beats, sections: list[Section], cfg: dict, lines: list[dict] | None = None,
               duration: float | None = None) -> list[GridPart]:
    """10.2: cuts on the beat at or before each line start, section starts forced, a minimum part length, long parts
    split into 3 or 2 bars."""
    beat = 60 / beats.bpm
    bar = 4 * beat
    phase = beats.phase
    song = round(duration if duration is not None else words.duration, 3)
    min_part = cfg['min_part']

    def on_beat(t: float, tolerance: float) -> float:
        return round(phase + math.floor((t - phase + tolerance) / beat) * beat, 3)

    line_cuts = []
    for t in line_starts(words.words, cfg['line_gap']):
        cut = on_beat(t, cfg['snap_tolerance'])
        if t > 1.0 and cut not in line_cuts:
            line_cuts.append(cut)
    forced: list[float] = []
    for s in sorted(sections, key=lambda s: s.start):
        snapped = on_beat(s.start, 0.0)
        t = snapped if 0 <= s.start - snapped <= 0.6 else round(s.start, 3)
        if t < min_part or song - t < min_part:
            continue
        if forced and t - forced[-1] < min_part:
            forced.pop()                     # the later of two close section starts wins
        forced.append(t)
    kept, reasons = [0.0], ['start']
    for cut in sorted(set(line_cuts) | set(forced)):
        if cut <= 0 or cut >= song:
            continue
        if cut in forced:
            kept.append(cut)
            reasons.append('section')
            continue
        following = [f for f in forced if f > cut]
        if cut - kept[-1] >= min_part and (not following or following[0] - cut >= min_part):
            kept.append(cut)
            reasons.append('line')
    if len(kept) > 1 and song - kept[-1] < min_part and reasons[-1] != 'section':
        kept.pop()
        reasons.pop()
    spans = []
    for (a, reason), b in zip(zip(kept, reasons), kept[1:] + [song]):
        start = a
        while b - start > cfg['split_over']:
            rest = b - start
            long, short = (n * bar for n in cfg.get('split_bars', [3, 2]))
            step = long if rest - long >= short or rest - long < 0 else short
            if rest - step < min_part:
                step = rest / 2
            spans.append((round(start, 3), round(start + step, 3), reason))
            start += step
            reason = 'bar'
        spans.append((round(start, 3), round(b, 3), reason))
    bars = [round(phase + k * beat, 3) for k in range(int((song - phase) / beat) + 1)]
    spans = _guard(spans, bars, cfg.get('spare_frames', 4))
    return [_part(i, a, b, r, words.words, lines or [], sections, cfg) for i, (a, b, r) in enumerate(spans)]


# ---- speech grid (10.3) ------------------------------------------------------------------------------------------

def speech_candidates(speakers: Speakers, lines: list[dict]) -> list[float]:
    return sorted({round(c.t, 3) for c in speakers.cut_candidates} | {round(l['start'], 3) for l in lines})


def _pick_setup(avoid: set[str], speaker: str | None, setups: dict[str, list[str]]) -> str:
    """Another setup than its neighbors: a single of the speaker first, then the master, a two-shot, a reaction, any."""
    order = [code for code, visible in setups.items() if speaker and visible == [speaker]]
    order += [c for c in ('A', 'E', 'R', 'N') if c in setups] + list(setups)
    for code in order:
        if code not in avoid:
            return code
    return next(iter(setups))


def normalize_shots(shots: list[dict], setups: dict[str, list[str]], lines: list[dict], candidates: list[float],
                    forced: list[float], duration: float, cfg: dict) -> list[dict]:
    """Snap every start to a candidate (else drop the shot), force the section starts, keep shots between min_shot and
    max_shot, never the same setup twice in a row. Each shot: {setup, start, end}."""
    window, low, high = cfg['snap_window'], cfg['min_shot'], cfg['max_shot']

    def snap(t: float) -> float | None:
        near = [c for c in candidates if abs(c - t) <= window]
        return min(near, key=lambda c: abs(c - t)) if near else None

    forced = sorted({(snap(t) if snap(t) is not None else round(t, 3)) for t in forced if 0 < t < duration})
    planned = []
    for shot in sorted(shots, key=lambda s: s['start']):
        start = 0.0 if not planned and shot['start'] <= window else snap(shot['start'])
        if start is None or shot['setup'] not in setups or (planned and start <= planned[-1]['start']):
            continue
        planned.append({'setup': shot['setup'], 'start': start})
    if not planned or planned[0]['start'] > 0:
        planned.insert(0, {'setup': planned[0]['setup'] if planned else next(iter(setups)), 'start': 0.0})
    for t in forced:
        if all(abs(s['start'] - t) > 1e-6 for s in planned):
            before = [s for s in planned if s['start'] < t][-1]
            planned.append({'setup': before['setup'], 'start': t})
    planned.sort(key=lambda s: s['start'])
    is_forced = lambda t: any(abs(t - f) < 1e-6 for f in forced)

    def speaker_at(a: float, b: float) -> str | None:
        inside = [l for l in lines if a <= (l['start'] + l['end']) / 2 < b]
        return inside[0]['speaker'] if inside else None

    # every round merges one short shot or splits one long one; both end, so the bound only guards a bug
    for _ in range(len(candidates) + 2 * int(duration / max(low, 0.1)) + 10):
        ends = [s['start'] for s in planned[1:]] + [duration]
        for shot, end in zip(planned, ends):
            shot['end'] = end
        # merge short shots into a neighbor (never across a forced start)
        changed = False
        for n, shot in enumerate(planned):
            if shot['end'] - shot['start'] >= low or len(planned) == 1:
                continue
            if n > 0 and not is_forced(shot['start']):
                planned[n - 1]['end'] = shot['end']
                del planned[n]
            elif n + 1 < len(planned) and not is_forced(planned[n + 1]['start']):
                shot['end'] = planned[n + 1]['end']
                del planned[n + 1]
            else:
                continue
            changed = True
            break
        if changed:
            planned = [{'setup': s['setup'], 'start': s['start']} for s in planned]
            continue
        # split long shots at the candidate nearest the middle
        for n, shot in enumerate(planned):
            if shot['end'] - shot['start'] <= high:
                continue
            middle = (shot['start'] + shot['end']) / 2
            inner = [c for c in candidates if shot['start'] + low <= c <= shot['end'] - low]
            cut = min(inner, key=lambda c: abs(c - middle)) if inner else round(middle, 3)
            avoid = {shot['setup']} | ({planned[n + 1]['setup']} if n + 1 < len(planned) else set())
            planned.insert(n + 1, {'setup': _pick_setup(avoid, speaker_at(cut, shot['end']), setups), 'start': cut})
            changed = True
            break
        planned = [{'setup': s['setup'], 'start': s['start']} for s in planned]
        if not changed:
            break
    # no jump cut: merge the second shot into the first when that stays short enough, else swap its setup
    out: list[dict] = []
    ends = [s['start'] for s in planned[1:]] + [duration]
    for shot, end in zip(planned, ends):
        shot = {**shot, 'end': end}
        if out and out[-1]['setup'] == shot['setup']:
            if end - out[-1]['start'] <= high and not is_forced(shot['start']):
                out[-1]['end'] = end
                continue
            following = ends.index(end) + 1
            avoid = {out[-1]['setup']} | ({planned[following]['setup']} if following < len(planned) else set())
            shot['setup'] = _pick_setup(avoid, speaker_at(shot['start'], end), setups)
        out.append(shot)
    return out


def fallback_shots(lines: list[dict], setups: dict[str, list[str]], speaker_chars: dict[str, str],
                   duration: float, cfg: dict) -> list[dict]:
    """The deterministic plan (moise): the master, then a single of each speaker per turn, back to the master every 4th
    shot, a reaction cutaway about every 15 s."""
    shots, last_cutaway = [], 0.0
    for line in lines:
        if shots and line['start'] - shots[-1]['start'] < cfg['min_shot']:
            continue
        n = len(shots)
        char = speaker_chars.get(line['speaker'] or '')
        single = next((code for code, visible in setups.items() if visible == [char] and code[0] in 'CD'), None)
        if n == 0 or n % 4 == 0 or not single:
            setup = 'A' if 'A' in setups else next(iter(setups))
        elif line['start'] - last_cutaway >= 15 and 'R' in setups:
            setup, last_cutaway = 'R', line['start']
        else:
            setup = single
        shots.append({'setup': setup, 'start': 0.0 if n == 0 else line['start']})
    return shots or [{'setup': 'A' if 'A' in setups else next(iter(setups)), 'start': 0.0}]


def speech_grid(shots: list[dict], setups: dict[str, list[str]], lines: list[dict], words: list[Word],
                speaker_chars: dict[str, str], sections: list[Section], cfg: dict,
                duration: float) -> tuple[list[GridPart], list[dict]]:
    """Normalized shots -> parts. One shot = one part, except runs of silent or voice-over shots, which are merged into
    one multi-cut part while it stays within merge_silent_max seconds. Returns the parts and per part
    {index, setup, speaker_visible, shots:[{setup, start}], voice_over}."""
    def info(shot):
        own = [l for l in lines if shot['start'] <= (l['start'] + l['end']) / 2 < shot['end']]
        visible = setups[shot['setup']]
        seen = [l for l in own if speaker_chars.get(l['speaker'] or '') in visible]
        return {'own': own, 'speaking': bool(seen),
                'speaker_visible': speaker_chars.get(seen[0]['speaker']) if seen else None}

    forced = [s.start for s in sections]
    groups: list[list[dict]] = []
    for shot in shots:
        shot = {**shot, **info(shot)}
        last = groups[-1] if groups else None
        if (last and not shot['speaking'] and not any(s['speaking'] for s in last)
                and shot['end'] - last[0]['start'] <= cfg['merge_silent_max']
                and not any(abs(shot['start'] - f) < 1e-6 for f in forced)):
            last.append(shot)
        else:
            groups.append([shot])
    parts, coverage = [], []
    for index, group in enumerate(groups):
        start, end = group[0]['start'], group[-1]['end']
        speaking = any(s['speaking'] for s in group)
        part = _part(index, start, end, 'start' if index == 0 else (
            'section' if any(abs(start - f) < 1e-6 for f in forced) else 'candidate'),
            words, lines, sections, cfg, kind='speech' if speaking else 'silent')
        parts.append(part)
        coverage.append({'index': index, 'setup': group[0]['setup'],
                         'speaker_visible': next((s['speaker_visible'] for s in group if s['speaker_visible']), None),
                         'shots': [{'setup': s['setup'], 'start': round(s['start'], 3)} for s in group],
                         'voice_over': bool(any(s['own'] for s in group)) and not speaking})
    return parts, coverage


# ---- moving a part border (10.8) ---------------------------------------------------------------------------------

def border_candidates(music: bool, lines: list[dict], beats: Beats | None = None, cut_candidates=(),
                      duration: float = 0.0, cfg: dict | None = None) -> list[float]:
    """Music: beat-snapped line starts, beats and bar starts. Speech: cut candidates and line starts."""
    if music and beats:
        beat = 60 / beats.bpm
        snapped = [round(beats.phase + math.floor((l['start'] - beats.phase + (cfg or {}).get('snap_tolerance', 0.06))
                                                  / beat) * beat, 3) for l in lines]
        grid = [round(beats.phase + k * beat, 3) for k in range(int((duration - beats.phase) / beat) + 1)]
        return sorted(set(snapped) | set(grid))
    return sorted({round(t, 3) for t in cut_candidates} | {round(l['start'], 3) for l in lines})


NO_PLACE = 'Choose a place nearer a pause or a beat.'   # the 400 text of design 6


def move_border(grid, after: int, t: float, candidates: list[float], words: list[Word] | None = None,
                cfg: dict | None = None):
    """The border between part `after` and `after + 1` moves to the candidate nearest t (within 1 s). Both parts get
    new frames; each must keep at least 22 frames and render at most 362. A section start never moves.
    Raises ValueError with the message for the 400 answer."""
    parts = grid.parts
    if not 0 <= after < len(parts) - 1:
        raise ValueError('There is no border after this part.')
    left, right = parts[after], parts[after + 1]
    if right.cut_reason == 'section':
        raise ValueError('This border is the start of a section. Change the section instead.')
    near = [c for c in candidates if abs(c - t) <= BORDER_SNAP and left.start < c < right.end]
    if not near:
        raise ValueError(NO_PLACE)
    border = min(near, key=lambda c: abs(c - t))
    spare = (cfg or {}).get('spare_frames', grid.spare_min)
    lines = [{'start': p.start + l.at, 'end': p.start + l.at + l.dur, 'speaker': l.speaker, 'voice': l.voice}
             for p in (left, right) for l in p.lines]
    new = []
    for part, start, end, reason in ((left, left.start, border, left.cut_reason), (right, border, right.end, 'border')):
        first, keep = frames(start, end)
        render = snap_render(keep, spare)
        if keep < MIN_KEEP or render > MAX_RENDER:
            raise ValueError(NO_PLACE)
        own = part_lines(start, end, lines)
        spoken = [w for w in (words or []) if w.type == 'word']
        update = {'start': round(start, 3), 'end': round(end, 3), 'first_frame': first, 'keep': keep,
                  'render': render, 'cut_reason': reason,
                  'lines': [GridLine(at=round(l['start'] - start, 2), dur=round(l['end'] - l['start'], 2),
                                     speaker=l['speaker'], voice=l['voice']) for l in own],
                  'speakers': sorted({l['speaker'] for l in own if l['speaker']})}
        if words is not None:
            update['words'] = ' '.join(w.text for w in spoken if start <= (w.start + w.end) / 2 < end)
            update['sung_seconds'] = round(sum(max(0.0, min(w.end, end) - max(w.start, start)) for w in spoken), 2)
        if words is not None and part.kind in ('sung', 'instrumental'):
            singing = (cfg or {}).get('singing_seconds', 0.6)
            update['kind'] = 'sung' if update['sung_seconds'] > singing else 'instrumental'
        new.append(part.model_copy(update=update))
    return grid.model_copy(update={'parts': parts[:after] + new + parts[after + 2:]})
