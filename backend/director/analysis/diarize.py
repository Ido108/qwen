"""Who speaks or sings when (design 8.4): turns, cut candidates, speakers, merge suggestions, song lines and the
mid/side lead vs choir labels of the vocal stem."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from .audio_io import decode, rms_db

TURN_GAP = 0.6
CUT_GAP = 0.12
LINE_GAP = 0.35
SHORT_SECONDS = 2.0
SIDE_THRESHOLD = 0.33
USABLE_RATIO = 0.12
STEREO_RATE = 22050
LINE_END = re.compile(r'[.!?,]["\')\]]*$')


def spoken(words: list[dict]) -> list[dict]:
    return [w for w in words if w.get('type', 'word') == 'word']


def speaker_ids(words: list[dict]) -> dict:
    """Scribe labels (speaker_0, ...) to S1, S2, ... in order of first appearance. Without any label (songs, no
    diarization) every word belongs to S1."""
    ids: dict = {}
    for w in spoken(words):
        label = w.get('speaker')
        if label is not None and label not in ids:
            ids[label] = f'S{len(ids) + 1}'
    if not ids:
        ids[None] = 'S1'
    elif any(w.get('speaker') is None for w in spoken(words)):
        ids.setdefault(None, f'S{len(ids) + 1}')
    return ids


def turns(words: list[dict], ids: dict | None = None) -> list[dict]:
    """Same speaker and a gap under 0.6 s: one turn. `words` [first, last] are word indexes (the `i` field)."""
    ids = ids or speaker_ids(words)
    out: list[dict] = []
    for w in spoken(words):
        speaker = ids[w.get('speaker')]
        last = out[-1] if out else None
        if last and last['speaker'] == speaker and w['start'] - last['end'] < TURN_GAP:
            last.update(end=w['end'], words=(last['words'][0], w['i']), text=f"{last['text']} {w['text']}")
        else:
            out.append({'id': f'T{len(out)}', 'speaker': speaker, 'start': w['start'], 'end': w['end'],
                        'words': (w['i'], w['i']), 'text': w['text']})
    return out


def cut_candidates(words: list[dict]) -> list[dict]:
    """Every gap of 0.12 s or more between words: t is the middle of the gap."""
    items = spoken(words)
    out = []
    for a, b in zip(items, items[1:]):
        gap = b['start'] - a['end']
        if gap >= CUT_GAP:
            out.append({'t': round((a['end'] + b['start']) / 2, 3), 'gap': round(gap, 3),
                        'speaker_change': a.get('speaker') != b.get('speaker')})
    return out


def speakers_summary(turn_list: list[dict], ids: dict) -> list[dict]:
    out = []
    for label, sid in ids.items():
        own = [t for t in turn_list if t['speaker'] == sid]
        if own:
            out.append({'id': sid, 'labels': [label] if label is not None else [],
                        'seconds': round(sum(t['end'] - t['start'] for t in own), 3), 'turns': len(own)})
    return out


def merge_suggestions(speakers: list[dict], turn_list: list[dict]) -> list[dict]:
    """A speaker with under 2 s in total and only 1 or 2 turns may be a piece of another voice (Scribe splits voices):
    suggest merging it into the speaker with the most seconds among the turns right next to its turns. Never applied
    without Ido (design 3.5)."""
    seconds = {s['id']: s['seconds'] for s in speakers}
    out = []
    for s in speakers:
        if s['seconds'] >= SHORT_SECONDS or s['turns'] > 2:
            continue
        neighbours = set()
        for n, t in enumerate(turn_list):
            if t['speaker'] == s['id']:
                neighbours |= {turn_list[k]['speaker'] for k in (n - 1, n + 1) if 0 <= k < len(turn_list)}
        neighbours.discard(s['id'])
        if neighbours:
            into = max(neighbours, key=lambda sid: seconds.get(sid, 0))
            out.append({'from': s['id'], 'into': into, 'confidence': 0.4,
                        'why': f"short voice, {s['seconds']:.1f} s in {s['turns']} turn{'s' if s['turns'] > 1 else ''}"})
    return out


def lines(words: list[dict]) -> list[dict]:
    """Song lines: split at gaps over 0.35 s or after . ! ? , (clip3)."""
    out: list[dict] = []
    current: list[dict] = []
    for w in spoken(words):
        if current and w['start'] - current[-1]['end'] > LINE_GAP:
            out.append(current)
            current = []
        current.append(w)
        if LINE_END.search(w['text']):
            out.append(current)
            current = []
    if current:
        out.append(current)
    return [{'start': ws[0]['start'], 'end': ws[-1]['end'], 'words': [w['i'] for w in ws],
             'text': ' '.join(w['text'] for w in ws)} for ws in out]


def mid_side_labels(stereo: np.ndarray, sr: int, line_list: list[dict]) -> tuple[list[dict], bool]:
    """Per line: 'none' when the mid level is under the song's floor, 'choir' when side/mid rms > 0.33, else 'lead'.
    floor = 10th percentile of the line levels - 6 dB, clamped to [-45, -30]. The method is unusable (every voiced
    line 'lead', the listening pass decides) when the whole-file side/mid ratio is under 0.12 (mono or centered choir)."""
    mid = (stereo[:, 0] + stereo[:, 1]) / 2
    side = (stereo[:, 0] - stereo[:, 1]) / 2
    whole_mid = float(np.sqrt(np.mean(np.square(mid, dtype=np.float64)))) if len(mid) else 0.0
    whole_side = float(np.sqrt(np.mean(np.square(side, dtype=np.float64)))) if len(side) else 0.0
    usable = whole_mid > 1e-6 and whole_side / whole_mid >= USABLE_RATIO
    levels, ratios = [], []
    for line in line_list:
        a, b = int(line['start'] * sr), max(int(line['start'] * sr) + 1, int(line['end'] * sr))
        m, s = mid[a:b], side[a:b]
        levels.append(rms_db(m))
        rm = float(np.sqrt(np.mean(np.square(m, dtype=np.float64)))) if len(m) else 0.0
        rs = float(np.sqrt(np.mean(np.square(s, dtype=np.float64)))) if len(s) else 0.0
        ratios.append(rs / rm if rm > 1e-6 else 0.0)
    floor = min(-30.0, max(-45.0, float(np.percentile(levels, 10)) - 6)) if levels else -38.0
    out = []
    for line, level, ratio in zip(line_list, levels, ratios):
        voice = 'none' if level < floor else 'choir' if usable and ratio > SIDE_THRESHOLD else 'lead'
        out.append({'start': line['start'], 'end': line['end'], 'voice': voice, 'ratio': round(ratio, 3),
                    'n_words': len(line['words']), 'method': 'mid_side', 'singer': None})
    return out, usable


def song_lines(vocals_wav: Path | None, words: list[dict]) -> tuple[list[dict], bool, list[dict]]:
    """(song_lines, mid/side usable, wordless_voice). Without a vocal stem every line is 'lead' and unusable."""
    line_list = lines(words)
    if not vocals_wav:
        return ([{'start': l['start'], 'end': l['end'], 'voice': 'lead', 'ratio': None, 'n_words': len(l['words']),
                  'method': 'mid_side', 'singer': None} for l in line_list], False, [])
    stereo = decode(vocals_wav, STEREO_RATE, mono=False)
    labelled, usable = mid_side_labels(stereo, STEREO_RATE, line_list)
    return labelled, usable, wordless_voice(stereo.mean(axis=1), STEREO_RATE, words, labelled)


def wordless_voice(mono: np.ndarray, sr: int, words: list[dict], labelled: list[dict]) -> list[dict]:
    """0.5 s windows with vocal energy above the song floor and no word in them (noisy; only a hint)."""
    levels = [rms_db(mono[int(l['start'] * sr):int(l['end'] * sr)]) for l in labelled if l['voice'] != 'none']
    if not levels:
        return []
    floor = min(-30.0, max(-45.0, float(np.percentile(levels, 10)) - 6))
    busy = [(w['start'], w['end']) for w in words]
    out: list[dict] = []
    for a in np.arange(0, len(mono) / sr - 0.5 + 1e-9, 0.5):
        b = a + 0.5
        if rms_db(mono[int(a * sr):int(b * sr)]) < floor or any(s < b and e > a for s, e in busy):
            continue
        if out and abs(out[-1]['end'] - a) < 1e-6:
            out[-1]['end'] = round(b, 3)
        else:
            out.append({'start': round(float(a), 3), 'end': round(float(b), 3)})
    return out


def merge_listening(labelled: list[dict], listened: dict | None, usable: bool) -> list[dict]:
    """The listening pass (lines numbered from 1) wins where mid/side is unusable, or where it disagrees with a
    confidence above 0.7. A line mid/side found silent stays 'none' only when the listening pass does not hear it."""
    if not listened:
        return labelled
    by_line = {item['line']: item for item in listened.get('lines', [])}
    out = []
    for n, line in enumerate(labelled, start=1):
        heard = by_line.get(n)
        if heard and (not usable or (heard['voice'] != line['voice'] and heard['confidence'] > 0.7)):
            line = {**line, 'voice': heard['voice'], 'method': 'listen'}
        out.append(line)
    return out
