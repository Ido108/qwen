"""Who speaks or sings when (design 8.4, no_stems.md): turns, cut candidates, speakers, merge suggestions and song
lines, all from the transcript word times and speaker labels of the full mix."""
from __future__ import annotations
import re

TURN_GAP = 0.6
CUT_GAP = 0.12
LINE_GAP = 0.35
SHORT_SECONDS = 2.0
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


def song_lines(words: list[dict]) -> list[dict]:
    """Every sung line as `lead` (method `words`) until the listening pass says lead, choir or both."""
    return [{'start': l['start'], 'end': l['end'], 'voice': 'lead', 'n_words': len(l['words']), 'method': 'words',
             'singer': None} for l in lines(words)]


def merge_listening(labelled: list[dict], listened: dict | None) -> list[dict]:
    """The listening pass (lines numbered from 1) gives the voice of every line it heard."""
    by_line = {item['line']: item for item in (listened or {}).get('lines', [])}
    return [{**line, 'voice': by_line[n]['voice'], 'method': 'listen'} if n in by_line else line
            for n, line in enumerate(labelled, start=1)]
