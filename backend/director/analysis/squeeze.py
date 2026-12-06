"""A long transcript can come back with its last minutes squeezed into a second (clip3 note). Detect it and plan the
repair: overlapping 150 s chunks, each transcribed alone, merged at a word boundary (design 8.3)."""
from __future__ import annotations
import statistics

CHUNK = 150.0
OVERLAP = 10.0


def _spoken(words: list[dict]) -> list[dict]:
    return [w for w in words if w.get('type', 'word') == 'word']


def looks_squeezed(words: list[dict], duration: float, tail_loud: bool = False) -> bool:
    """True when the last 15% of the file holds words with a median length under 0.03 s, when more than 8 words start
    inside any 1 s window, or when the words end more than 20 s before the end of a file that is still loud there
    (`tail_loud`: RMS above -35 dBFS after the last word)."""
    spoken = _spoken(words)
    if not spoken:
        return False
    tail = [w['end'] - w['start'] for w in spoken if w['start'] >= 0.85 * duration]
    if len(tail) >= 3 and statistics.median(tail) < 0.03:
        return True
    starts = sorted(w['start'] for w in spoken)
    left = 0
    for right, start in enumerate(starts):
        while start - starts[left] >= 1.0:
            left += 1
        if right - left + 1 > 8:
            return True
    return tail_loud and duration - max(w['end'] for w in spoken) > 20.0


def chunk_plan(duration: float, size: float = CHUNK, overlap: float = OVERLAP) -> list[tuple[float, float]]:
    if duration <= size:
        return [(0.0, duration)]
    plan, start = [], 0.0
    while True:
        end = min(duration, start + size)
        plan.append((start, end))
        if end >= duration:
            return plan
        start = end - overlap


def merge_chunks(results: list[list[dict]], plan: list[tuple[float, float]]) -> list[dict]:
    """results[i]: the words of chunk i with times from the chunk start. Each overlap is cut at the end of the word of
    the earlier chunk that is closest to the middle of the overlap; the earlier chunk keeps the words before it, the
    later chunk the words after it. Words are numbered again."""
    shifted = [[{**w, 'start': round(w['start'] + start, 3), 'end': round(w['end'] + start, 3)} for w in words]
               for words, (start, _) in zip(results, plan)]
    merged: list[dict] = []
    floor = float('-inf')
    for n, words in enumerate(shifted):
        cut = float('inf')
        if n + 1 < len(shifted):
            middle = (plan[n + 1][0] + plan[n][1]) / 2
            ends = [w['end'] for w in words if plan[n + 1][0] <= w['end'] <= plan[n][1]]
            cut = min(ends, key=lambda e: abs(e - middle)) if ends else middle
        merged += [w for w in words if w['start'] >= floor and w['end'] <= cut]
        floor = cut
    return [{**w, 'i': i} for i, w in enumerate(merged)]
