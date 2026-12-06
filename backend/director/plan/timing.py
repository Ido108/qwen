"""The per-shot frame table of a part (design 10.7). The model spreads the cuts about evenly over the whole render, so
shot k of n spans frames [round(k*R/n), round((k+1)*R/n)). The visible part of the last shot must be at least 12 frames
(the joins MIN); otherwise the part gets one shot less."""
from __future__ import annotations
import math
from ..schemas import GridLine, GridPart, PartTiming, ShotSpan

FPS = 24
MIN_LAST = 12


def _bounds(render: int, shots: int) -> list[int]:
    return [round(k * render / shots) for k in range(shots + 1)]


def shot_of(seconds: float, render: int, shots: int) -> int:
    """1-based shot that holds a moment `seconds` after the part start."""
    return min(shots - 1, max(0, math.floor(seconds * FPS * shots / render))) + 1


def shot_table(part: GridPart, shots: int, line_ids: list[str] | None = None) -> PartTiming:
    """The table for `shots` requested shots (fewer when the last shot would show under 12 frames). `line_ids` are the
    timeline ids of part.lines, in the same order."""
    render, keep, requested = part.render, part.keep, max(1, shots)
    n = requested
    while n > 1 and keep - _bounds(render, n)[n - 1] < MIN_LAST:
        n -= 1
    edges = _bounds(render, n)
    table = []
    for k in range(n):
        start, end = edges[k], edges[k + 1]
        visible = keep if start < keep < end else None
        held = [(line_ids[i] if line_ids else f'{part.index}.{i}', line) for i, line in enumerate(part.lines)
                if shot_of(line.at + line.dur / 2, render, n) == k + 1]
        voices = []
        for _, line in held:
            if line.voice and line.voice not in voices:
                voices.append(line.voice)
        table.append(ShotSpan(shot=k + 1, from_frame=start, to_frame=end, visible_to_frame=visible,
                              from_=round(start / FPS, 3), to=round(end / FPS, 3),
                              visible_to=round(visible / FPS, 3) if visible is not None else None,
                              lines=[i for i, _ in held], voices=voices))
    return PartTiming(index=part.index, render=render, keep=keep, shots=n, shots_requested=requested, table=table)


def lipsync_shot(timing: PartTiming, line: GridLine) -> int:
    """The shot that holds the lip-sync character's line (its middle)."""
    return shot_of(line.at + line.dur / 2, timing.render, timing.shots)
