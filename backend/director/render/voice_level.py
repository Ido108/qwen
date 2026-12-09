"""Where the voice is really heard, from the level of the vocals file. The word aligner ends a sung word when its
consonants end, so a held note looks like silence and a breath looks like singing; the level does not."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from . import ffmpeg as ff

RATE, HOP = 16000, 800       # 50 ms steps
BELOW_LOUD = 20.0            # heard: within this many dB of the loud singing (its 95th percentile)
HOLE, BLIP = 0.2, 0.15       # a shorter hole is a consonant inside the singing; a shorter sound is a click
_spans: dict[tuple, list[tuple[float, float]]] = {}


def voiced(file: Path, ffmpeg: str | None = None) -> list[tuple[float, float]]:
    """The stretches of the file (seconds) where the voice is heard."""
    stat = file.stat()
    key = (str(file), stat.st_size, stat.st_mtime_ns)
    if key not in _spans:
        raw = ff.run(['-i', file, '-ac', '1', '-ar', str(RATE), '-f', 's16le', '-'], ffmpeg).stdout
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        x = x[:len(x) // HOP * HOP].reshape(-1, HOP)
        db = 20 * np.log10(np.sqrt((x * x).mean(axis=1)) + 1e-9)
        _spans[key] = spans(db > np.percentile(db, 95) - BELOW_LOUD, HOP / RATE) if len(db) else []
    return _spans[key]


def spans(on, step: float) -> list[tuple[float, float]]:
    runs, start = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if runs and start * step - runs[-1][1] < HOLE:
                runs[-1][1] = i * step
            else:
                runs.append([start * step, i * step])
            start = None
    return [(round(a, 3), round(b, 3)) for a, b in runs if b - a >= BLIP]
