"""Hard cuts inside a rendered video (clip3 cuts.py port): frame numbers where a new shot starts."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from . import ffmpeg as ff

W, H = 96, 54


def frames(path: Path, ffmpeg: str | None = None) -> np.ndarray:
    """Every frame at 96x54 RGB, float32 (N, 54, 96, 3)."""
    raw = ff.run(['-i', path, '-vf', f'scale={W}:{H},format=rgb24', '-f', 'rawvideo', '-'], ffmpeg).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(np.float32)


def _distances(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """d: L1 distance of neighbouring 16-bin RGB histograms / 2 (0..3); pix: mean abs pixel difference / 255."""
    n = len(f)
    bins = (f // 16).astype(np.int64)
    hist = np.concatenate([np.bincount((bins[..., c].reshape(n, -1) + 16 * np.arange(n)[:, None]).ravel(),
                                       minlength=16 * n).reshape(n, 16) for c in range(3)], axis=1) / (W * H)
    d = np.abs(np.diff(hist, axis=0)).sum(1) / 2
    pix = np.abs(np.diff(f, axis=0)).mean((1, 2, 3)) / 255
    return d, pix


def detect(f: np.ndarray) -> list[int]:
    d, pix = _distances(f)
    out = []
    for i in range(len(d)):
        lo, hi = max(0, i - 4), min(len(d), i + 5)
        around = np.median(np.r_[d[lo:i], d[i + 1:hi]]) if hi - lo > 1 else 0
        if d[i] > 0.40 and pix[i] > 0.08 and d[i] > 2 * around + 0.10:
            out.append(i + 1)
    return out


def detect_tail(f: np.ndarray, span: int = 14) -> list[int]:
    """Looser test in the last frames only: quick flash cuts just before the end."""
    n = len(f)
    if n < 2:
        return []
    d, pix = _distances(f)
    out = []
    for i in range(max(0, n - 1 - span), n - 1):
        neighbours = np.r_[pix[max(0, i - 4):i], pix[i + 1:i + 5]]
        around = np.median(neighbours) if len(neighbours) else 0
        if pix[i] > 0.12 and pix[i] > 2.5 * around and d[i] > 0.25:
            out.append(i + 1)
    return out


def cuts(path: Path, ffmpeg: str | None = None) -> tuple[list[int], int]:
    f = frames(path, ffmpeg)
    return detect(f), len(f)


def tail_cuts(path: Path, span: int = 14, ffmpeg: str | None = None) -> list[int]:
    return detect_tail(frames(path, ffmpeg), span)
