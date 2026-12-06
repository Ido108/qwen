"""Tempo, beat grid and downbeat of a song (design 8.6), a port of .engine-tests/clip/beats.py that searches 70 to
180 bpm and resolves octave errors, on the full mix (no_stems.md). Runs in the app venv (PyAV, numpy, scipy)."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft
from ..schemas import BeatCandidate, Beats
from .audio_io import decode

RATE = 22050
HOP = 256
FPS = RATE / HOP
PREFERRED = (85.0, 160.0)
EMPTY_OFFBEAT = 0.2      # an offbeat comb under 20% of the beat comb counts as empty
PERCUSSIVE_KERNEL = 17   # median filter length in bins (percussive) and frames (harmonic)


def onset_flux(samples: np.ndarray, percussive: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(flux, low-band flux, frame times): positive spectral flux minus its 87-frame moving mean, clipped at 0 and capped
    at the 98th percentile. Frame k of the flux is the change into STFT frame k + 1. `percussive`: the flux of the
    percussive part of the mix only (a soft median-filter mask: wide across frequency, short in time), which keeps drum
    hits and drops held sung notes, so a loud voice over the drums does not pull the grid to its syllables."""
    _, _, spec = stft(samples, RATE, nperseg=1024, noverlap=1024 - HOP)
    power = np.abs(spec)
    mask = 1.0
    if percussive:
        across = median_filter(power, size=(PERCUSSIVE_KERNEL, 1), mode='nearest')
        along = median_filter(power, size=(1, PERCUSSIVE_KERNEL), mode='nearest')
        mask = across ** 2 / (across ** 2 + along ** 2 + 1e-12)
    mag = np.log1p(40 * power * mask)
    flux = np.maximum(mag[:, 1:] - mag[:, :-1], 0).sum(0)
    flux = np.maximum(flux - np.convolve(flux, np.ones(87) / 87, 'same'), 0)
    if flux.size and flux.max() > 0:
        flux = np.minimum(flux, np.percentile(flux, 98))
    low = np.log1p(40 * power[:8])
    low_flux = np.maximum(low[:, 1:] - low[:, :-1], 0).sum(0)
    times = (np.arange(len(flux)) + 1) / FPS
    return flux, low_flux, times


class _Comb:
    def __init__(self, flux: np.ndarray, times: np.ndarray, seconds: float):
        self.flux, self.times, self.seconds = flux, times, seconds

    def scores(self, bpm: float, phases: np.ndarray) -> np.ndarray:
        """Mean flux at phase + k * 60 / bpm for every phase (vectorized)."""
        beat = 60.0 / bpm
        k = np.arange(int(self.seconds / beat) + 1)
        at = phases[:, None] + k[None, :] * beat
        values = np.interp(at.ravel(), self.times, self.flux).reshape(at.shape)
        inside = (at >= 0) & (at < self.seconds)
        return (values * inside).sum(1) / np.maximum(inside.sum(1), 1)

    def one(self, bpm: float, phase: float) -> float:
        return float(self.scores(bpm, np.array([phase]))[0])

    def best_phase(self, bpm: float) -> tuple[float, float]:
        beat = 60.0 / bpm
        phases = np.arange(0, beat, 0.01 * beat)
        scores = self.scores(bpm, phases)
        phase = float(phases[int(scores.argmax())])
        fine = np.arange(phase - 0.02, phase + 0.02 + 1e-9, 0.002)
        scores = self.scores(bpm, fine)
        return float(fine[int(scores.argmax())]), float(scores.max())

    def refine(self, bpm: float, phase: float) -> tuple[float, float, float]:
        best = (self.one(bpm, phase), bpm, phase)
        phases = np.arange(phase - 0.02, phase + 0.02 + 1e-9, 0.002)
        for b in np.arange(bpm - 0.06, bpm + 0.06 + 1e-9, 0.005):
            scores = self.scores(float(b), phases)
            i = int(scores.argmax())
            if scores[i] > best[0]:
                best = (float(scores[i]), float(b), float(phases[i]))
        return best


def detect_samples(samples: np.ndarray, lo: float = 70, hi: float = 180, percussive: bool = True) -> Beats:
    seconds = len(samples) / RATE
    flux, low_flux, times = onset_flux(samples, percussive)
    comb = _Comb(flux, times, seconds)
    # Coarse search: best phase per bpm, keep the 8 strongest local maxima over bpm, then refine each.
    bpms = np.round(np.arange(lo, hi + 1e-9, 0.1), 3)
    coarse = []
    for bpm in bpms:
        beat = 60.0 / bpm
        phases = np.arange(0, beat, 0.01 * beat)
        scores = comb.scores(float(bpm), phases)
        i = int(scores.argmax())
        coarse.append((float(scores[i]), float(phases[i])))
    values = np.array([c[0] for c in coarse])
    peaks = [i for i in range(len(values)) if (i == 0 or values[i] >= values[i - 1]) and
             (i == len(values) - 1 or values[i] >= values[i + 1])]
    peaks = sorted(peaks, key=lambda i: values[i], reverse=True)[:8]
    refined = [comb.refine(float(bpms[i]), coarse[i][1]) for i in peaks]
    _, best_bpm, _ = max(refined)
    # Octave resolution: the best bpm and its relatives inside the range, each with its own best phase.
    candidates = []
    for factor in (1.0, 0.5, 2.0, 2 / 3, 1.5):
        bpm = best_bpm * factor
        if not lo <= bpm <= hi:
            continue
        phase, _ = comb.best_phase(bpm)
        score, bpm, phase = comb.refine(bpm, phase)
        off = comb.one(bpm, phase + 30.0 / bpm)
        candidates.append({'bpm': bpm, 'phase': phase, 'score': score, 'off': off,
                           'onbeat_ratio': score / off if off > 1e-9 else 99.0})
    # comb * onbeat_ratio, as designed, except that a grid whose half-beats are empty gets no ratio bonus: there the
    # ratio runs towards infinity and would always pick the double tempo or a 2/3 grid that alternates beat and offbeat.
    for c in candidates:
        c['rank'] = c['score'] * (c['onbeat_ratio'] if c['off'] >= EMPTY_OFFBEAT * c['score'] else 1.0)
    candidates.sort(key=lambda c: c['rank'], reverse=True)
    chosen = candidates[0]
    for other in candidates[1:]:
        inside = PREFERRED[0] <= other['bpm'] <= PREFERRED[1]
        if inside and not PREFERRED[0] <= chosen['bpm'] <= PREFERRED[1] and other['rank'] >= 0.92 * chosen['rank']:
            chosen = other
            break
    bpm, beat = chosen['bpm'], 60.0 / chosen['bpm']
    phase = chosen['phase'] % beat
    beat_times = np.arange(phase, seconds, beat)
    strength = np.interp(beat_times, times, low_flux) if len(beat_times) else np.zeros(0)
    downbeat = int(np.argmax([strength[k::4].mean() if strength[k::4].size else 0 for k in range(4)]))
    return Beats(bpm=round(bpm, 3), phase=round(phase, 3), seconds=round(seconds, 3), beat=round(beat, 5),
                 bar=round(4 * beat, 4), downbeat_index=downbeat, score=round(chosen['score'], 3),
                 flux_mean=round(float(flux.mean()) if flux.size else 0.0, 3),
                 onbeat_ratio=round(min(chosen['onbeat_ratio'], 99.0), 3),
                 candidates=[BeatCandidate(bpm=round(c['bpm'], 3), score=round(c['score'], 3),
                                           onbeat_ratio=round(min(c['onbeat_ratio'], 99.0), 3)) for c in candidates])


def detect(path: Path, lo: float = 70, hi: float = 180, percussive: bool = True) -> Beats:
    return detect_samples(decode(path, RATE, mono=True), lo, hi, percussive)


def song_guess(mix: Path) -> bool:
    """A song when the mix has a steady beat: the beat comb of the whole spectrum well above the mean flux and above
    the offbeats."""
    stat = mix.stat()
    return _song_guess(str(mix), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _song_guess(path: str, size: int, modified: int) -> bool:
    found = detect(Path(path), percussive=False)
    return found.score >= 2.5 * max(found.flux_mean, 1e-6) and found.onbeat_ratio >= 1.2
