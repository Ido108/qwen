"""Synthetic audio with known answers for the Director tests (no real recordings): click tracks at known bpm with
offbeat noise, speech-like tone bursts with gaps, and a drum track with loud sung syllables at given word times.

    python tests/fixtures/director/synth_audio.py <out dir>     writes the WAVs and truth.json
"""
from __future__ import annotations
import json
import sys
import wave
from pathlib import Path
import numpy as np

BPMS = (72, 96, 125.145, 140, 174)


def click_track(bpm: float, seconds: float, phase: float = 0.0, sr: int = 22050, seed: int = 0) -> np.ndarray:
    """Mono float32: a 1 kHz click on every beat (louder on the first beat of each bar) and a soft noise burst halfway
    between beats, so a beat tracker has to prefer the beat over the offbeat."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(round(seconds * sr)), np.float32)
    beat = 60.0 / bpm
    tick = np.arange(int(0.02 * sr)) / sr
    click = (np.sin(2 * np.pi * 1000 * tick) * np.exp(-tick * 250)).astype(np.float32)
    hiss = (rng.standard_normal(len(tick)) * np.exp(-tick * 400) * 0.15).astype(np.float32)
    k = 0
    while phase + k * beat < seconds:
        for at, sound, gain in ((phase + k * beat, click, 0.9 if k % 4 == 0 else 0.6), (phase + (k + 0.5) * beat, hiss, 1.0)):
            start = int(round(at * sr))
            piece = sound[:max(0, len(out) - start)]
            out[start:start + len(piece)] += gain * piece
        k += 1
    return out


def _voice(seconds: float, sr: int, f0: float, rng) -> np.ndarray:
    t = np.arange(int(round(seconds * sr))) / sr
    tone = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in (1, 2, 3, 4))
    syllables = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(3.5, 5.0) * t) ** 2
    edge = np.minimum(1, np.minimum(t, t[-1] - t) / 0.02) if len(t) > 1 else np.ones_like(t)
    return (0.3 * tone * syllables * edge).astype(np.float32)


def speech_bursts(spans: list[tuple[float, float, float]], seconds: float, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Mono float32: a speech-like harmonic tone with syllable rhythm inside each (start, end, f0) span, silence in the
    gaps. Two f0 values (for example 120 and 210 Hz) stand for two speakers."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(round(seconds * sr)), np.float32)
    for start, end, f0 in spans:
        piece = _voice(end - start, sr, f0, rng)
        a = int(round(start * sr))
        out[a:a + len(piece)] += piece[:max(0, len(out) - a)]
    return out


def drum_track(bpm: float, seconds: float, phase: float = 0.0, sr: int = 22050, seed: int = 1) -> np.ndarray:
    """Mono float32: a pitched-down kick on even beats and a noise snare on odd beats, nothing between the beats."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(round(seconds * sr)), np.float32)
    t = np.arange(int(0.12 * sr)) / sr
    kick = (np.sin(2 * np.pi * (55 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 25)).astype(np.float32)
    snare = (rng.standard_normal(len(t)) * np.exp(-t * 35) * 0.5).astype(np.float32)
    beat, k = 60.0 / bpm, 0
    while phase + k * beat < seconds:
        start = int(round((phase + k * beat) * sr))
        piece = (kick if k % 2 == 0 else snare)[:max(0, len(out) - start)]
        out[start:start + len(piece)] += piece
        k += 1
    return out


def sung_words(spans: list[tuple[float, float]], seconds: float, sr: int = 22050, seed: int = 2) -> np.ndarray:
    """Mono float32: one sung syllable per (start, end) span, a harmonic tone with vibrato at a new pitch each time and
    a 5 ms attack, so every word has its own sharp onset wherever it falls against the beat."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(round(seconds * sr)), np.float32)
    for start, end in spans:
        n = int(round((min(end, seconds) - start) * sr))
        if start >= seconds or n < 2:
            continue
        t = np.arange(n) / sr
        f0 = rng.uniform(180, 420)
        tone = sum(np.sin(2 * np.pi * f0 * h * t * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))) / h for h in range(1, 7))
        envelope = np.minimum(1, t / 0.005) * np.minimum(1, (t[-1] - t) / 0.02)
        a = int(round(start * sr))
        out[a:a + n] += (tone * envelope)[:len(out) - a].astype(np.float32)
    return out


def write_wav(path: Path, samples: np.ndarray, sr: int) -> Path:
    data = np.clip(samples, -1, 1)
    channels = 1 if data.ndim == 1 else data.shape[1]
    with wave.open(str(path), 'wb') as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(sr)
        file.writeframes((data * 32767).astype('<i2').tobytes())
    return path


SPEECH = [(0.5, 3.2, 120), (3.6, 6.0, 210), (6.3, 9.8, 120), (10.4, 12.0, 210), (12.15, 14.5, 120)]
LEAD = [(1.0, 3.0), (5.0, 7.5)]
CHOIR = [(3.4, 4.6), (8.0, 9.5)]


def main(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    truth = {'clicks': {}, 'speech': {'file': 'speech.wav', 'seconds': 15.0, 'spans': SPEECH}}
    for bpm in BPMS:
        name = f'click_{bpm}.wav'
        write_wav(out_dir / name, click_track(bpm, 30.0, phase=0.25), 22050)
        truth['clicks'][name] = {'bpm': bpm, 'phase': 0.25, 'seconds': 30.0}
    write_wav(out_dir / 'speech.wav', speech_bursts(SPEECH, 15.0), 16000)
    (out_dir / 'truth.json').write_text(json.dumps(truth, indent=1), encoding='utf-8')
    return truth


if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv) > 1 else '.'))
