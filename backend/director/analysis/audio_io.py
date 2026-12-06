"""Audio files for the Director: decode, convert, cut, loudness curves and speaker-gated pieces.

ffmpeg runs without a window; every output is written to a temp name and renamed, so a crash never leaves half a file.
"""
from __future__ import annotations
import os
import shutil
import subprocess
import uuid
import wave
from pathlib import Path
import numpy as np

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def ffmpeg_exe(ffmpeg: str | None = None) -> str:
    if ffmpeg and (Path(ffmpeg).is_file() or shutil.which(ffmpeg)):
        return ffmpeg
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args: list[str], dst: Path, ffmpeg: str | None = None, timeout: float = 600) -> Path:
    """Runs ffmpeg with `args` (inputs and filters, without the output) into dst through a temp file."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name(f'.{dst.stem}.{uuid.uuid4().hex}{dst.suffix}')
    try:
        result = subprocess.run([ffmpeg_exe(ffmpeg), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', *args,
                                 str(temporary)], capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
        if result.returncode or not temporary.is_file():
            raise ValueError('ffmpeg failed: ' + result.stderr.decode(errors='replace')[-400:])
        temporary.replace(dst)
    finally:
        temporary.unlink(missing_ok=True)
    return dst


def duration(path: Path) -> float:
    """Seconds of the first audio stream (PyAV); ValueError when the file has no readable audio."""
    import av
    try:
        with av.open(str(path)) as media:
            stream = next(s for s in media.streams if s.type == 'audio')
            if media.duration:
                return media.duration / 1_000_000
            if stream.duration and stream.time_base:
                return float(stream.duration * stream.time_base)
            samples = sum(frame.samples for frame in media.decode(stream))
            return samples / stream.rate
    except (StopIteration, av.FFmpegError, OSError) as exc:
        raise ValueError('This audio file cannot be read. Add it again.') from exc


def decode(path: Path, sr: int, mono: bool = True) -> np.ndarray:
    """float32 samples at sr: shape (n,) when mono, else (n, 2)."""
    import av
    resampler = av.AudioResampler(format='fltp', layout='mono' if mono else 'stereo', rate=sr)
    chunks = []
    with av.open(str(path)) as media:
        for frame in media.decode(media.streams.audio[0]):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())
    channels = 1 if mono else 2
    data = np.concatenate(chunks, axis=1) if chunks else np.zeros((channels, 0), np.float32)
    return data[0].astype(np.float32) if mono else data.T.astype(np.float32)


def to_wav(src: Path, dst: Path, ac: int = 2, ar: int = 44100, ffmpeg: str | None = None) -> Path:
    return run_ffmpeg(['-i', str(src), '-vn', '-ac', str(ac), '-ar', str(ar), '-c:a', 'pcm_s16le'], dst, ffmpeg)


def cut(src: Path, start: float, dur: float | None, dst: Path, ac: int = 2, ar: int = 48000,
        ffmpeg: str | None = None) -> Path:
    """A section of src as PCM WAV (input seek, as POST /api/audio-uploads/{id}/part does). dur None: to the end."""
    args = ['-ss', f'{max(0.0, start):.3f}', '-i', str(src)]
    if dur is not None:
        args += ['-t', f'{dur:.3f}']
    return run_ffmpeg(args + ['-vn', '-ac', str(ac), '-ar', str(ar), '-c:a', 'pcm_s16le'], dst, ffmpeg)


def to_mp3(src: Path, dst: Path, start: float | None = None, dur: float | None = None, ar: int = 16000, ac: int = 1,
           ffmpeg: str | None = None) -> Path:
    """A small MP3 for an LLM attachment (mono 16 kHz keeps a minute near 250 KB)."""
    args = (['-ss', f'{start:.3f}'] if start else []) + ['-i', str(src)] + (['-t', f'{dur:.3f}'] if dur else [])
    return run_ffmpeg(args + ['-vn', '-ac', str(ac), '-ar', str(ar), '-c:a', 'libmp3lame', '-b:a', '32k'], dst, ffmpeg)


def rms_db(samples: np.ndarray) -> float:
    """dBFS of the samples (mono or the mean of the channels), -120 for silence."""
    if samples.size == 0:
        return -120.0
    value = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20 * np.log10(value) if value > 1e-6 else -120.0


def rms_curve(samples: np.ndarray, sr: int, window: float = 1.0) -> np.ndarray:
    """dBFS per window of `window` seconds (the last partial window included)."""
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    size = max(1, int(round(window * sr)))
    return np.array([rms_db(samples[a:a + size]) for a in range(0, len(samples), size)], np.float32)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV as float32 (n, channels) and the sample rate."""
    with wave.open(str(path), 'rb') as file:
        if file.getsampwidth() != 2:
            raise ValueError('Only 16-bit PCM WAV is supported here.')
        sr, channels = file.getframerate(), file.getnchannels()
        data = np.frombuffer(file.readframes(file.getnframes()), '<i2').astype(np.float32) / 32768
    return data.reshape(-1, channels), sr


def write_wav(path: Path, samples: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = samples if samples.ndim == 2 else samples[:, None]
    temporary = path.with_name(f'.{path.stem}.{uuid.uuid4().hex}.wav')
    try:
        with wave.open(str(temporary), 'wb') as file:
            file.setnchannels(data.shape[1])
            file.setsampwidth(2)
            file.setframerate(sr)
            file.writeframes((np.clip(data, -1, 32767 / 32768) * 32768).round().astype('<i2').tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def gate_speakers(piece: Path, spans: list[tuple[float, float]], db: float = -30, fade: float = 0.03,
                  dst: Path | None = None) -> Path:
    """The piece with every span (seconds from the piece start) lowered by `db`. The level ramps over `fade` seconds
    inside each span, so the sound outside the spans stays untouched; a span that reaches the start or the end of the
    piece is low right to that edge."""
    samples, sr = read_wav(piece)
    gain = np.ones(len(samples), np.float32)
    low = 10 ** (db / 20)
    ramp_len = max(1, int(round(fade * sr)))
    for start, end in spans:
        a, b = max(0, int(round(start * sr))), min(len(samples), int(round(end * sr)))
        if b <= a:
            continue
        n = min(ramp_len, (b - a) // 2)
        envelope = np.full(b - a, low, np.float32)
        if n:
            ramp = np.linspace(1.0, low, n + 1, dtype=np.float32)[1:]
            if a > 0:
                envelope[:n] = ramp
            if b < len(samples):
                envelope[-n:] = ramp[::-1]
        gain[a:b] = np.minimum(gain[a:b], envelope)
    out = Path(dst) if dst else Path(piece).with_name(Path(piece).stem + '_gated.wav')
    return write_wav(out, samples * gain[:, None], sr)
