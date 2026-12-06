"""The app's own ffmpeg binary, run without a console window."""
from __future__ import annotations
import subprocess
from pathlib import Path

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def exe(ffmpeg: str | None = None) -> str:
    if ffmpeg and ffmpeg != 'ffmpeg':
        return ffmpeg
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run(args: list, ffmpeg: str | None = None, **kwargs) -> subprocess.CompletedProcess:
    """ffmpeg -nostdin -y -v error <args>; raises with ffmpeg's own message on failure."""
    result = subprocess.run([exe(ffmpeg), '-nostdin', '-y', '-v', 'error', *map(str, args)], capture_output=True,
                            creationflags=NO_WINDOW, **kwargs)
    if result.returncode:
        message = result.stderr.decode('utf-8', 'replace') if isinstance(result.stderr, bytes) else result.stderr
        raise RuntimeError(f'ffmpeg failed: {message.strip()[-800:]}')
    return result


def frame_count(path: Path, ffmpeg: str | None = None) -> int:
    """Exact video frame count (stream copy to null, the clip3 way)."""
    result = run(['-i', path, '-map', '0:v:0', '-c', 'copy', '-f', 'null', '-', '-progress', '-'], ffmpeg)
    lines = [line for line in result.stdout.decode().splitlines() if line.startswith('frame=')]
    return int(lines[-1][6:]) if lines else 0


def probe(path: Path) -> dict:
    """{width, height, has_audio, audio_seconds, video_seconds} of a media file (PyAV, no decode)."""
    import av
    with av.open(str(path)) as media:
        video = media.streams.video[0] if media.streams.video else None
        audio = media.streams.audio[0] if media.streams.audio else None

        def seconds(stream):
            if stream is None:
                return None
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
            return media.duration / 1_000_000 if media.duration else None
        return {'width': video.codec_context.width if video else 0, 'height': video.codec_context.height if video else 0,
                'has_audio': audio is not None, 'audio_seconds': seconds(audio), 'video_seconds': seconds(video)}
