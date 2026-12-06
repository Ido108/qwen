"""ingest (design 8.1): the chosen section of the audio upload as audio/source.wav (the command of
POST /api/audio-uploads/{id}/part: input seek, PCM WAV) and its stereo 44.1 kHz decode audio/mix44.wav."""
from __future__ import annotations
from pathlib import Path
from ...common import resolve_audio_guide
from ..analysis.audio_io import duration, run_ffmpeg, to_wav
from ..analysis.files import folder, read_input
from .base import Ctx

EMPTY = 'This part of the audio is empty. Choose a start inside the audio.'


class Ingest:
    name = 'ingest'
    code_version = 1
    needs: tuple[str, ...] = ()

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        audio = read_input(p).audio
        return {'audio': audio.model_dump() if audio else None}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        audio = read_input(p).audio
        if audio is None:
            return {}       # no audio: tts makes audio/source.wav later
        if audio.end is not None and audio.end <= audio.start + 0.05:
            raise ValueError('The end must come after the start.')
        upload = resolve_audio_guide(audio.upload_id)
        root = folder(p)
        args = ['-ss', f'{audio.start:.3f}', '-i', str(upload)]
        if audio.end is not None:
            args += ['-t', f'{audio.end - audio.start:.3f}']
        try:
            source = run_ffmpeg(args + ['-vn', '-c:a', 'pcm_s16le'], root / 'audio' / 'source.wav', ctx.ffmpeg)
            if duration(source) <= 0.05:
                raise ValueError(EMPTY)
        except ValueError as exc:
            (root / 'audio' / 'source.wav').unlink(missing_ok=True)
            raise ValueError(EMPTY) from exc
        mix = to_wav(source, root / 'audio' / 'mix44.wav', ac=2, ar=44100, ffmpeg=ctx.ffmpeg)
        return {'audio/source.wav': source, 'audio/mix44.wav': mix}


STEP = Ingest()
