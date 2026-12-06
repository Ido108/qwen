"""beats (design 8.6, music only): tempo, beat grid and downbeat of the mix."""
from __future__ import annotations
from pathlib import Path
from ..analysis.beats import detect
from ..analysis.files import audio_kind, file_hash, folder, read, read_input, write
from .base import Ctx


class BeatsStep:
    name = 'beats'
    code_version = 1
    needs = ('stems',)

    def applies(self, p) -> bool:
        inp = read_input(p)
        return inp.audio is not None and audio_kind(inp, read(p, 'stems/stems.json')) == 'music'

    def inputs(self, p) -> dict:
        return {'mix': file_hash(p, 'audio/mix44.wav')}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        beats = detect(folder(p) / 'audio' / 'mix44.wav')
        return {'analysis/beats.json': write(p, 'analysis/beats.json', beats)}


STEP = BeatsStep()
