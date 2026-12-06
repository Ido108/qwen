"""assemble: renders/joins.json and final/clean.mp4 from the chosen takes (design 14)."""
from __future__ import annotations
from pathlib import Path
from ..render import assemble, files
from ..render.status import chosen_takes
from .base import sha256_file
from .render import file_hashes


class AssembleStep:
    name = 'assemble'
    code_version = 1
    needs = ('redo',)

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        o = files.options(p)
        sound = assemble.master_sound(p)
        return {**file_hashes(p, 'plan/grid.json', 'plan/script.json'),
                'takes': {i: [t['take'], t['video_path']] for i, t in sorted(chosen_takes(p).items())},
                'sound': sha256_file(sound) if sound else None, 'size': [o.width, o.height], 'voice': o.voice_mode}

    def run(self, p, ctx) -> dict[str, Path]:
        film = assemble.assemble(p, partial=False, ffmpeg=ctx.ffmpeg)
        return {'final/clean.mp4': film, files.JOINS: files.path(p, files.JOINS)}


STEP = AssembleStep()
