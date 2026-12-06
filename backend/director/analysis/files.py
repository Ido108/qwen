"""What the analysis steps need from a project: its folder (Project.root) and input.json. Every artifact is read and
written here, with backend.common.write_json (temp file and atomic replace)."""
from __future__ import annotations
import json
import os
from pathlib import Path
from pydantic import BaseModel
from ...common import write_json
from ..schemas import BlockedReason, Input
from ..steps.base import sha256_file
from .beats import song_guess


class StepBlocked(Exception):
    """The step cannot go on until Ido does something (design 3.2 `blocked`): the pipeline sets the project state
    `blocked` with this reason and message and runs the step again on Continue."""

    def __init__(self, reason: BlockedReason, message: str):
        if reason not in BlockedReason.__args__:
            raise ValueError(f'Unknown blocked reason {reason}')
        super().__init__(message)
        self.reason = reason
        self.message = message


def folder(p) -> Path:
    """The project folder: a Project (its `root`) or a path."""
    return Path(p) if isinstance(p, (str, os.PathLike)) else Path(p.root)


def read_input(p) -> Input:
    return Input.model_validate_json((folder(p) / 'input.json').read_text(encoding='utf-8'))


def file_hash(p, rel: str) -> str | None:
    path = folder(p) / rel
    return sha256_file(path) if path.is_file() else None


def read(p, rel: str) -> dict | None:
    path = folder(p) / rel
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def write(p, rel: str, data) -> Path:
    path = folder(p) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data.model_dump(by_alias=True) if isinstance(data, BaseModel) else data)
    return path


def audio_kind(p, inp: Input | None = None) -> str:
    """'music' or 'speech', for the steps that run before classify: a chosen format decides, then the kind of exact
    words, then a steady beat in the full mix (beats.song_guess)."""
    inp = inp or read_input(p)
    if inp.format != 'auto':
        return 'music' if inp.format == 'music_clip' else 'speech'
    if inp.exact_words.kind != 'none' and inp.exact_words.value.strip():
        return 'music' if inp.exact_words.kind == 'lyrics' else 'speech'
    mix = folder(p) / 'audio' / 'mix44.wav'
    return 'music' if mix.is_file() and song_guess(mix) else 'speech'


def speakers_with_singers(p) -> dict | None:
    """analysis/speakers.json with `song_lines[].singer` filled from analysis/singers.json (the duet step). The duet step
    writes its own file because a step never rewrites another step's output (the manifest keeps its hash)."""
    speakers = read(p, 'analysis/speakers.json')
    singers = read(p, 'analysis/singers.json')
    if speakers and singers:
        by_line = {item['line']: item['singer'] for item in singers.get('lines', [])}
        speakers['song_lines'] = [{**line, 'singer': by_line.get(n, line.get('singer'))}
                                  for n, line in enumerate(speakers.get('song_lines', []), start=1)]
    return speakers
