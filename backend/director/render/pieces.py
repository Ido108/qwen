"""The audio guide of each part (design 10.6, 12.2, no_stems.md): `render` frames long, from the part's first frame,
always the full mix with nothing lowered."""
from __future__ import annotations
from pathlib import Path
from ..schemas import GridPart
from ..steps.base import canonical_json, sha256_bytes, sha256_file
from . import ffmpeg as ff
from .files import path, read, write

MIX = 'audio/mix44.wav'
VOICE = 'audio/vocals.wav'
_hashes: dict[tuple, str] = {}


def file_hash(file: Path) -> str:
    stat = file.stat()
    key = (str(file), stat.st_size, stat.st_mtime_ns)
    if key not in _hashes:
        _hashes[key] = sha256_file(file)
    return _hashes[key]


def audio_piece(p, part: GridPart, source: str, ffmpeg: str | None = None,
                quiet: list[tuple[float, float]] = ()) -> Path:
    """pieces/p<NN>_<hash>.wav: silence, or the full mix as it is for every other source (mix, music, speaker:<S>).
    Nothing in the song is lowered: Ido wants every guide to carry the whole song (who sings is told in the prompt).
    `quiet`: the pauses and held notes inside the singing (composer.word_pauses). A part that has them hears only the
    voice (audio/vocals.wav, when the project has it): with the music there the model keeps the lips talking through
    the pause, and with the pause muted it loses the song. Parts without them, and parts without singing, keep the mix."""
    src = None if source == 'silence' else path(p, MIX)
    voice = path(p, VOICE)
    if src is not None and quiet and voice.is_file():
        src, kind = voice, 'voice'
    else:
        kind = 'silence' if src is None else 'mix'
    key = sha256_bytes(canonical_json({'source': kind, 'file': file_hash(src) if src else None,
                                       'first_frame': part.first_frame, 'render': part.render}).encode())[7:19]
    out = path(p, f'pieces/p{part.index:02d}_{key}.wav')
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.tmp.wav')
    seconds = f'{part.render / 24:.6f}'
    if src is None:
        ff.run(['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', seconds, '-ac', 2, '-ar', 48000, temp], ffmpeg)
    else:
        ff.run(['-ss', f'{part.first_frame / 24:.6f}', '-t', seconds, '-i', src, '-ac', 2, '-ar', 48000, temp],
               ffmpeg)
    temp.replace(out)
    return out


def upload(p, jobs, file: Path, name: str, cache: str, kind: str) -> dict:
    """Upload a piece or a reference picture once per content hash; the record is kept in <cache> (uploads.json)."""
    records = read(p, cache, {})
    digest = file_hash(file)
    if digest not in records:
        records[digest] = jobs.upload_audio(file, name) if kind == 'audio' else jobs.upload_image(file)
        write(p, cache, records)
    return records[digest]
