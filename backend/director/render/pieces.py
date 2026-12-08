"""The audio guide of each part (design 10.6, 12.2, no_stems.md): `render` frames long, from the part's first frame,
always the full mix with nothing lowered."""
from __future__ import annotations
from pathlib import Path
from ..schemas import GridPart
from ..steps.base import canonical_json, sha256_bytes, sha256_file
from . import ffmpeg as ff
from .files import path, read, write

MIX = 'audio/mix44.wav'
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
    `quiet`: the pauses inside the singing (seconds of the part), where the whole mix is silent for a moment, because
    with music there the model moves the lips as if talking (composer.word_pauses)."""
    src = None if source == 'silence' else path(p, MIX)
    quiet = [(round(a, 3), round(b, 3)) for a, b in quiet] if src is not None else []
    key = sha256_bytes(canonical_json({'source': 'silence' if src is None else 'mix',
                                       'file': file_hash(src) if src else None,
                                       'first_frame': part.first_frame, 'render': part.render,
                                       **({'quiet': quiet} if quiet else {})}).encode())[7:19]
    out = path(p, f'pieces/p{part.index:02d}_{key}.wav')
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.tmp.wav')
    seconds = f'{part.render / 24:.6f}'
    if src is None:
        ff.run(['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', seconds, '-ac', 2, '-ar', 48000, temp], ffmpeg)
    else:
        mute = ['-af', "volume=0:enable='" + '+'.join(f'between(t,{a},{b})' for a, b in quiet) + "'"] if quiet else []
        ff.run(['-ss', f'{part.first_frame / 24:.6f}', '-t', seconds, '-i', src, *mute, '-ac', 2, '-ar', 48000, temp],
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
