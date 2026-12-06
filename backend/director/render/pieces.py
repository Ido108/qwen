"""The audio guide of each part (design 10.6, 12.2, no_stems.md): `render` frames long, from the part's first frame,
always cut from the full mix."""
from __future__ import annotations
from pathlib import Path
from ..schemas import GridPart
from ..steps.base import canonical_json, sha256_bytes, sha256_file
from . import ffmpeg as ff
from .files import path, read, write

MIX = 'audio/mix44.wav'
PAD = 0.08        # around every voiced line
MERGE = 0.15      # spans closer than this become one
LOW_DB = -30
_hashes: dict[tuple, str] = {}


def gate_speakers(piece_wav: Path, spans: list, db: float = LOW_DB, fade: float = 0.03):
    """The analysis package's gate (audio_io.gate_speakers): -30 dB inside the spans, 30 ms fades."""
    from ..analysis.audio_io import gate_speakers as gate
    return gate(piece_wav, spans, db=db, fade=fade)


def file_hash(file: Path) -> str:
    stat = file.stat()
    key = (str(file), stat.st_size, stat.st_mtime_ns)
    if key not in _hashes:
        _hashes[key] = sha256_file(file)
    return _hashes[key]


def voiced_spans(p, part: GridPart, speaker: str | None = None) -> list[list[float]]:
    """The timeline lines inside the piece (word times and speaker turns, with Ido's line edits), in seconds from the
    piece start, padded and merged: the lines of `speaker` (in a song only its lead or both lines), or every line when
    `speaker` is None."""
    from ..plan.stepkit import is_music, timeline
    music = is_music(p)
    start, length = part.first_frame / 24, part.render / 24
    spans = []
    for line in timeline(p, edits=True):
        if speaker is not None and (line['speaker'] != speaker or (music and line['voice'] not in ('lead', 'both'))):
            continue
        s, e = line['start'] - PAD - start, line['end'] + PAD - start
        if e > 0 and s < length:
            spans.append([max(0.0, s), min(length, e)])
    merged: list[list[float]] = []
    for s, e in sorted(spans):
        if merged and s - merged[-1][1] < MERGE:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [[round(s, 3), round(e, 3)] for s, e in merged]


def outside(spans: list[list[float]], length: float) -> list[list[float]]:
    """The parts of [0, length] that no span covers."""
    out, at = [], 0.0
    for s, e in spans:
        if s > at:
            out.append([round(at, 3), round(s, 3)])
        at = max(at, e)
    if at < length:
        out.append([round(at, 3), round(length, 3)])
    return out


def lowered_spans(p, part: GridPart, source: str) -> list[list[float]]:
    """What the piece lowers by 30 dB: `speaker:<S>` everything outside S's own lines, so only S's words can drive
    the mouth; `music` every voiced line; `mix` nothing."""
    if source.startswith('speaker:'):
        return outside(voiced_spans(p, part, source.split(':', 1)[1]), part.render / 24)
    if source == 'music':
        return voiced_spans(p, part)
    return []


def audio_piece(p, part: GridPart, source: str, ffmpeg: str | None = None) -> Path:
    """pieces/p<NN>_<hash>.wav for mix | music | silence | speaker:<S>, cut from the full mix; made once per content."""
    src = None if source == 'silence' else path(p, MIX)
    spans = lowered_spans(p, part, source) if src else []
    key = sha256_bytes(canonical_json({'source': source, 'file': file_hash(src) if src else None,
                                       'first_frame': part.first_frame, 'render': part.render,
                                       'spans': spans}).encode())[7:19]
    out = path(p, f'pieces/p{part.index:02d}_{key}.wav')
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.tmp.wav')
    seconds = f'{part.render / 24:.6f}'
    if src is None:
        ff.run(['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', seconds, '-ac', 2, '-ar', 48000, temp], ffmpeg)
    else:
        ff.run(['-ss', f'{part.first_frame / 24:.6f}', '-t', seconds, '-i', src, '-ac', 2, '-ar', 48000, temp], ffmpeg)
    if spans:
        gated = gate_speakers(temp, spans)
        if gated and Path(gated) != temp:
            Path(gated).replace(temp)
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
