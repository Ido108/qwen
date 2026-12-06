"""The audio guide of each part (design 10.6, 12.2): `render` frames long, from the part's first frame."""
from __future__ import annotations
from pathlib import Path
from ..schemas import GridPart
from ..steps.base import canonical_json, sha256_bytes, sha256_file
from . import ffmpeg as ff
from .files import path, read, write

SOURCES = {'mix': 'audio/mix44.wav', 'music': 'stems/music.wav', 'vocals': 'stems/vocals.wav'}
PAD = 0.08        # around every word of another speaker
MERGE = 0.15      # spans closer than this become one
_hashes: dict[tuple, str] = {}


def gate_speakers(piece_wav: Path, spans: list, db: float = -30, fade: float = 0.03):
    """The analysis package's gate (audio_io.gate_speakers): -30 dB inside the spans, 30 ms fades."""
    from ..analysis.audio_io import gate_speakers as gate
    return gate(piece_wav, spans, db=db, fade=fade)


def file_hash(file: Path) -> str:
    stat = file.stat()
    key = (str(file), stat.st_size, stat.st_mtime_ns)
    if key not in _hashes:
        _hashes[key] = sha256_file(file)
    return _hashes[key]


def speaker_spans(p, part: GridPart, speaker: str) -> list[list[float]]:
    """Word spans of every other speaker inside the piece, in seconds from the piece start."""
    speakers = read(p, 'analysis/speakers.json', {})
    words = {w['i']: w for w in read(p, 'analysis/words.json', {}).get('words', [])}
    start, length = part.first_frame / 24, part.render / 24
    spans = []
    for turn in speakers.get('turns', []):
        if turn['speaker'] == speaker:
            continue
        for i in range(turn['words'][0], turn['words'][1] + 1):
            word = words.get(i)
            if not word or word.get('type', 'word') != 'word':
                continue
            s, e = word['start'] - PAD - start, word['end'] + PAD - start
            if e > 0 and s < length:
                spans.append([max(0.0, s), min(length, e)])
    merged: list[list[float]] = []
    for s, e in sorted(spans):
        if merged and s - merged[-1][1] < MERGE:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [[round(s, 3), round(e, 3)] for s, e in merged]


def audio_piece(p, part: GridPart, source: str, ffmpeg: str | None = None) -> Path:
    """pieces/p<NN>_<hash>.wav for mix | music | vocals | silence | speaker:<S>; made once per content."""
    spans = []
    if source == 'silence':
        src = None
    elif source.startswith('speaker:'):
        src = path(p, SOURCES['mix'])
        spans = speaker_spans(p, part, source.split(':', 1)[1])
    else:
        src = path(p, SOURCES[source])
        if source == 'music' and not src.is_file():
            src = path(p, SOURCES['mix'])      # no stems: the full mix (the stems fallback, design 8.2)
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
        gated = gate_speakers(temp, spans, db=-30, fade=0.03)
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
