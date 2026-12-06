"""The film (design 14, clip3 assemble3.py port): every part's chosen take trimmed to [a, b), retimed to exactly its
keep frames and encoded alone, then joined without re-encoding, with the master sound."""
from __future__ import annotations
import hashlib
import threading
import time
from pathlib import Path
from . import cuts, files, joins
from . import ffmpeg as ff
from .status import chosen_takes

ENCODE = ['-c:v', 'libx264', '-crf', 13, '-preset', 'medium', '-pix_fmt', 'yuv420p', '-r', 24,
          '-video_track_timescale', 24000, '-threads', 4]
AUDIO = ['-c:a', 'aac', '-b:a', '256k', '-ar', 48000, '-ac', 2]
_encode_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def _encode_lock(p) -> threading.Lock:
    with _guard:
        return _encode_locks.setdefault(str(Path(p.root).resolve()), threading.Lock())


def master_sound(p) -> Path | None:
    return next(iter(sorted(files.path(p, 'audio').glob('source.*'))), None)


def plan_joins(p, write: bool, ffmpeg: str | None = None) -> dict[str, dict]:
    """renders/joins.json entries for every part with a chosen take; an entry is reused when its take, path, keep
    and version match (clip3 reused on the path alone)."""
    old = files.read(p, files.JOINS, {})
    lipsync = {x.index: bool(x.lipsync) for x in files.script(p).parts}
    chosen = chosen_takes(p)
    out = {}
    for part in files.grid(p).parts:
        take = chosen.get(part.index)
        if not take:
            continue
        before = old.get(str(part.index))
        if before and (before.get('take'), before['path'], before['keep'], before.get('v')) == \
                (take['take'], take['video_path'], part.keep, joins.VERSION):
            out[str(part.index)] = before
            continue
        checks = take.get('checks') or {}
        if 'n' in checks:
            found, n = checks['cuts'], checks['n']
        else:
            f = cuts.frames(Path(take['video_path']), ffmpeg)
            found, n = sorted(set(cuts.detect(f) + cuts.detect_tail(f))), len(f)
        out[str(part.index)] = {'take': take['take'], 'path': take['video_path'],
                                **joins.plan_join(found, n, part.keep, lipsync.get(part.index, False))}
    if write:
        files.write(p, files.JOINS, out)
    return out


def _part_clip(p, join: dict, keep: int, width: int, height: int, own_audio: bool, ffmpeg: str | None) -> Path:
    a, b, hold = join['a'], join['b'], join['hold']
    key = hashlib.md5(f"{join['path']}|{a}|{b}|{keep}|{hold}|{width}x{height}|{own_audio}".encode()).hexdigest()[:10]
    out = files.path(p, f'joined/sec_{join.get("index", 0):02d}_{key}.mp4')
    if out.is_file():
        return out
    scale = 1 if hold else keep / (b - a)
    vf = (f'trim=start_frame={a}:end_frame={b},setpts=(PTS-STARTPTS)*{scale:.6f},fps=24,scale={width}:{height},'
          f'setsar=1,tpad=stop_mode=clone:stop={keep},setpts=PTS-STARTPTS')
    args = ['-i', join['path'], '-vf', vf, '-frames:v', keep]
    if own_audio:
        args += ['-af', f'atrim=start={a / 24:.6f}:end={b / 24:.6f},asetpts=PTS-STARTPTS,atempo={1 / scale:.6f},'
                        f'apad,atrim=end={keep / 24:.6f}', *AUDIO]
    else:
        args += ['-an']
    return _encode(out, args, keep, ffmpeg)


def _black_clip(p, keep: int, width: int, height: int, own_audio: bool, ffmpeg: str | None) -> Path:
    out = files.path(p, f'joined/black_{width}x{height}_{keep}_{int(own_audio)}.mp4')
    if out.is_file():
        return out
    args = ['-f', 'lavfi', '-i', f'color=c=black:s={width}x{height}:r=24']
    if own_audio:
        args += ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', f'{keep / 24:.6f}', *AUDIO]
    return _encode(out, args + ['-frames:v', keep], keep, ffmpeg)


def _encode(out: Path, args: list, keep: int, ffmpeg: str | None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.tmp.mp4')
    ff.run([*args, *ENCODE, temp], ffmpeg)
    count = ff.frame_count(temp, ffmpeg)
    if count != keep:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f'A joined part has {count} frames instead of {keep}.')
    temp.replace(out)
    return out


def assemble(project, partial: bool = False, ffmpeg: str | None = None, min_interval: float = 60) -> Path:
    """final/clean.mp4 (every part must have a chosen take), or final/preview.mp4 with black frames for the parts
    that are not ready (rebuilt at most every `min_interval` seconds)."""
    p = project
    out = files.path(p, 'final/preview.mp4' if partial else 'final/clean.mp4')
    if partial and out.is_file() and time.time() - out.stat().st_mtime < min_interval:
        return out
    with _encode_lock(p):
        grid, options, inp = files.grid(p), files.options(p), files.project_input(p)
        master = master_sound(p)
        own_audio = master is None and inp.audio is None and options.voice_mode == 'model'
        if master is None and not own_audio:
            raise RuntimeError('The project has no sound file.')
        planned = plan_joins(p, write=False, ffmpeg=ffmpeg)
        missing = [part.index for part in grid.parts if str(part.index) not in planned]
        if missing and not partial:
            raise RuntimeError(f'Part {", ".join(str(i + 1) for i in missing)} has no finished take yet.')
        if not partial:
            files.write(p, files.JOINS, planned)
        clips = []
        for part in grid.parts:
            join = planned.get(str(part.index))
            clips.append(_part_clip(p, {**join, 'index': part.index}, part.keep, options.width, options.height,
                                    own_audio, ffmpeg) if join else
                         _black_clip(p, part.keep, options.width, options.height, own_audio, ffmpeg))
        listing = files.path(p, 'joined/preview_list.txt' if partial else 'joined/list.txt')
        listing.write_text(''.join(f"file '{clip.name}'\n" for clip in clips), encoding='utf-8')
        total = sum(part.keep for part in grid.parts)
        args = ['-f', 'concat', '-safe', 0, '-i', listing]
        if master:
            args += ['-i', master, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-t', f'{total / 24:.6f}', *AUDIO[:4]]
        else:
            args += ['-map', '0', '-c', 'copy']
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_name(out.stem + '.tmp.mp4')
        ff.run([*args, '-movflags', '+faststart', temp], ffmpeg)
        frames = ff.frame_count(temp, ffmpeg)
        info = ff.probe(temp)
        if frames != total:
            raise RuntimeError(f'The film has {frames} frames instead of {total}.')
        if info['audio_seconds'] is None or abs(info['audio_seconds'] - total / 24) > 0.05:
            raise RuntimeError('The sound of the film is shorter than the picture.')
        temp.replace(out)
        return out
