"""Stems shared by projects (design 8.2): DATA_DIR/director/.stems/<cache key>/ holds vocals.wav, music.wav and
stems.json, so the same audio section is never separated twice. A stems job Ido cancelled leaves a mark there and is
not enqueued again until the page's "Separate again" clears it."""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path
from ...common import DATA_DIR, write_json

CACHE_DIR = DATA_DIR / 'director' / '.stems'
FILES = ('vocals.wav', 'music.wav')


def cache_key(upload_id: str, start: float = 0.0, end: float | None = None) -> str:
    """The upload id for the whole file, else '<upload id stem>_<start ms>_<end ms>' ('end' when open-ended)."""
    if not start and end is None:
        return upload_id
    stop = 'end' if end is None else str(int(round(end * 1000)))
    return f'{Path(upload_id).stem}_{int(round(start * 1000))}_{stop}'


def directory(key: str) -> Path:
    return CACHE_DIR / key


def lookup(key: str) -> Path | None:
    folder = directory(key)
    return folder if all((folder / name).is_file() for name in FILES) else None


def link_into(project_dir: Path, key: str) -> dict[str, Path]:
    """Hard links of the cached stems in <project>/stems/ (a copy when linking fails, for example across drives)."""
    source = lookup(key)
    if source is None:
        raise FileNotFoundError(key)
    target = Path(project_dir) / 'stems'
    target.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in FILES:
        destination = target / name
        temporary = target / f'.{name}.link'
        temporary.unlink(missing_ok=True)
        try:
            os.link(source / name, temporary)
        except OSError:
            shutil.copyfile(source / name, temporary)
        temporary.replace(destination)
        out[f'stems/{name}'] = destination
    return out


def _mark(key: str, name: str) -> Path:
    return directory(key) / name


def remember_job(key: str, job_id: str) -> None:
    directory(key).mkdir(parents=True, exist_ok=True)
    write_json(_mark(key, 'job.json'), {'job_id': job_id})


def pending_job(key: str) -> str | None:
    try:
        return json.loads(_mark(key, 'job.json').read_text(encoding='utf-8')).get('job_id')
    except (FileNotFoundError, ValueError):
        return None


def forget_job(key: str) -> None:
    _mark(key, 'job.json').unlink(missing_ok=True)


def mark_cancelled(key: str) -> None:
    directory(key).mkdir(parents=True, exist_ok=True)
    write_json(_mark(key, 'cancelled.json'), {'cancelled_by': 'user'})


def cancelled(key: str) -> bool:
    return _mark(key, 'cancelled.json').is_file()


def clear_cancelled(key: str) -> None:
    """"Separate again" on the page: the next run of the stems step may enqueue a job."""
    _mark(key, 'cancelled.json').unlink(missing_ok=True)
