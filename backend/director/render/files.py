"""Reading and writing the project files the render package uses (design 3.1, 4.11 to 4.14).

renders/takes.json is kept as plain dicts so keys the Take model does not list (previous_job_ids, message) survive.
renders/state.json holds what the render package decides per part: needs_you, filler, QA redos, Ido's chosen take.
"""
from __future__ import annotations
import threading
from pathlib import Path
from ..schemas import Cast, Edits, Grid, Input, Options, Script, Timing, default_seed_base

TAKES = 'renders/takes.json'
STATE = 'renders/state.json'
JOINS = 'renders/joins.json'
_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def lock(p) -> threading.RLock:
    """One lock per project folder: the runner thread and the routes both write takes.json and state.json."""
    own = getattr(p, 'lock', None)
    if own is not None and hasattr(own, 'acquire'):
        return own  # the Project's own lock, which its update_takes and update_state also hold
    key = str(Path(p.root).resolve())
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def path(p, rel: str) -> Path:
    return Path(p.root) / rel


def read(p, rel: str, default=None):
    from ...common import read_json
    file = path(p, rel)
    return read_json(file) if file.is_file() else default


def write(p, rel: str, data) -> Path:
    from ...common import write_json
    file = path(p, rel)
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json(file, data)
    p.bump()
    return file


def project_input(p) -> Input:
    return Input.model_validate(read(p, 'input.json'))


def options(p) -> Options:
    return project_input(p).options


def seed_base(p) -> int:
    base = options(p).seed_base
    return base if base is not None else default_seed_base(p.id)


def grid(p) -> Grid:
    return Grid.model_validate(read(p, 'plan/grid.json'))


def cast(p) -> Cast:
    """plan/cast.json with the picked designs and Ido's cast edits on top (plan/store.py cast_of)."""
    from ..plan import store
    return store.cast_of(p) or Cast()


def edits(p) -> Edits:
    return Edits.model_validate(read(p, 'plan/edits.json', {}))


def script(p) -> Script:
    """plan/script.json with Ido's lock and pin from plan/edits.json on top (the prompt edits reach the script
    through validate and compose)."""
    result = Script.model_validate(read(p, 'plan/script.json'))
    changes = edits(p).parts
    for part in result.parts:
        edit = changes.get(str(part.index))
        if edit is not None:
            for key in ('locked', 'pinned_take'):
                if key in edit.model_fields_set:
                    setattr(part, key, getattr(edit, key))
    return result


def timing(p) -> dict:
    data = read(p, 'plan/timing.json')
    return {t.index: t for t in Timing.model_validate(data).parts} if data else {}


def takes(p) -> dict[str, list[dict]]:
    return read(p, TAKES, {})


def save_takes(p, data: dict) -> None:
    write(p, TAKES, data)


def state(p) -> dict:
    return read(p, STATE, {'parts': {}, 'waves': 1})


def save_state(p, data: dict) -> None:
    write(p, STATE, data)


def part_state(data: dict, index: int) -> dict:
    return data.setdefault('parts', {}).setdefault(str(index), {})
