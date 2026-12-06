"""The state of each part for the page (design 6, ProjectView.parts[].state)."""
from __future__ import annotations
from . import files
from .qa import acceptable, has_hard


def part_state(history: list[dict], part_state: dict) -> str:
    if not history:
        return 'waiting'
    last = history[-1]
    chosen = next((t for t in history if t.get('chosen')), None)
    if last.get('cancelled_by') == 'user':
        return 'cancelled'
    if last['status'] in ('submitting', 'queued'):
        return 'queued'
    if last['status'] == 'running':
        return 'rendering'
    if last['status'] == 'succeeded' and not last.get('qa'):
        return 'checking'
    if chosen and part_state.get('filler_take') == chosen['take']:
        return 'filler'
    if part_state.get('needs_you'):
        return 'needs_you'
    if chosen and acceptable(chosen):
        return 'passed'
    if last['status'] == 'failed':
        return 'failed'
    if (last.get('qa') or {}).get('verdict') == 'redo':
        return 'redo'
    return 'waiting'


def part_states(p) -> dict[int, str]:
    takes, state = files.takes(p), files.state(p)
    return {part.index: part_state(takes.get(str(part.index), []), files.part_state(state, part.index))
            for part in files.grid(p).parts}


def chosen_takes(p) -> dict[int, dict]:
    """The take of each part in the film: the take Ido pinned (plan/edits.json) when it is finished and has no hard
    problem, else the chosen one."""
    pins = {x.index: x.pinned_take for x in files.script(p).parts if x.pinned_take is not None}
    out = {}
    for key, history in files.takes(p).items():
        index = int(key)
        pinned = next((t for t in history if t['take'] == pins.get(index) and t['status'] == 'succeeded'
                       and not has_hard(t)), None)
        take = pinned or next((t for t in history if t.get('chosen') and t['status'] == 'succeeded'), None)
        if take:
            out[index] = take
    return out
