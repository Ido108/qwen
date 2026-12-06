"""redo: QA-driven re-renders in waves with limits (design 13.3), then a safe filler for a part whose every take has
a hard problem. Output: renders/redo.json.

Each redo first asks the writer to fix the exact problems (the planning package's fix.rewrite), or only changes the
seed when every problem is `broken` and the prompt validated, or when the part is locked."""
from __future__ import annotations
import math
from pathlib import Path
from ..render import files, qa, submit, wait
from .render import file_hashes

EXHAUSTED = 'The check still found problems in this part. Choose a take or render it again.'
rewrite = None      # tests set a stand-in; otherwise the planning package's fix.rewrite(p, ctx, indexes, issues)


def _rewriter():
    if rewrite is not None:
        return rewrite
    try:
        from .fix import rewrite as planned
    except ImportError:
        return None
    return planned


def _issues(take: dict) -> list[str]:
    verdict = take.get('qa') or {}
    found = [f'shot {pr["shot"]}: {pr["detail"]}' if pr.get('shot') else pr['detail'] for pr in verdict.get('problems', [])]
    return found + ([verdict['fix']] if verdict.get('fix') else [])


def candidates(p) -> list[int]:
    """Parts with no acceptable take whose newest take was checked and asked for a redo, within the per-part limit;
    never a part Ido cancelled, pinned or that already got its filler."""
    options, state = files.options(p), files.state(p)
    script = {x.index: x for x in files.script(p).parts}
    out = []
    for key, history in sorted(files.takes(p).items(), key=lambda item: int(item[0])):
        index, last = int(key), history[-1]
        part_state = files.part_state(state, index)
        if (index not in script or script[index].pinned_take is not None or submit.cancelled_by_user(history)
                or any(qa.acceptable(t) for t in history) or last['status'] != 'succeeded'
                or (last.get('qa') or {}).get('verdict') != 'redo' or part_state.get('filler_take')
                or part_state.get('redos', 0) >= options.max_redo_per_part):
            continue
        out.append(index)
    return out


class RedoStep:
    name = 'redo'
    code_version = 1
    needs = ('qa',)

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        o = files.options(p)
        return {**file_hashes(p, 'renders/qa.json'), 'limits': [o.max_redo_per_part, o.redo_budget_ratio, o.max_waves]}

    def run(self, p, ctx) -> dict[str, Path]:
        options = files.options(p)
        budget = math.ceil(options.redo_budget_ratio * len(files.grid(p).parts))
        while files.state(p).get('waves', 1) < options.max_waves:
            if ctx.cancelled():
                raise InterruptedError('Stopped before the next re-render.')
            todo = candidates(p)[:budget]
            if not todo:
                break
            self._wave(p, ctx, todo)
        self._finish(p, ctx)
        state = files.state(p)
        summary = {'waves': state.get('waves', 1),
                   'needs_you': sorted(int(k) for k, v in state['parts'].items() if v.get('needs_you')),
                   'filler': sorted(int(k) for k, v in state['parts'].items() if v.get('filler_take'))}
        return {'renders/redo.json': files.write(p, 'renders/redo.json', summary)}

    def _wave(self, p, ctx, todo: list[int]) -> None:
        script = {x.index: x for x in files.script(p).parts}
        takes = files.takes(p)
        issues = {}
        for index in todo:
            last = takes[str(index)][-1]
            seed_only = script[index].locked or (script[index].validation.ok and all(
                pr['class'] == 'broken' for pr in last['qa']['problems']))
            if not seed_only:
                issues[index] = _issues(last)
        fix = _rewriter()
        if issues and fix:
            fix(p, ctx, sorted(issues), issues)     # a part whose rewrite fails validation keeps its prompt
        with files.lock(p):
            state = files.state(p)
            state['waves'] = state.get('waves', 1) + 1
            for index in todo:
                part_state = files.part_state(state, index)
                part_state['redos'] = part_state.get('redos', 0) + 1
            files.save_state(p, state)
        ctx.log({'event': 'redo_wave', 'wave': state['waves'], 'parts': todo, 'rewritten': sorted(issues)})
        for index in todo:
            submit.submit_take(p, ctx, index, 'qa')
        wait.wait_all(p, ctx)
        qa.check_takes(p, ctx)

    def _finish(self, p, ctx) -> None:
        """After the limits: a part with only hard-problem takes gets one safe filler; any other part without an
        acceptable take keeps its best take and waits for Ido."""
        fillers = []
        script = {x.index: x for x in files.script(p).parts}
        state = files.state(p)
        for key, history in files.takes(p).items():
            index = int(key)
            part_state = files.part_state(state, index)
            checked = [t for t in history if t['status'] == 'succeeded' and t.get('qa')]
            if (not checked or any(qa.acceptable(t) for t in history) or submit.cancelled_by_user(history)
                    or history[-1]['status'] in submit.OPEN or part_state.get('needs_you')
                    or script.get(index) is None or script[index].pinned_take is not None):
                continue
            if all(qa.has_hard(t) for t in checked) and not part_state.get('filler_take'):
                fillers.append(index)
            else:
                submit.set_needs_you(p, index, EXHAUSTED)
        for index in fillers:
            submit.submit_take(p, ctx, index, 'filler')
        if fillers:
            wait.wait_all(p, ctx)
            qa.check_takes(p, ctx, only=fillers)
            takes, state = files.takes(p), files.state(p)
            for index in fillers:
                if not (any(t.get('chosen') for t in takes.get(str(index), []))
                        or files.part_state(state, index).get('needs_you')):
                    submit.set_needs_you(p, index, EXHAUSTED)     # the filler broke a hard rule too


STEP = RedoStep()
