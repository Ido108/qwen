"""fix (design 11.1, 11.2): parts that failed validation are rewritten with their exact issues, at most 2 rounds;
a part still failing gets needs_rewrite. `rewrite()` is the same call for the render package's QA redo and for Ido's
notes on selected parts: it keeps the result in plan/rewrites.json and composes the plan again."""
from __future__ import annotations
import time
from ..plan import store
from ..plan.stepkit import PlanData, PlanStep, load_script
from ..plan.validators import validate_part
from ..plan.writing import Writing, call_fix, run_groups
from ..schemas import Script, Validation
from .story import READS
from .write import edit_inputs

ROUNDS = 2


def _rounds(p, ctx, w: Writing, parts: dict, todo: list[int], extra: dict[int, list[str]], step: str) -> list[int]:
    """Rewrites `todo` until each part validates, at most ROUNDS calls per part. Returns the parts that now pass."""
    passed, answered = [], set()
    notes = store.pending_notes(p)
    for _ in range(ROUNDS):
        if not todo:
            break

        def work(chunk: list[int]) -> list[dict]:
            items = [{**w.part(i), 'prompt': parts[i].writer_prompt,
                      'problems': list(extra.get(i, [])) + [issue.detail for issue in parts[i].validation.issues]}
                     for i in chunk]
            return call_fix(ctx, w, step, items, w.data.level, notes)

        answers = run_groups(todo, w.pb.config.get('writer_group_size', 13), work)
        still = []
        for i in todo:
            if i in answers:
                new = w.script_part(i, answers[i], None)
                issues = validate_part(new, w.data.ctx_for(i))
                new.validation = Validation(ok=not issues, issues=issues)
                new.needs_rewrite = bool(issues)
                parts[i] = new
                answered.add(i)
            if i in answered and parts[i].validation.ok:
                passed.append(i)
            else:
                still.append(i)
        todo, extra = still, {}
    return passed


class FixStep(PlanStep):
    name = 'fix'
    needs = ('validate',)
    reads = READS + ('plan/draft.json', 'plan/validation.json', 'analysis/words.json', 'analysis/refs.json',
                     'plan/script_text.json')

    def extra_inputs(self, p) -> dict:
        return edit_inputs(p)

    def run(self, p, ctx):
        w = Writing(p)
        script = load_script(p, 'plan/draft.json')
        checks = store.load(p, 'plan/validation.json') or {'parts': {}}
        parts = {part.index: part for part in script.parts}
        for i, part in parts.items():
            part.validation = Validation.model_validate(checks['parts'].get(str(i), {}))
        todo = [i for i, part in sorted(parts.items()) if not part.validation.ok and not w.fixed(i, part)]
        passed = _rounds(p, ctx, w, parts, todo, {}, self.name)
        for i in todo:
            parts[i].needs_rewrite = i not in passed
        fixed = script.model_copy(update={'parts': [parts[i] for i in sorted(parts)]})
        return {'plan/fixed.json': store.save(p, 'plan/fixed.json', fixed)}


STEP = FixStep()


def rewrite(project, ctx, indexes: list[int], issues: dict[int, list[str]]) -> list[int]:
    """Rewrite these parts with these problems (QA findings or Ido's note), keep everything else. Locked parts are
    left alone. The new prompts go to plan/rewrites.json and plan/script.json is composed again. Returns the parts whose
    rewrite passed validation."""
    from .compose import STEP as compose
    w = Writing(project, PlanData(project))
    script = load_script(project, 'plan/script.json')
    parts = {part.index: part for part in script.parts}
    todo = [i for i in indexes if i in parts and not parts[i].locked]
    for i in todo:
        parts[i].validation = Validation()
    passed = _rounds(project, ctx, w, parts, todo, {i: issues.get(i, []) for i in todo}, 'fix')
    rewrites = store.load(project, 'plan/rewrites.json') or {}
    for i in passed:
        part = parts[i]
        rewrites[str(i)] = {'writer_prompt': part.writer_prompt, 'line_plan': part.line_plan, 'setting': part.setting,
                            'idea': part.idea, 'at': ctx.clock() if ctx else time.time()}
    if passed:
        store.save(project, 'plan/rewrites.json', rewrites)
        compose.run(project, ctx)
    return passed
