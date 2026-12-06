"""validate (design 11.2): code checks every written part; risk words go to the event log for the review table."""
from __future__ import annotations
from ..plan import store
from ..plan.stepkit import PlanData, PlanStep, load_script
from ..plan.validators import validate_part, validate_script
from ..schemas import Validation
from .story import READS
from .write import edit_inputs


def check_all(p, ctx, script, data: PlanData | None = None) -> dict:
    """{'parts': {index: Validation}, 'script': [issues]} and the risk words logged per part."""
    data = data or PlanData(p)
    result = {'parts': {}, 'script': [i.model_dump() for i in validate_script(script.parts, data.grid.parts)]}
    for part in script.parts:
        if part.index not in data.timing:
            continue
        plan_ctx = data.ctx_for(part.index)
        issues = validate_part(part, plan_ctx)
        result['parts'][str(part.index)] = Validation(ok=not issues, issues=issues).model_dump()
        if plan_ctx.risks:
            ctx.log({'type': 'risk_words', 'part': part.index, 'words': plan_ctx.risks})
    return result


class ValidateStep(PlanStep):
    name = 'validate'
    needs = ('write',)
    reads = READS + ('plan/draft.json', 'analysis/words.json', 'analysis/refs.json', 'plan/script_text.json')

    def extra_inputs(self, p) -> dict:
        return edit_inputs(p)

    def run(self, p, ctx):
        result = check_all(p, ctx, load_script(p, 'plan/draft.json'))
        return {'plan/validation.json': store.save(p, 'plan/validation.json', result)}


STEP = ValidateStep()
