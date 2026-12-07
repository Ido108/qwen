"""write (design 11.1): parts in groups of `writer_group_size`, up to 3 groups at once; each group is a writer call and
a checker call with the checklist; then the whole-piece critic returns only the parts it changed. Locked parts and
parts with an edited writer prompt go to the writers as fixed context and are never changed."""
from __future__ import annotations
from ..plan import briefs, store
from ..plan.stepkit import PlanStep, call, load_script, playbook_of
from ..plan.validators import fix_text_risks
from ..plan.writing import Writing, run_groups, written
from ..schemas import Script, ScriptStyle
from .story import READS


def edit_inputs(p) -> dict:
    """Writing steps hash the playbook version but not Ido's edits: an edit changes only its part (compose re-checks
    it), never the whole plan (design 3.5)."""
    return {'playbook': playbook_of(p).versions}


class WriteStep(PlanStep):
    name = 'write'
    needs = ('story',)
    reads = READS + ('plan/story.json', 'analysis/words.json', 'analysis/speakers.json', 'analysis/singers.json')

    def extra_inputs(self, p) -> dict:
        return edit_inputs(p)

    def run(self, p, ctx):
        w = Writing(p)
        level = w.data.level
        previous = {part.index: part for part in (load_script(p, 'plan/script.json') or Script(
            playbook='', playbook_version=0)).parts}
        indexes = [part.index for part in w.data.grid.parts]
        fixed = [i for i in indexes if w.fixed(i, previous.get(i))]
        open_parts = [i for i in indexes if i not in fixed]
        notes = store.pending_notes(p)
        common = w.common(level)
        common['fixed'] = [{'index': i, 'prompt': w.script_part(i, {}, previous.get(i)).writer_prompt} for i in fixed]

        def group(chunk: list[int]) -> list[dict]:
            data = {**common, 'parts': [w.part(i) for i in chunk]}
            answer = call(ctx, 'write', 'write', lambda lv: briefs.write(w.pb, lv, {**data, 'content_level': lv},
                                                                         notes), 'write', level=level)
            draft = written(answer, set(chunk))
            if w.pb.config.get('checker') and draft:
                answer = call(ctx, 'write', 'write_check',
                              lambda lv: briefs.check(w.pb, lv, {**data, 'content_level': lv}, draft, notes),
                              'write', level=level)
                checked = {part['index']: part for part in written(answer, set(chunk))}
                draft = [checked.get(part['index'], part) for part in draft]
            for part in draft:
                part['prompt'] = fix_text_risks(part['prompt'])
            return draft

        parts = run_groups(open_parts, w.pb.config.get('writer_group_size', 13), group) if open_parts else {}
        if w.pb.config.get('critic') and parts:
            data = {**common, 'parts': [{'index': i, 'prompt': part['prompt'], 'setting': part['setting'],
                                         'line_plan': part['line_plan']} for i, part in sorted(parts.items())]}
            answer = call(ctx, 'write', 'critic', lambda lv: briefs.critic(w.pb, lv, {**data, 'content_level': lv},
                                                                           notes), 'critic', level=level)
            for part in written(answer, set(parts)):
                part['prompt'] = fix_text_risks(part['prompt'])
                parts[part['index']] = part
        rewrites = store.load(p, 'plan/rewrites.json') or {}
        if any(str(i) in rewrites for i in open_parts):
            store.save(p, 'plan/rewrites.json', {k: v for k, v in rewrites.items() if int(k) not in open_parts})
        script = Script(playbook=w.pb.name, playbook_version=w.pb.version, style=ScriptStyle(ending=w.data.ending),
                        parts=[w.script_part(i, parts.get(i, {}), previous.get(i)) for i in indexes])
        return {'plan/draft.json': store.save(p, 'plan/draft.json', script)}


STEP = WriteStep()
