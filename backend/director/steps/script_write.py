"""script_write (design 8.9): with no audio, write the dialogue or narration and decide its cast in the same call."""
from __future__ import annotations
from ..plan import briefs, playbooks, store
from ..plan.stepkit import PlanStep, call
from ..schemas import ScriptTextAnswer


class ScriptWriteStep(PlanStep):
    name = 'script_write'
    needs = ('ingest',)
    reads = ('input.json',)

    def applies(self, p) -> bool:
        return not store.has_audio(p)

    def run(self, p, ctx):
        data = store.input_of(p)
        pb = playbooks.load(data.format if data.format != 'auto' else 'general')
        facts = {'brief': data.brief, 'language': data.options.language,
                 'exact_words': data.exact_words.value if data.exact_words.kind == 'script' else None,
                 'references': [r.model_dump(include={'image_id', 'name', 'label', 'role_hint', 'person_id'}) for r in data.references],
                 **({'notes_from_the_user': store.pending_notes(p)} if store.pending_notes(p) else {})}
        answer = call(ctx, 'write', self.name, lambda level: briefs.script_write(pb, facts), 'script_write')
        script = ScriptTextAnswer.model_validate(answer)
        known = {c.id for c in script.characters}
        missing = sorted({t.speaker for t in script.turns} - known)
        if missing:
            raise ValueError(f'The script names speakers that are not in its cast: {", ".join(missing)}')
        return {'plan/script_text.json': store.save(p, 'plan/script_text.json', script)}


STEP = ScriptWriteStep()
