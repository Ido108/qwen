"""refs_analysis (design 8.7): faces, gender and People match of every reference picture on the CPU, then one vision
call for kind, look, wardrobe, show and adult. A picture with someone who looks under 18 cannot be used (section 16
rule 1): the step fails with that reason until Ido removes the picture."""
from __future__ import annotations
from pathlib import Path
from ... import people
from ..analysis import refs
from ..analysis.files import read_input, write
from ..schemas import RefImage, Refs
from .base import Ctx

MINOR = 'Reference picture {n} shows someone who looks under 18. Remove it to continue.'


class RefsAnalysis:
    name = 'refs_analysis'
    code_version = 1
    needs = ('ingest',)

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        inp = read_input(p)
        values = {'references': [r.model_dump() for r in inp.references], 'brief': inp.brief}
        if any(not r.person_id for r in inp.references):
            values['people'] = sorted((x['id'], x.get('name', ''), x.get('image_ids', [])) for x in people.load())
        return values

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        inp = read_input(p)
        references = [r.model_dump() for r in inp.references]
        images = []
        if references:
            local = refs.analyze(references, people.load())
            described = refs.describe(ctx.llm, references, inp.brief)
            for n, item in enumerate(local, start=1):
                answer = described.get(n)
                if answer is None:
                    raise ValueError(f'The model did not describe reference picture {n}. Run the step again.')
                if not answer['adult']:
                    raise ValueError(MINOR.format(n=n))
                if answer['kind'] != 'real_photo' and not references[n - 1].get('person_id'):
                    # The face scan also finds faces on drawn characters; a People match is only a real photo's.
                    item = {**item, 'person_match': None}
                images.append(RefImage(**item, kind=answer['kind'], look=answer['look'], wardrobe=answer.get('wardrobe', ''),
                                       show=answer.get('show'), adult=True, adult_reason=answer['adult_reason']))
        return {'analysis/refs.json': write(p, 'analysis/refs.json', Refs(images=images))}


STEP = RefsAnalysis()
