"""qa: code checks and the vision checks of every finished take that has no verdict (design 13.1, 13.2).
Output: renders/qa.json, the verdict of each part's chosen take."""
from __future__ import annotations
from pathlib import Path
from ..render import files, qa
from .render import file_hashes


class QaStep:
    name = 'qa'
    code_version = 1
    needs = ('render',)

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        return {**file_hashes(p, 'renders/render.json'), 'level': files.options(p).content_level}

    def run(self, p, ctx) -> dict[str, Path]:
        qa.check_takes(p, ctx)
        summary = {key: {'take': t['take'], 'verdict': (t.get('qa') or {}).get('verdict')}
                   for key, history in sorted(files.takes(p).items()) for t in history if t.get('chosen')}
        return {'renders/qa.json': files.write(p, 'renders/qa.json', summary)}


STEP = QaStep()
