"""captions: off in the first version (design 1, 14.2). The step slot exists so the graph and the manifest keep
their names; it never applies until captions are built."""
from __future__ import annotations
from pathlib import Path


class CaptionsStep:
    name = 'captions'
    code_version = 1
    needs = ('assemble',)

    def applies(self, p) -> bool:
        return False

    def inputs(self, p) -> dict:
        return {}

    def run(self, p, ctx) -> dict[str, Path]:
        return {}


STEP = CaptionsStep()
