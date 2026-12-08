"""render: submit every part that needs a take, all at once, and wait until no take is open (design 12.5).
Its unit is the part: takes are appended, never discarded; a resumed run adopts open takes and submits nothing twice.
Output: renders/render.json, a snapshot of the newest take of each part (takes.json is the shared append-only log)."""
from __future__ import annotations
from pathlib import Path
from ..render import files, submit, wait
from .base import sha256_file


def file_hashes(p, *rels: str) -> dict:
    return {rel: sha256_file(files.path(p, rel)) if files.path(p, rel).is_file() else None for rel in rels}


def snapshot(p, rel: str) -> dict[str, Path]:
    data = {key: {'take': history[-1]['take'], 'status': history[-1]['status']}
            for key, history in sorted(files.takes(p).items()) if history}
    return {rel: files.write(p, rel, data)}


def render_again(p, ctx) -> None:
    """Ido's Render again (POST .../rerender) waits in the orchestrator state of the project; each request becomes
    one new take. A request is dropped only after its take was submitted."""
    if not hasattr(p, 'update_state'):
        return
    for key, asked in sorted((p.state().get('rerender') or {}).items(), key=lambda item: int(item[0])):
        if ctx.cancelled():
            return
        submit.rerender(p, ctx, int(key), (asked or {}).get('reason'))
        p.update_state(lambda s: {**s, 'rerender': {k: v for k, v in (s.get('rerender') or {}).items() if k != key}})


class RenderStep:
    name = 'render'
    code_version = 1
    needs = ('compose',)

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        o = files.options(p)
        return {**file_hashes(p, 'plan/script.json', 'plan/grid.json', 'plan/cast.json', 'plan/edits.json'),
                'options': [o.width, o.height, o.ref_model, o.t2v_model, o.quality, o.steps, o.reference_mode,
                            o.voice_mode, files.seed_base(p)] + ([o.technique, o.image_model] if o.technique == 'keyframe' else [])}

    def run(self, p, ctx) -> dict[str, Path]:
        wait.poll_once(p, ctx)          # adopt cut-off submissions and see Ido's cancels before deciding
        render_again(p, ctx)
        submit.submit_wave(p, ctx)
        if ctx.cancelled():
            raise InterruptedError('Stopped before every part was submitted.')
        wait.wait_all(p, ctx)
        return snapshot(p, 'renders/render.json')


STEP = RenderStep()
