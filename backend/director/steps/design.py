"""design (design 9.6, 12.4): drawn or invented characters who speak or sing and have no picture get Qwen-Image
character sheets (4 seeds each). With stop_after `never` the vision LLM picks one design per character; otherwise the
project waits at design_pick and Ido's pick becomes the character's reference picture (a cast edit)."""
from __future__ import annotations
import time
from pathlib import Path
from ...llm.api import Attachment
from ..plan import briefs, store
from ..plan.stepkit import CARTOON, REALISTIC, PlanStep, call, ending_of, playbook_of

SEEDS = 4
POLL_SECONDS = 5
NEGATIVE = 'photo, realistic, 3d render, child, teenager, boy, girl, nudity, text, watermark, logo'


def candidates(p) -> list:
    """On-screen cartoon or invented characters with a voice and no reference, when the piece is not realistic."""
    cast = store.cast_of(p)
    if cast is None or ending_of(p) == REALISTIC:
        return []
    voiced = set(cast.speaker_map.values())
    return [c for c in cast.characters if c.on_screen and c.kind in ('cartoon', 'invented') and c.id in voiced
            and not [i for i in c.reference.image_ids if not i.startswith('design:')] and not c.reference.person_id]


def sheet_prompt(character, style: str) -> str:
    look = ', '.join(b for b in (character.age, character.look, ', '.join(character.identity_marks),
                                  character.wardrobe) if b)
    return (f'Official character design sheet, full body, front view, standing pose, plain white background. {style} '
            f'{character.name}: {look}. Clearly an adult, one character only, no text.')


def image_path(ctx, job: dict) -> Path | None:
    for value in (job.get('output_path'), *((i.get('path') for i in job.get('images') or []))):
        if value and Path(value).is_file():
            return Path(value)
    path = ctx.jobs.video_path(job)
    return path if path and Path(path).is_file() else None


class DesignStep(PlanStep):
    name = 'design'
    needs = ('cast', 'voice_cast')
    reads = ('input.json', 'plan/cast.json', 'plan/edits.json', 'analysis/refs.json', 'analysis/classify.json')

    def applies(self, p) -> bool:
        return bool(candidates(p))

    def run(self, p, ctx):
        data = store.input_of(p)
        style = ('Late-1990s Japanese TV anime series look, thin clean outlines, flat colors.'
                 if ending_of(p) != CARTOON else 'Hand-drawn 2D cartoon look, clean outlines, flat colors.')
        designs = store.load(p, 'plan/designs.json') or {'characters': {}}
        for character in candidates(p):
            entry = designs['characters'].setdefault(character.id, {'jobs': [], 'picked': None, 'why': ''})
            if entry['jobs']:
                continue
            for seed in range(SEEDS):
                entry['jobs'].append(ctx.jobs.submit_image({
                    'prompt': sheet_prompt(character, style), 'negative_prompt': NEGATIVE, 'custom_size': True,
                    'auto_resolution': 1024, 'width': 1024, 'height': 1536, 'randomize_seed': False,
                    'seed': (data.options.seed_base or 20260000) + int(character.id[1:]) * 100 + seed}))
            store.save(p, 'plan/designs.json', designs)
        sleep = getattr(ctx, 'sleep', time.sleep)
        while True:
            states = {job_id: ctx.jobs.job(job_id) for e in designs['characters'].values() for job_id in e['jobs']}
            if all(job['status'] in ('succeeded', 'failed', 'cancelled') for job in states.values()):
                break
            if ctx.cancelled():
                raise InterruptedError('The design step stopped.')
            sleep(POLL_SECONDS)
        if data.options.stop_after == 'never':
            self.pick(p, ctx, designs, states)
        return {'plan/designs.json': store.save(p, 'plan/designs.json', designs)}

    def pick(self, p, ctx, designs: dict, states: dict) -> None:
        pb = playbook_of(p)
        cast = {c.id: c for c in store.cast_of(p).characters}
        for cid, entry in designs['characters'].items():
            ready = [(job_id, image_path(ctx, states[job_id])) for job_id in entry['jobs']
                     if states[job_id]['status'] == 'succeeded']
            ready = [(job_id, path) for job_id, path in ready if path]
            if not ready:
                continue
            facts = {'brief': store.input_of(p).brief, 'characters': [{'id': cid, 'name': cast[cid].name,
                                                                       'look': cast[cid].look}],
                     'designs': [{'number': n + 1, 'character': cid} for n in range(len(ready))]}
            attachments = [Attachment('image', 'image/png', path.read_bytes(), f'design {n + 1}')
                           for n, (_, path) in enumerate(ready)]
            answer = call(ctx, 'check', self.name, lambda level: briefs.design_pick(pb, facts), 'design',
                          attachments=attachments)
            choice = next((c for c in answer['picks'] if c['character'] == cid), None)
            number = choice['choice'] if choice and 1 <= choice['choice'] <= len(ready) else 1
            entry['picked'] = {'job_id': ready[number - 1][0], 'path': str(ready[number - 1][1])}
            entry['why'] = choice['why'] if choice else ''


STEP = DesignStep()
