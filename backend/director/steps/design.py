"""design (design 9.6, 12.4): drawn or invented characters who speak or sing and have no picture get Qwen-Image
character sheets (4 seeds each). With create_characters every on-screen character gets designs in one style, and a
character with a picture is redrawn from it (an edit job that keeps the person). With stop_after `never` the vision LLM
picks one design per character; otherwise the project waits at design_pick and Ido's pick becomes the character's
reference picture (a cast edit)."""
from __future__ import annotations
import re
import time
from pathlib import Path
from ...llm.api import Attachment
from ..plan import briefs, store
from ..plan.stepkit import CARTOON, REAL_STYLE, REALISTIC, PlanStep, call, ending_of, playbook_of

SEEDS = 4
POLL_SECONDS = 5
NEGATIVE = 'photo, realistic, 3d render, child, teenager, boy, girl, nudity, text, watermark, logo'
THREE_D = re.compile(r'\b(3d|3-d|cgi|render\w*)\b', re.I)
MIME = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp'}


def negative_for(style: str) -> str:
    """NEGATIVE without the words the style asks for: no 'photo, realistic' for a realistic style, no '3d render' for
    a 3D one."""
    drop = ({'photo', 'realistic'} if REAL_STYLE.search(style) else set()) | ({'3d render'} if THREE_D.search(style)
                                                                               else set())
    return ', '.join(w for w in NEGATIVE.split(', ') if w not in drop)


def photo_of(character) -> str | None:
    """The given picture of a character (an upload or a People photo), not a design."""
    return next((i for i in character.reference.image_ids if not i.startswith('design:')), None)


def candidates(p) -> list:
    """On-screen cartoon or invented characters with a voice and no reference, when the piece is not realistic. With
    create_characters: every on-screen character, with the picture it was given, except one whose picture Ido picked in
    the cast table (that picture is the reference as it is)."""
    if store.input_of(p).options.create_characters:
        cast = store.cast_of(p, picks=False)
        by_hand = {cid for cid, e in store.edits_of(p).cast.items() if 'image_ids' in e.model_fields_set and e.image_ids}
        return [c for c in cast.characters if c.on_screen and c.id not in by_hand] if cast else []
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


def redraw_prompt(character, style: str) -> str:
    return (f'Redraw the person from @Image1 as a character in this style: {style} Keep who they are: the same face '
            f'shape, hair, skin tone, age, body type, glasses, beard, marks and typical clothing. {character.name}. '
            'Full body, front view, standing pose, plain white background. Clearly an adult, one character only, '
            'no text.')


def image_path(ctx, job: dict) -> Path | None:
    for value in (job.get('output_path'), *((i.get('path') for i in job.get('images') or []))):
        if value and Path(value).is_file():
            return Path(value)
    if job.get('kind') == 'image':
        # The job API leaves out output_path; the saved status.json has it.
        from ...common import resolve_image
        try:
            return resolve_image(f'job-{job["id"]}.png')
        except ValueError:
            pass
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
        style = self.style(p)
        create = data.options.create_characters
        designs = store.load(p, 'plan/designs.json') or {'characters': {}}
        for character in candidates(p):
            entry = designs['characters'].setdefault(character.id, {'jobs': [], 'picked': None, 'why': ''})
            if entry['jobs']:
                continue
            photo = photo_of(character) if create else None
            for seed in range(SEEDS):
                entry['jobs'].append(ctx.jobs.submit_image({
                    'prompt': redraw_prompt(character, style) if photo else sheet_prompt(character, style),
                    **({'images': [photo], 'image_labels': ['person']} if photo else {}),
                    'negative_prompt': negative_for(style), 'custom_size': True,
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

    @staticmethod
    def style(p) -> str:
        options = store.input_of(p).options
        if options.create_characters and options.character_style.strip():
            return options.character_style.strip().rstrip('.') + '.'
        return ('Late-1990s Japanese TV anime series look, thin clean outlines, flat colors.'
                if ending_of(p) != CARTOON else 'Hand-drawn 2D cartoon look, clean outlines, flat colors.')

    def pick(self, p, ctx, designs: dict, states: dict) -> None:
        pb = playbook_of(p)
        create = store.input_of(p).options.create_characters
        cast = {c.id: c for c in store.cast_of(p, picks=not create).characters}
        wanted = {c.id for c in candidates(p)}
        for cid, entry in ((cid, e) for cid, e in designs['characters'].items() if cid in wanted):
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
            photo = photo_of(cast[cid]) if create else None
            if create:
                facts['style'] = self.style(p)
            if photo:
                from ...common import resolve_image
                source = resolve_image(photo)
                facts['photo'] = f'the picture named "photo" is {cast[cid].name}, the person the designs are made from'
                attachments.append(Attachment('image', MIME.get(source.suffix.lower(), 'image/png'),
                                              source.read_bytes(), 'photo'))
            answer = call(ctx, 'check', self.name, lambda level: briefs.design_pick(pb, facts), 'design',
                          attachments=attachments)
            choice = next((c for c in answer['picks'] if c['character'] == cid), None)
            number = choice['choice'] if choice and 1 <= choice['choice'] <= len(ready) else 1
            entry['picked'] = {'job_id': ready[number - 1][0], 'path': str(ready[number - 1][1])}
            entry['why'] = choice['why'] if choice else ''


STEP = DesignStep()
