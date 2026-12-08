"""Create characters: every on-screen character is first drawn in one style; a character with a picture is redrawn from
it (an edit job that keeps the person). FakeLlm, FakeJobApi, CPU only."""
import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

SCRATCH = Path(__file__).resolve().parents[3] / '.engine-tests' / 'director-wp3'
os.environ.setdefault('QWEN_DATA_DIR', str(SCRATCH / 'data'))

from backend import common
from backend.director.plan import parts, store
from backend.director.plan.stepkit import ANIME, REALISTIC, ending_of
from backend.director.render import lineup
from backend.director.schemas import Cast, CastEdit, Edits, Input
from backend.director.steps import design
from backend.director.steps.base import Ctx
from tests.director_fakes import FakeLlm
from tests.test_director_plan_steps import DesignJobs

IDENTITY = ('face shape', 'hair', 'skin tone', 'age', 'body type', 'glasses', 'beard', 'marks', 'typical clothing')
CAST = {'characters': [
    {'id': 'C1', 'name': 'Ido', 'kind': 'real_person', 'gender': 'male', 'look': 'short dark hair',
     'reference': {'image_ids': ['@photo'], 'person_id': 'p1', 'stamp': 1}},
    {'id': 'C2', 'name': 'Tal', 'kind': 'invented', 'gender': 'female', 'look': 'curly black hair'}],
    'speaker_map': {}}


def picks(step, index, request):
    data = json.loads(request['user'].split('DATA:\n', 1)[1])
    return {'picks': [{'character': c['id'], 'choice': 3, 'why': 'on style and like the photo'}
                      for c in data['characters']]}


class CreateCharactersTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='chars-', dir=SCRATCH))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.p = SimpleNamespace(root=self.root)
        (self.root / 'jobs').mkdir()
        self.jobs = DesignJobs(self.root / 'jobs')
        self.photo = f'{uuid.uuid4().hex}.png'
        common.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        (common.UPLOADS_DIR / self.photo).write_bytes(b'\x89PNG\r\n\x1a\nphoto')
        self.addCleanup((common.UPLOADS_DIR / self.photo).unlink, True)
        store.save(self.p, 'plan/cast.json', Cast.model_validate(json.loads(json.dumps(CAST).replace('@photo',
                                                                                                   self.photo))))

    def project(self, **options):
        store.save(self.p, 'input.json', Input(
            id='d20261207-120000-abcdef', created_at=0.0, title='test', brief='a night out', audio={'upload_id': 'u1'},
            references=[{'image_id': self.photo, 'name': 'Ido', 'person_id': 'p1'}], format='music_clip',
            options=options))

    def run_design(self, **options):
        self.project(**options)
        self.llm = FakeLlm(handler=picks)
        ctx = Ctx(llm=self.llm, jobs=self.jobs, log=lambda event: None, clock=lambda: 1.0)
        ctx.sleep = lambda seconds: self.jobs.tick()
        self.assertTrue(design.STEP.applies(self.p))
        design.STEP.run(self.p, ctx)
        return store.load(self.p, 'plan/designs.json')

    def requests(self, designs, cid):
        return [self.jobs.jobs[j]['request'] for j in designs['characters'][cid]['jobs']]

    def test_a_character_with_a_photo_gets_edit_jobs_that_keep_the_person(self):
        designs = self.run_design(create_characters=True, character_style='anime')
        requests = self.requests(designs, 'C1')
        self.assertEqual(len(requests), 4)
        for k, request in enumerate(requests):
            self.assertEqual(request['images'], [self.photo])
            self.assertEqual(request['image_labels'], ['person'])
            self.assertIn('@Image1', request['prompt'])
            self.assertIn('anime.', request['prompt'])
            for word in IDENTITY + ('Full body', 'front view', 'standing', 'plain white background',
                                    'one character only', 'Clearly an adult', 'no text'):
                self.assertIn(word, request['prompt'])
            self.assertEqual((request['width'], request['height'], request['custom_size']), (1024, 1536, True))
            self.assertEqual((request['seed'], request['randomize_seed']), (20260000 + 100 + k, False))
            self.assertEqual(request['negative_prompt'], design.NEGATIVE)

    def test_a_character_without_a_picture_gets_the_sheet_in_the_style(self):
        designs = self.run_design(create_characters=True, character_style='claymation')
        requests = self.requests(designs, 'C2')
        self.assertEqual(len(requests), 4)
        for k, request in enumerate(requests):
            self.assertEqual(request['images'], [])
            self.assertTrue(request['prompt'].startswith('Official character design sheet'))
            self.assertIn('claymation. Tal: curly black hair', request['prompt'])
            self.assertEqual(request['seed'], 20260000 + 200 + k)

    def test_the_default_style_follows_the_ending(self):
        designs = self.run_design(create_characters=True)
        for request in self.requests(designs, 'C1') + self.requests(designs, 'C2'):
            self.assertIn('Late-1990s Japanese TV anime series look', request['prompt'])

    def test_the_negative_never_fights_the_style(self):
        always = ('child', 'teenager', 'nudity', 'text', 'watermark', 'logo')
        cases = {'anime': design.NEGATIVE,
                 'photorealistic portrait': '3d render, child, teenager, boy, girl, nudity, text, watermark, logo',
                 '3D cartoon, CGI': 'photo, realistic, child, teenager, boy, girl, nudity, text, watermark, logo',
                 'realistic 3D render': 'child, teenager, boy, girl, nudity, text, watermark, logo'}
        for style, negative in cases.items():
            self.assertEqual(design.negative_for(style), negative, style)
            self.assertTrue(all(word in negative.split(', ') for word in always), style)

    def test_the_pick_sees_the_photo_and_the_style(self):
        self.run_design(create_characters=True, character_style='anime')
        calls = {json.loads(c['user'].split('DATA:\n', 1)[1])['characters'][0]['id']: c for c in self.llm.calls('design')}
        self.assertEqual(calls['C1']['attachments'], ['design 1', 'design 2', 'design 3', 'design 4', 'photo'])
        self.assertIn('looks most like the person in the photo', calls['C1']['system'])
        facts = json.loads(calls['C1']['user'].split('DATA:\n', 1)[1])
        self.assertEqual(facts['style'], 'anime.')
        self.assertIn('photo', facts['photo'])
        self.assertEqual(calls['C2']['attachments'], ['design 1', 'design 2', 'design 3', 'design 4'])
        self.assertNotIn('photo', json.loads(calls['C2']['user'].split('DATA:\n', 1)[1]))

    def test_the_picked_design_becomes_the_reference_and_an_edit_still_wins(self):
        designs = self.run_design(create_characters=True, character_style='anime')
        cast = {c.id: c for c in store.cast_of(self.p).characters}
        c1, c2 = (designs['characters'][c]['jobs'][2] for c in ('C1', 'C2'))
        self.assertEqual(cast['C1'].reference.image_ids, [f'design:{c1}'])
        self.assertIsNone(cast['C1'].reference.person_id)
        self.assertEqual(cast['C1'].kind, 'real_person')      # the content rules for real people still hold
        self.assertEqual((cast['C2'].reference.image_ids, cast['C2'].reference.stamp), ([f'design:{c2}'], 2))
        self.assertEqual(store.cast_of(self.p, picks=False).characters[0].reference.image_ids, [self.photo])
        store.save(self.p, 'plan/edits.json', Edits(cast={'C1': CastEdit(image_ids=['other.png'])}))
        cast = {c.id: c for c in store.cast_of(self.p).characters}
        self.assertEqual(cast['C1'].reference.image_ids, ['other.png'])
        self.assertEqual(cast['C1'].reference.person_id, 'p1')
        self.assertEqual(cast['C1'].reference.stamp, 1)      # a picked picture stays in the numbered lineup
        self.assertEqual([c.id for c in design.candidates(self.p)], ['C2'])   # and is not designed again

    def test_a_design_is_drawn_in_the_render_not_a_real_photo(self):
        designs = self.run_design(create_characters=True, character_style='anime')
        cast = store.cast_of(self.p)
        c1 = cast.characters[0]
        self.assertFalse(lineup._real(c1))
        self.assertEqual(parts.reference_mode(['C1'], cast, 'auto', 'leads_lineup'), 'leads_lineup')
        job_id = designs['characters']['C1']['jobs'][2]
        output = self.root / 'jobs' / f'{job_id}.png'
        output.write_bytes(b'\x89PNG\r\n\x1a\ndesign')
        status = common.JOBS_DIR / job_id / 'status.json'
        status.parent.mkdir(parents=True, exist_ok=True)
        status.write_text(json.dumps({'output_path': str(output)}), encoding='utf-8')
        self.addCleanup(shutil.rmtree, status.parent, True)
        self.assertEqual(lineup._image(f'design:{job_id}'), output)

    def test_the_film_takes_the_style_of_the_characters(self):
        self.project(create_characters=True, character_style='claymation')
        self.assertIn('claymation look like the reference characters', ending_of(self.p))
        self.project(create_characters=True, character_style='anime, soft colors')
        self.assertEqual(ending_of(self.p), ANIME)
        self.project(create_characters=True)
        self.assertEqual(ending_of(self.p), ANIME)
        self.project()
        self.assertEqual(ending_of(self.p), REALISTIC)

    def test_off_keeps_the_given_pictures(self):
        self.project()
        self.assertFalse(design.STEP.applies(self.p))         # a photo character and an unvoiced one: no designs
        store.save(self.p, 'plan/designs.json', {'characters': {'C1': {'jobs': ['a' * 32], 'why': '',
                                                                       'picked': {'job_id': 'a' * 32, 'path': ''}}}})
        c1 = store.cast_of(self.p).characters[0]
        self.assertEqual((c1.reference.image_ids, c1.reference.person_id), ([self.photo], 'p1'))
        self.assertTrue(lineup._real(c1))


if __name__ == '__main__':
    unittest.main()
