"""The reference picture (design 10.5, 12.3): the stamped lineup (clip3 lineup.py port), its content cache, faces,
and which characters each reference mode puts in."""
import os
import tempfile
from pathlib import Path
TEMP = Path(__file__).resolve().parents[1] / '.engine-tests' / 'director-tests'
TEMP.mkdir(parents=True, exist_ok=True)
if 'QWEN_TEST_DATA_DIR' not in os.environ:      # one data folder for every director test module, removed at exit
    _data = tempfile.TemporaryDirectory(prefix='data-', dir=TEMP)
    os.environ['QWEN_TEST_DATA_DIR'] = _data.name
os.environ['QWEN_DATA_DIR'] = os.environ['QWEN_TEST_DATA_DIR']
import shutil
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from backend.director.render import files, lineup
from backend.director.schemas import Cast, Options, ScriptPart
from tests.director_fakes import write_json, write_render_project


def design(path, color, background=(255, 255, 255), size=(400, 600)):
    """A drawn figure on a flat background, with an enclosed white eye that must stay white."""
    a = np.full((size[1], size[0], 3), background, np.uint8)
    a[100:560, 120:280] = color
    a[150:180, 180:220] = (255, 255, 255)
    Image.fromarray(a).save(path)
    return Path(path)


class LineupTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=TEMP)
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_designs_are_trimmed_scaled_bottom_aligned_and_stamped(self):
        kai, tal = design(self.root / 'kai.png', (200, 90, 20)), design(self.root / 'tal.png', (20, 90, 200))
        out = lineup.lineup([lineup.CastRef(kai), lineup.CastRef(tal)], [1000, 500], ['1  KAI', '2  TAL'],
                            folder=self.root / 'refs')
        self.assertRegex(out.name, r'^lineup_[0-9a-f]{12}\.png$')
        a = np.asarray(Image.open(out).convert('RGB'))
        self.assertEqual(a.shape[0], 1000 + 2 * 60 + 150)
        self.assertEqual(tuple(a[5, 5]), (250, 250, 250))
        floor = 150 + (1000 + 2 * 60) - 60 - 1                       # the last row of every picture
        rows = np.where((np.abs(a.astype(int) - (20, 90, 200)).sum(-1) < 30).any(1))[0]
        self.assertLessEqual(abs(rows.max() - (floor - 8 * 500 / 476)), 1.5)    # trimmed with 8 px, scaled to 500
        red = (np.abs(a.astype(int) - (220, 30, 60)).sum(-1) < 10)
        self.assertGreater(red[:150].sum() + red[:700].sum(), 1000)  # the stamps
        self.assertTrue((a == 255).all(-1).any())                    # the enclosed white eye stays white

    def test_cache_is_by_content_not_by_name(self):
        kai = design(self.root / 'kai.png', (200, 90, 20))
        copy = self.root / 'renamed.png'
        shutil.copyfile(kai, copy)
        first = lineup.lineup([lineup.CastRef(kai)], [1000], ['1  KAI'], folder=self.root)
        mtime = first.stat().st_mtime_ns
        self.assertEqual(lineup.lineup([lineup.CastRef(copy)], [1000], ['1  KAI'], folder=self.root), first)
        self.assertEqual(first.stat().st_mtime_ns, mtime)
        self.assertNotEqual(lineup.lineup([lineup.CastRef(kai)], [900], ['1  KAI'], folder=self.root), first)
        design(kai, (10, 200, 10))
        self.assertNotEqual(lineup.lineup([lineup.CastRef(kai)], [1000], ['1  KAI'], folder=self.root), first)

    def test_a_real_photo_is_never_trimmed_and_a_logo_goes_on_top(self):
        photo = design(self.root / 'photo.png', (200, 90, 20), background=(10, 200, 10))
        logo = design(self.root / 'logo.png', (250, 220, 0), size=(600, 200))
        out = lineup.lineup([lineup.CastRef(photo, real_photo=True)], [600], ['1  DANA'], logo=logo,
                            folder=self.root)
        a = np.asarray(Image.open(out).convert('RGB'))
        self.assertTrue((np.abs(a.astype(int) - (10, 200, 10)).sum(-1) < 30).any())    # its background is kept
        self.assertGreater(a.shape[0], 600 + 2 * 60 + 150)

    def test_a_design_on_a_textured_backdrop_keeps_the_backdrop_whole(self):
        rng = np.random.default_rng(1)
        a = rng.integers(10, 90, (600, 400, 3)).astype(np.uint8)     # a mottled studio backdrop
        a[100:560, 120:280] = (200, 90, 20)
        Image.fromarray(a).save(self.root / 'studio.png')
        out = lineup.lineup([lineup.CastRef(self.root / 'studio.png')], [600], ['1  KAI'], folder=self.root)
        sheet = np.asarray(Image.open(out).convert('RGB')).astype(int)
        y0, x0 = 150 + 60, (sheet.shape[1] - 400) // 2
        picture = sheet[y0:y0 + 600, x0:x0 + 400]
        self.assertFalse((np.abs(picture - 250).sum(-1) < 10).any())  # no off-white blotches in the picture

    def test_faces_are_one_picture_per_reference_at_1024(self):
        photo = design(self.root / 'photo.png', (200, 90, 20), size=(512, 768))
        [face] = lineup.faces([lineup.CastRef(photo, real_photo=True)], folder=self.root)
        with Image.open(face) as picture:
            self.assertEqual(max(picture.size), 1024)
        self.assertEqual(lineup.faces([lineup.CastRef(photo, real_photo=True)], folder=self.root), [face])


class PartReferenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=TEMP)
        self.root = Path(self.folder.name)
        self.p = write_render_project(self.root / 'project', [{'keep': 52}])
        self.images = {f'{c * 32}.png': design(self.root / f'{c}.png', color)
                       for c, color in (('a', (200, 90, 20)), ('b', (20, 90, 200)), ('c', (90, 200, 20)))}
        patcher = patch.object(lineup, '_image', lambda image_id: self.images[image_id])
        patcher.start()
        self.addCleanup(patcher.stop)
        inp = files.read(self.p, 'input.json')
        inp['references'] = [{'image_id': 'c' * 32 + '.png', 'name': 'Dana', 'label': 'woman'}]
        write_json(self.p.root / 'input.json', inp)
        self.cast = Cast.model_validate({'characters': [
            {'id': 'C1', 'name': 'Kai', 'kind': 'cartoon', 'gender': 'male',
             'reference': {'image_ids': ['a' * 32 + '.png'], 'stamp': 1}},
            {'id': 'C2', 'name': 'Tal', 'kind': 'cartoon', 'gender': 'male',
             'reference': {'image_ids': ['b' * 32 + '.png'], 'stamp': 2}},
            {'id': 'C3', 'name': 'Dana', 'kind': 'real_person', 'gender': 'female',
             'reference': {'image_ids': ['c' * 32 + '.png'], 'person_id': '3f9c0a1b2c3d'}},
            {'id': 'C4', 'name': 'Waiter', 'kind': 'invented'}]})

    def tearDown(self):
        self.folder.cleanup()

    def part(self, cast, prompt='Shot 1: {C2} waves.', mode=None):
        return ScriptPart.model_validate({'index': 0, 'cast': cast, 'writer_prompt': prompt,
                                          'reference': {'mode': mode} if mode else None})

    def test_leads_lineup_holds_every_stamped_lead(self):
        ref = lineup.part_reference(self.p, self.part(['C2', 'C4']), self.cast, Options())
        self.assertEqual((ref.mode, ref.image_labels, len(ref.files)), ('leads_lineup', ['characters'], 1))
        self.assertTrue(ref.files[0].startswith('refs/lineup_'))
        both = lineup.lineup([lineup.CastRef(self.images['a' * 32 + '.png']), lineup.CastRef(self.images['b' * 32 + '.png'])],
                             [1000, 1000], ['1  KAI', '2  TAL'], folder=self.p.root / 'refs')
        self.assertEqual(ref.files[0], f'refs/{both.name}')

    def test_part_cast_lineup_is_the_parts_cast_in_order(self):
        ref = lineup.part_reference(self.p, self.part(['C2', 'C1'], mode='part_cast_lineup'), self.cast, Options())
        mine = lineup.lineup([lineup.CastRef(self.images['b' * 32 + '.png']), lineup.CastRef(self.images['a' * 32 + '.png'])],
                             [1000, 1000], ['1  TAL', '2  KAI'], folder=self.p.root / 'refs')
        self.assertEqual(ref.files, [f'refs/{mine.name}'])

    def test_auto_uses_separate_faces_for_a_real_person_in_order_of_first_mention(self):
        part = self.part(['C3', 'C1'], prompt='Shot 1: {C1} sits. Cut to shot 2: {C3} smiles at {C1}.')
        self.assertEqual(lineup.mode_for(part, self.cast, Options()), 'separate')
        ref = lineup.part_reference(self.p, part, self.cast, Options())
        self.assertEqual((ref.mode, ref.image_labels, len(ref.files)), ('separate', ['man', 'woman'], 2))
        self.assertTrue(all(f.startswith('refs/face_') for f in ref.files))
        self.assertEqual(lineup.mode_for(self.part(['C1']), self.cast, Options()), 'leads_lineup')
        self.assertEqual(lineup.mode_for(self.part(['C1']), self.cast, Options(reference_mode='separate')), 'separate')


if __name__ == '__main__':
    unittest.main()
