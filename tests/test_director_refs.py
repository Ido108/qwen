import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from backend import people as people_store
from backend.director.analysis import refs
from backend.director.steps.refs_analysis import STEP as REFS
from tests.director_fakes import FakeLlm
from tests.fixtures.director.wp2.helpers import make_ctx, make_project, read


def unit(*values):
    v = np.asarray(values, dtype=float)
    return (v / np.linalg.norm(v)).tolist()


def description(index, adult=True, kind='real_photo'):
    return {'index': index, 'kind': kind, 'look': f'person {index}', 'wardrobe': 'a blue shirt', 'show': None,
            'adult': adult, 'adult_reason': 'grown face' if adult else 'child face', 'count': 1}


class MatchTests(unittest.TestCase):
    def test_threshold_and_margin(self):
        people = {'p1': ('Dana', [unit(1, 0, 0)]), 'p2': ('Avi', [unit(0, 1, 0), unit(0.2, 1, 0)])}
        self.assertEqual(refs.match(unit(1, 0.1, 0), people)['person_id'], 'p1')
        self.assertEqual(refs.match(unit(1, 0.1, 0), people)['name'], 'Dana')
        self.assertIsNone(refs.match(unit(0.3, 0, 1), people))                 # under 0.363
        self.assertEqual(refs.match(unit(1, 1, 0), people)['person_id'], 'p2')  # the best photo of a person counts
        self.assertIsNone(refs.match(unit(1, 1, 0), {**people, 'p2': ('Avi', [unit(0, 1, 0)])}))  # two people too close
        self.assertEqual(refs.match(unit(0.37, 0, 0.93), {'p1': people['p1']})['person_id'], 'p1')
        self.assertIsNone(refs.match(None, people))
        self.assertIsNone(refs.match(unit(1, 0, 0), {}))


class RefsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = {}
        for name, color in (('a.png', 'red'), ('b.png', 'green'), ('c.png', 'blue'), ('p1.png', 'white')):
            path = self.root / name
            Image.new('RGB', (2000, 1000), color).save(path)
            self.images[name] = path
        self.people = [{'id': 'p1', 'name': 'Dana', 'image_ids': ['p1.png']}]
        self.vectors = {'a.png': unit(1, 0.05, 0), 'b.png': unit(0, 0, 1), 'p1.png': unit(1, 0, 0)}
        self.embedded = []

        def embedding(path):
            self.embedded.append(Path(path).name)
            return self.vectors.get(Path(path).name)

        def faces(path):
            count = 0 if Path(path).name == 'c.png' else 1
            return {'width': 2000, 'height': 1000,
                    'faces': [{'box': [100, 50, 300, 400], 'gender': 'female', 'gender_score': 0.93}] * count}

        self.patches = [patch.object(refs, 'resolve_image', lambda image_id: self.images[image_id]),
                        patch.object(refs, 'embedding', embedding), patch.object(refs, 'faces', faces),
                        patch.object(refs, 'PEOPLE_FACES', self.root / 'faces.json'),
                        patch.object(people_store, 'load', lambda: self.people)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def references(self):
        return [{'image_id': 'a.png', 'name': '', 'label': 'singer'},
                {'image_id': 'b.png', 'name': 'Avi', 'person_id': 'p1', 'role_hint': 'drummer'},
                {'image_id': 'c.png', 'label': 'the bar'}]

    def test_step_writes_refs_with_matches_and_descriptions(self):
        project = make_project(self.root / 'p', references=self.references(), brief='A band in a bar')
        llm = FakeLlm({'refs_analysis': {'images': [description(1), description(2), description(3, kind='place')]}})
        outputs = REFS.run(project, make_ctx(project, llm=llm))
        self.assertEqual(list(outputs), ['analysis/refs.json'])
        images = read(project, 'analysis/refs.json')['images']
        self.assertEqual([i['image_id'] for i in images], ['a.png', 'b.png', 'c.png'])
        self.assertEqual(images[0]['person_match'], {'person_id': 'p1', 'name': 'Dana', 'cosine': 0.999})
        self.assertEqual(images[1]['person_match'], {'person_id': 'p1', 'name': 'Dana', 'cosine': 1.0})
        self.assertIsNone(images[2]['person_match'])
        self.assertEqual((images[0]['faces'], images[0]['face_boxes'], images[0]['gender']), (1, [[100, 50, 300, 400]], 'female'))
        self.assertEqual((images[2]['faces'], images[2]['kind']), (0, 'place'))
        self.assertEqual(sorted(self.embedded), ['a.png', 'p1.png'])          # b has a person_id, c has no face
        call = llm.calls('refs_analysis')[0]
        self.assertEqual((call['role'], call['attachments']), ('check', ['Image 1', 'Image 2', 'Image 3']))
        self.assertIn('Brief: A band in a bar', call['user'])
        self.assertIn('Image 2: name Avi, label -, role drummer', call['user'])

    def test_a_drawn_character_gets_no_people_match(self):
        project = make_project(self.root / 'drawn', references=self.references())
        llm = FakeLlm({'refs_analysis': {'images': [description(1, kind='drawn_character'), description(2),
                                                    description(3, kind='place')]}})
        REFS.run(project, make_ctx(project, llm=llm))
        images = read(project, 'analysis/refs.json')['images']
        self.assertIsNone(images[0]['person_match'])        # the face scan matched the cartoon face to Dana
        self.assertEqual(images[1]['person_match']['person_id'], 'p1')     # a person chosen on the page stays

    def test_people_embeddings_are_cached_by_image_id(self):
        refs.people_embeddings(self.people)
        refs.people_embeddings(self.people)
        self.assertEqual(self.embedded, ['p1.png'])
        self.assertEqual(json.loads((self.root / 'faces.json').read_text(encoding='utf-8')), {'p1.png': self.vectors['p1.png']})
        self.people.append({'id': 'p2', 'name': 'No face', 'image_ids': ['c.png']})
        self.assertEqual(sorted(refs.people_embeddings(self.people)), ['p1'])
        self.assertIsNone(json.loads((self.root / 'faces.json').read_text(encoding='utf-8'))['c.png'])

    def test_a_minor_stops_the_step(self):
        project = make_project(self.root / 'minor', references=self.references())
        llm = FakeLlm({'refs_analysis': {'images': [description(1), description(2, adult=False), description(3)]}})
        with self.assertRaisesRegex(ValueError, 'Reference picture 2 shows someone who looks under 18'):
            REFS.run(project, make_ctx(project, llm=llm))
        self.assertFalse((project / 'analysis' / 'refs.json').exists())

    def test_no_references_no_call_and_inputs(self):
        project = make_project(self.root / 'none')
        llm = FakeLlm()
        REFS.run(project, make_ctx(project, llm=llm))
        self.assertEqual(llm.requests, [])
        self.assertEqual(read(project, 'analysis/refs.json'), {'images': []})
        self.assertNotIn('people', REFS.inputs(make_project(self.root / 'known', references=[self.references()[1]])))
        before = REFS.inputs(project := make_project(self.root / 'unknown', references=[self.references()[0]]))
        self.people.append({'id': 'p3', 'name': 'New', 'image_ids': []})
        self.assertNotEqual(REFS.inputs(project), before)        # a new person changes the match

    def test_picture_is_a_small_jpeg(self):
        data = refs.picture(self.images['a.png'])
        self.assertEqual(data[:2], b'\xff\xd8')
        import io
        with Image.open(io.BytesIO(data)) as photo:
            self.assertEqual(photo.size, (1024, 512))


if __name__ == '__main__':
    unittest.main()
