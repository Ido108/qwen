"""Render time (design 12.6): priors, the learned EMA, the plan estimate."""
import os
import tempfile
from pathlib import Path
TEMP = Path(__file__).resolve().parents[1] / '.engine-tests' / 'director-tests'
TEMP.mkdir(parents=True, exist_ok=True)
if 'QWEN_TEST_DATA_DIR' not in os.environ:      # one data folder for every director test module, removed at exit
    _data = tempfile.TemporaryDirectory(prefix='data-', dir=TEMP)
    os.environ['QWEN_TEST_DATA_DIR'] = _data.name
os.environ['QWEN_DATA_DIR'] = os.environ['QWEN_TEST_DATA_DIR']
import json
import unittest
from backend.director.render import estimate
from backend.director.schemas import Grid, Options
from tests.director_fakes import FIXTURES


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=TEMP)
        self.file = Path(self.folder.name) / '.speed.json'

    def tearDown(self):
        self.folder.cleanup()

    def test_priors_scale_by_pixels(self):
        spf = lambda *args: estimate.seconds_per_frame(*args, file=self.file)
        self.assertAlmostEqual(spf('h3-ref-singularity-v2-int8', None, 1344, 768), 1.7)
        self.assertAlmostEqual(spf('h3-ref-singularity-v2-int8', 'turbo', 1344, 768), 0.7)
        self.assertAlmostEqual(spf('h3-ref-turbo-int8', None, 1344, 768), 0.7)
        self.assertAlmostEqual(spf('h3-ref-singularity-v2-int8', None, 672, 384), 0.425)

    def test_learn_is_an_ema_from_worker_start_to_finish(self):
        take = {'frames': 158, 'payload': {'model_id': 'h3-ref-singularity-v2-int8', 'quality': None,
                                           'width': 1344, 'height': 768}}
        self.assertAlmostEqual(estimate.learn(take, {'started_at': 100, 'finished_at': 400}, self.file), 1.8987, 4)
        second = estimate.learn(take, {'started_at': 100, 'finished_at': 300}, self.file)
        self.assertAlmostEqual(second, round(0.7 * 1.8987 + 0.3 * 200 / 158, 4), 4)
        data = json.loads(self.file.read_text())
        self.assertEqual(data['h3-ref-singularity-v2-int8|default|1344x768']['n'], 2)
        self.assertIsNone(estimate.learn(take, {'started_at': None, 'finished_at': 300}, self.file))
        self.assertEqual(estimate.seconds_per_frame('h3-ref-singularity-v2-int8', None, 1344, 768, self.file), second)

    def test_the_clip3_plan_is_about_three_hours(self):
        grid = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))['grid']
        parts = [{**{k: g[k] for k in ('index', 'start', 'end', 'first_frame', 'keep', 'render')},
                  'kind': 'sung' if g['singing'] else 'instrumental'} for g in grid]
        result = estimate.estimate(Grid.model_validate({'parts': parts}), Options(), self.file)
        self.assertEqual(result, {'render_frames': 6213, 'gpu_seconds': round(6213 * 1.7)})


if __name__ == '__main__':
    unittest.main()
