"""Cuts, join planning and assembly (design 14, 18.2): clip3 decisions reproduced, exact frame counts, the sound."""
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
from backend.director.render import assemble, cuts, files, joins
from backend.director.render import ffmpeg as ff
from backend.director.schemas import Joins
from tests.director_fakes import FIXTURES, synthetic_video, write_render_project


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


def chosen_take(p, index, path, cut_list, n):
    """A finished, checked, chosen take for one part (what render and qa leave in takes.json)."""
    data = files.takes(p)
    data[str(index)] = [{'take': 1, 'status': 'succeeded', 'job_id': 'f' * 32, 'kind': 'multi-reference',
                         'endpoint': '/api/multi-reference/generate', 'payload': {'model_id': 'm'}, 'seed': 1,
                         'video_path': str(path), 'frames': n, 'chosen': True,
                         'checks': {'cuts': cut_list, 'n': n}, 'qa': {'verdict': 'ok', 'problems': []}}]
    files.save_takes(p, data)


class Clip3JoinTests(unittest.TestCase):
    def test_the_56_clip3_join_decisions_are_reproduced_from_their_cut_lists(self):
        data = load('clip3_timing.json')
        lipsync = {12}       # clip3 hard-coded i == 12, the only lip-sync part of the final cut
        for key, want in data['joins'].items():
            got = joins.plan_join(want['cuts'], want['n'], want['keep'], int(key) in lipsync)
            self.assertEqual({k: got[k] for k in ('a', 'b', 'hold', 'rate', 'v')},
                             {k: want[k] for k in ('a', 'b', 'hold', 'rate', 'v')}, key)
        self.assertEqual(sum(j['keep'] for j in data['joins'].values()), 5453)

    def test_head_sliver_tail_sliver_and_lipsync_hold(self):
        head = joins.plan_join([6, 50, 100], 158, 138)
        self.assertEqual(head['a'], 6)
        self.assertEqual(head['b'], 158)
        tail = joins.plan_join([40, 80, 150], 158, 138)
        self.assertEqual(tail['b'], 150)                       # ending on the model cut, not inside a 8-frame shot
        sliver = joins.plan_join([40, 133], 141, 138)
        self.assertEqual((sliver['b'], sliver['rate']), (133, 0.964))   # the 8-frame last shot is dropped
        held = joins.plan_join([4, 40, 132], 158, 138, lipsync=True)
        self.assertEqual((held['a'], held['b'], held['hold'], held['rate']), (0, 132, True, 1.0))
        timed = joins.plan_join([40, 100], 158, 138, lipsync=True)
        self.assertEqual((timed['b'], timed['hold']), (138, False))
        no_end = joins.plan_join([], 73, 50)
        self.assertEqual((no_end['clean'], no_end['b']), (False, 50))


class CutTests(unittest.TestCase):
    def test_synthetic_cuts_are_found_exactly(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            video = synthetic_video(Path(folder) / 'v.mp4', 158, 256, 256, [40, 79, 119])
            found, n = cuts.cuts(video)
            self.assertEqual((found, n), ([40, 79, 119], 158))
            self.assertEqual(ff.frame_count(video), 158)

    def test_tail_cut_in_the_last_frames(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            video = synthetic_video(Path(folder) / 'v.mp4', 90, 256, 256, [40, 84])
            self.assertIn(84, cuts.tail_cuts(video))


class AssembleTests(unittest.TestCase):
    def make(self, folder, parts, lipsync=()):
        p = write_render_project(Path(folder), [{'keep': keep, 'shots': 2, 'lipsync': 'C1' if i in lipsync else None}
                                                for i, (keep, _) in enumerate(parts)])
        grid = files.grid(p)
        for part, (keep, cut_list) in zip(grid.parts, parts):
            video = synthetic_video(p.root / f'v{part.index}.mp4', part.render, 256, 256, cut_list)
            chosen_take(p, part.index, video, cut_list, part.render)
        return p

    def test_film_has_sum_of_keep_frames_and_the_master_sound(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            # part 0: cut near keep; part 1: head sliver; part 2: lip sync with a short last shot (held)
            p = self.make(folder, [(69, [36, 66]), (92, [6, 50]), (138, [60, 132])], lipsync={2})
            film = assemble.assemble(p)
            total = 69 + 92 + 138
            self.assertEqual(ff.frame_count(film), total)
            info = ff.probe(film)
            self.assertLessEqual(abs(info['audio_seconds'] - total / 24), 0.05)
            planned = Joins.model_validate(files.read(p, files.JOINS)).root
            self.assertEqual(planned['1'].a, 6)
            self.assertTrue(planned['2'].hold)
            self.assertEqual((planned['0'].take, planned['0'].b), (1, 66))
            clips = sorted((p.root / 'joined').glob('sec_*.mp4'))
            self.assertEqual(len(clips), 3)
            again = assemble.assemble(p)
            self.assertEqual(sorted((p.root / 'joined').glob('sec_*.mp4')), clips)     # cached by path, a, b, keep
            self.assertEqual(ff.frame_count(again), total)

    def test_missing_part_fails_the_film_and_is_black_in_the_preview(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            p = self.make(folder, [(69, [36]), (69, [36])])
            data = files.takes(p)
            del data['1']
            files.save_takes(p, data)
            with self.assertRaisesRegex(RuntimeError, 'Part 2 has no finished take'):
                assemble.assemble(p)
            preview = assemble.assemble(p, partial=True)
            self.assertEqual(preview.name, 'preview.mp4')
            self.assertEqual(ff.frame_count(preview), 138)
            self.assertIsNone(files.read(p, files.JOINS))           # the preview never writes joins.json
            self.assertEqual(assemble.assemble(p, partial=True).stat().st_mtime, preview.stat().st_mtime)

    def test_a_join_is_planned_again_when_keep_changes(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            p = self.make(folder, [(69, [36])])
            first = assemble.plan_joins(p, write=True)['0']
            grid = files.read(p, 'plan/grid.json')
            grid['parts'][0].update(keep=66, end=2.75)
            files.write(p, 'plan/grid.json', grid)
            second = assemble.plan_joins(p, write=True)['0']
            self.assertEqual((first['keep'], second['keep']), (69, 66))

    def test_model_voice_uses_each_parts_own_sound(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            p = write_render_project(Path(folder), [{'keep': 69}, {'keep': 52}], options={'voice_mode': 'model'},
                                     audio=False)
            for part in files.grid(p).parts:
                video = synthetic_video(p.root / f'v{part.index}.mp4', part.render, 256, 256, [30])
                chosen_take(p, part.index, video, [30], part.render)
            film = assemble.assemble(p)
            self.assertEqual(ff.frame_count(film), 121)
            self.assertLessEqual(abs(ff.probe(film)['audio_seconds'] - 121 / 24), 0.05)


if __name__ == '__main__':
    unittest.main()
