"""A face swap of any length runs in parts and is written to one MP4 with its audio."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from backend.common import ReferenceVideoRequest
from backend.long_faceswap import PART_FRAMES, is_long_faceswap, part_plan
from backend.reference_timing import resolve_reference_clip


class PartPlanTests(unittest.TestCase):
    def test_every_part_is_one_124_frame_pass_with_its_overlap(self):
        from backend.long_faceswap import OVERLAP_FRAMES, MIN_LAST_PART
        from backend.reference_shots import grid_length
        for total in (22, 124, 125, 362, 497, 720, 1433, 1705, 86405):
            plan = part_plan(total)
            sizes = [end - start for start, end in plan]
            self.assertEqual(plan[0][0], 0)
            self.assertEqual(plan[-1][1], total)
            self.assertTrue(all(plan[i][1] == plan[i + 1][0] for i in range(len(plan) - 1)))
            reads = [grid_length(size + (OVERLAP_FRAMES if index else 0)) for index, size in enumerate(sizes)]
            # Every part but the last reads exactly one 124-frame pass; a short last part joins the one before it.
            self.assertTrue(all(read == PART_FRAMES for read in reads[:-1]), (total, reads))
            self.assertLessEqual(reads[-1], grid_length(PART_FRAMES + MIN_LAST_PART))
            if len(sizes) > 1:
                self.assertGreaterEqual(sizes[-1], MIN_LAST_PART, 'a short last part joins the part before it')

    def test_only_a_face_swap_longer_than_one_part_runs_in_parts(self):
        self.assertTrue(is_long_faceswap({'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 141}))
        self.assertFalse(is_long_faceswap({'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 124}))
        self.assertTrue(is_long_faceswap({'kind': 'reference-video', 'workflow': 'reference', 'frames': 141}))
        self.assertTrue(is_long_faceswap({'kind': 'reference-video', 'workflow': 'crossview', 'frames': 362}))
        # Camera view with its own guide video, or with Replace subjects first (two passes), keeps one pass.
        self.assertFalse(is_long_faceswap({'kind': 'reference-video', 'workflow': 'crossview', 'frames': 362, 'warp_video': 'w.mp4'}))
        self.assertFalse(is_long_faceswap({'kind': 'reference-video', 'workflow': 'crossview', 'frames': 362, 'replace_subjects_first': True}))

    def test_parts_follow_the_chosen_part_length(self):
        # Parts are as long as part_frames (the Part length slider; the default is the longest pass of the model): 362 frames is one pass.
        swap = {'kind': 'reference-video', 'workflow': 'faceswap', 'part_frames': 362}
        self.assertFalse(is_long_faceswap({**swap, 'frames': 362}))
        self.assertTrue(is_long_faceswap({**swap, 'frames': 363}))
        self.assertEqual([end - start for start, end in part_plan(720, 362)], [362, 357, 1])
        # The short last part joins the one before it only when the joined part still fits one pass.
        self.assertEqual(part_plan(720, 362), [(0, 362), (362, 719), (719, 720)])
        self.assertEqual([end - start for start, end in part_plan(362, 141)], [141, 136, 85])
        self.assertTrue(is_long_faceswap({**swap, 'part_frames': 141, 'frames': 362}))

    def test_by_default_a_selection_the_model_can_make_in_one_pass_still_runs_in_parts(self):
        # 2026-11-19: 362 frames in one pass (the model's limit) did not keep the source: 5 s of it were missing and
        # the last 4.5 s were not in the source. The same job in 3 parts followed the source to 0.08 s.
        swap = {'kind': 'reference-video', 'workflow': 'faceswap'}
        for frames in (141, 243, 362, 957):
            self.assertTrue(is_long_faceswap({**swap, 'frames': frames}), frames)
        self.assertEqual([end - start for start, end in part_plan(362)], [124, 119, 119])
        worker = (Path(__file__).parents[1] / 'backend' / 'video_worker.py').read_text(encoding='utf-8')
        self.assertIn('long_swap=is_long_faceswap(request)', worker)


class LengthLimitTests(unittest.TestCase):
    def test_face_swap_selection_has_no_length_limit(self):
        for seconds, frames in ((15.0, 362), (60.0, 1433), (70.9, 1705)):
            request = SimpleNamespace(source_start_seconds=0.0, source_end_seconds=seconds, frames=124)
            resolve_reference_clip(request, 70.92, 362, unlimited=True)
            self.assertEqual(request.frames, frames)
            self.assertEqual(request.frames % 17, 5)

    def test_other_workflows_keep_one_pass(self):
        with self.assertRaisesRegex(ValueError, 'at most 15.1 seconds'):
            resolve_reference_clip(SimpleNamespace(source_start_seconds=0.0, source_end_seconds=31.0, frames=124), 70.92, 362)
        base = dict(source_video='x.mp4', reference_images=['a.png'], width=1024, height=576)
        for workflow in ('faceswap', 'reference', 'crossview'):
            self.assertEqual(ReferenceVideoRequest(**base, workflow=workflow, frames=1705).frames, 1705)
        for extra in ({'warp_video': 'w.mp4'}, {'replace_subjects_first': True}):
            with self.assertRaisesRegex(ValueError, 'at most 15.1 seconds'):
                ReferenceVideoRequest(**base, workflow='crossview', frames=1433, **extra)


class SwapLongTests(unittest.TestCase):
    def test_parts_are_read_one_at_a_time_and_written_to_one_mp4_with_audio(self):
        import av
        import torch
        from backend import long_faceswap

        reads, calls = [], []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            reads.append((count, round(start_seconds, 4), round(end_seconds, 4)))
            # Each frame carries its source time, to check the order of the written frames.
            frame = torch.zeros(count, 64, 64, 3)
            for index in range(count):
                frame[index] = (start_seconds * 24 + index) / 1000
            return frame

        def read_audio(path, seconds, start_seconds, end_seconds):
            return {'waveform': torch.ones(1, 2, round(seconds * 32000)) * 0.1, 'sample_rate': 32000}

        def generate(request, prompt, images, progress, preview_directory=None):
            guide = images.get('continuity_guide')
            calls.append((request['frames'], None if guide is None else round(float(guide[0, 0, 0, 0]) * 1000)))
            assert images['source_video'].shape[0] == request['frames']
            progress(stage='generating', step=1)
            return images['source_video'].clone(), {'waveform': torch.ones(1, 2, round(request['frames'] / 24 * 32000)) * 0.2, 'sample_rate': 32000}

        updates = []
        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 2.0,
                   'source_audio': True, 'output_audio': 'generated', 'width': 64, 'height': 64, 'long_parts': 'chain'}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_media.read_audio', read_audio), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]):
            destination = Path(folder) / 'out.mp4'
            count, first, has_audio, size, rate = long_faceswap.swap_long(request, 'Faceswap', {}, Path('source.mp4'),
                                                                          lambda **values: updates.append(values), generate, destination)
            self.assertEqual((count, has_audio, size, rate), (400, True, (64, 64), 32000))
            self.assertEqual(len(reads), 3, '400 frames: parts of 124, 119 and 157 (the last 38 frames join the third part), each read on its own')
            self.assertEqual([r[0] for r in reads], [124, 124, 175], 'each part is read on the 17n+5 grid')
            # Parts after the first start 5 frames early, where the previous part's last 5 frames are anchored (the seam).
            self.assertEqual([r[1] for r in reads], [2.0, round(2.0 + 119 / 24, 4), round(2.0 + 238 / 24, 4)])
            self.assertEqual([c[0] for c in calls], [124, 124, 175])
            # The anchor is the previous part's last 5 written frames: frames 119-123 and 238-242 of the selection.
            self.assertEqual([c[1] for c in calls], [None, 48 + 119, 48 + 238])
            self.assertTrue(any(u.get('part') == 3 and u.get('total_parts') == 3 for u in updates))
            self.assertFalse((Path(folder) / 'out.video.mp4').exists(), 'the video-only file is removed')
            # Each finished part is saved as its own MP4 with a poster, and stays next to the whole video.
            self.assertEqual([u['parts_saved'] for u in updates if 'parts_saved' in u], [1, 2, 3])
            self.assertEqual([(u['part_start_seconds'], u['part_end_seconds']) for u in updates if 'part_start_seconds' in u],
                             [(2.0, round(2 + 124 / 24, 3)), (round(2 + 124 / 24, 3), round(2 + 243 / 24, 3)), (round(2 + 243 / 24, 3), round(2 + 400 / 24, 3))])
            parts = Path(folder) / 'out parts'
            self.assertEqual(sorted(path.name for path in parts.iterdir()),
                             ['part-001.jpg', 'part-001.mp4', 'part-002.jpg', 'part-002.mp4', 'part-003.jpg', 'part-003.mp4'])
            self.assertEqual([part['index'] for part in [u for u in updates if 'parts' in u][-1]['parts']], [1, 2, 3])
            with av.open(str(parts / 'part-002.mp4')) as container:
                self.assertEqual(sum(1 for _ in container.decode(container.streams.video[0])), 119)
                self.assertEqual(len(container.streams.audio), 1)
            with av.open(str(destination)) as container:
                video = container.streams.video[0]
                frames = sum(1 for _ in container.decode(video))
                self.assertEqual(frames, 400)
                self.assertEqual(len(container.streams.audio), 1)
                self.assertAlmostEqual(float(container.duration) / 1e6, 400 / 24, delta=0.2)


class TwoPassTests(unittest.TestCase):
    def test_every_part_is_prepared_and_encoded_before_the_parts_are_generated_in_order(self):
        import torch
        from backend import long_faceswap
        events = []

        class Encoder:
            def prepare(self, request, prompt, images):
                events.append(('prepare', request['frames'], 'continuity_guide' in images))
                return {'frames': request['frames'], 'id': len([e for e in events if e[0] == 'prepare'])}

            def encode_all(self, units):
                events.append(('encode_all', len(units)))
                return [f'positive-{unit["id"]}' for unit in units]

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 32, 32, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            events.append(('generate', request['frames'], images.get('precomputed_positive'), 'continuity_guide' in images))
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 32, 'height': 32, 'long_parts': 'chain'}
        with tempfile.TemporaryDirectory() as folder,                 mock.patch('backend.reference_media.read_frames', read_frames),                 mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]):
            count, *_ = long_faceswap.swap_long(request, 'Faceswap', {}, Path('source.mp4'), lambda **values: None,
                                                generate, Path(folder) / 'out.mp4', encoder=Encoder())
        self.assertEqual(count, 400)
        self.assertEqual(events, [('prepare', 124, False), ('prepare', 124, False), ('prepare', 175, False), ('encode_all', 3),
                                  ('generate', 124, 'positive-1', False), ('generate', 124, 'positive-2', True),
                                  ('generate', 175, 'positive-3', True)])


class FollowPartOneTests(unittest.TestCase):
    def test_later_parts_take_their_input_image_and_prompt_from_part_1(self):
        import torch
        from PIL import Image
        from backend import long_faceswap
        events, picked = [], Image.new('RGB', (8, 8), 'red')
        photo = Image.new('RGB', (8, 8), 'blue')

        class Encoder:
            def prepare(self, request, prompt, images):
                second = images['ref_image_2'].getpixel((0, 0)) if 'ref_image_2' in images else None
                events.append(('prepare', images['ref_image_1'].getpixel((0, 0)), second, len(request['reference_images']), prompt))
                return {'frames': request['frames'], 'id': len([e for e in events if e[0] == 'prepare'])}

            def encode_all(self, units):
                events.append(('encode_all', [unit['part'] for unit in units]))
                return [f'positive-{unit["id"]}' for unit in units]

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 32, 32, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            events.append(('generate', images['precomputed_positive'], 'ref_image_2' in images, prompt))
            # Following the frame of part 1, no part starts from the frames of the part before.
            self.assertNotIn('continuity_guide', images)
            return images['source_video'].clone(), None

        chosen = []

        def best(frames, reference):
            chosen.append((frames.shape[0], reference.getpixel((0, 0))))
            return picked, 40, 0.71

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 32, 'height': 32, 'reference_images': ['a.png'], 'long_parts': 'follow'}
        updates = []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]), \
                mock.patch.object(long_faceswap, 'best_reference_frame', best):
            count, *_ = long_faceswap.swap_long(request, 'Faceswap', {'ref_image_1': photo}, Path('source.mp4'),
                                                lambda **values: updates.append(values), generate, Path(folder) / 'out.mp4',
                                                preview_directory=folder, encoder=Encoder())
            self.assertTrue((Path(folder) / 'reference-from-part-1.png').is_file())
        self.assertEqual(count, 400)
        # The frame is picked from part 1's 124 frames, compared with the input photo.
        self.assertEqual(chosen, [(124, (0, 0, 255))])
        later = 'Faceswap' + long_faceswap.FOLLOW_PROMPT
        # Part 1 is prepared alone and made first; parts 2 and 3 are prepared once, after it, with the input photo
        # first, the frame of part 1 as the second picture, and the added prompt.
        after = ('prepare', (0, 0, 255), (255, 0, 0), 2, later)
        self.assertEqual(events, [('prepare', (0, 0, 255), None, 1, 'Faceswap'), ('encode_all', [1]),
                                  ('generate', 'positive-1', False, 'Faceswap'),
                                  after, after, ('encode_all', [2, 3]),
                                  ('generate', 'positive-2', True, later), ('generate', 'positive-3', True, later)])
        self.assertNotIn('face', long_faceswap.FOLLOW_PROMPT.lower())
        self.assertNotIn('person', long_faceswap.FOLLOW_PROMPT.lower())
        self.assertTrue(any(u.get('reference_frame') == 40 for u in updates))

    def test_continue_starts_each_part_from_the_last_frames_of_the_part_before_and_keeps_both_pictures(self):
        import torch
        from PIL import Image
        from backend import long_faceswap
        made, prepared = [], []
        photo, picked = Image.new('RGB', (8, 8), 'blue'), Image.new('RGB', (8, 8), 'red')

        class Encoder:
            def prepare(self, request, prompt, images):
                prepared.append((prompt, 'ref_image_2' in images))
                return {'frames': request['frames'], 'id': len(prepared)}

            def encode_all(self, units):
                return [f'positive-{unit["id"]}' for unit in units]

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            guide = images.get('continuity_guide')
            made.append((images['precomputed_positive'], None if guide is None else guide.shape[0], 'ref_image_2' in images))
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16, 'reference_images': ['a.png'],
                   'seed': 100, 'long_parts': 'continue'}
        # The first try of part 3 loses the face; its second try is made on its own.
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]), \
                mock.patch.object(long_faceswap, 'best_reference_frame', lambda frames, reference: (picked, 40, 0.7)), \
                mock.patch.object(long_faceswap, 'face_lost', lambda *a, **k: len(made) == 3):
            count, *_ = long_faceswap.swap_long(request, 'Faceswap', {'ref_image_1': photo}, Path('source.mp4'),
                                                lambda **values: None, generate, Path(folder) / 'out.mp4', encoder=Encoder())
        self.assertEqual(count, 400)
        later = 'Faceswap' + long_faceswap.FOLLOW_PROMPT + long_faceswap.QUALITY_PROMPT
        self.assertEqual(prepared, [('Faceswap', False), (later, True), (later, True)])
        # Part 1 has nothing before it. Parts 2 and 3 start from the 5 last frames of the part before, with both
        # pictures. The second try of part 3 uses the same prepared conditioning without those frames.
        self.assertEqual(made, [('positive-1', None, False), ('positive-2', 5, True), ('positive-3', 5, True),
                                ('positive-3', None, True)])

    def test_by_default_the_parts_start_from_the_part_before_and_a_row_ends_after_its_limit(self):
        import torch
        from PIL import Image
        from backend import long_faceswap
        made = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append(('continuity_guide' in images, 'ref_image_2' in images, prompt.endswith(long_faceswap.QUALITY_PROMPT)))
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 838, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16, 'reference_images': ['a.png'], 'seed': 100}

        def run(**extra):
            made.clear()
            with tempfile.TemporaryDirectory() as folder,                     mock.patch('backend.reference_media.read_frames', read_frames),                     mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]),                     mock.patch.object(long_faceswap, 'best_reference_frame', lambda frames, reference: (Image.new('RGB', (8, 8), 'red'), 40, 0.7)),                     mock.patch.object(long_faceswap, 'face_lost', lambda *a, **k: False):
                long_faceswap.swap_long({**request, **extra}, 'Faceswap', {'ref_image_1': Image.new('RGB', (8, 8), 'blue')},
                                        Path('source.mp4'), lambda **values: None, generate, Path(folder) / 'out.mp4')
            return [part[0] for part in made]

        # 7 parts. Part 1 is made on its own and every later part starts from the part before (the row limit is 8).
        self.assertEqual(run(), [False, True, True, True, True, True, True])
        self.assertTrue(all(second and quality for _, second, quality in made[1:]))
        self.assertEqual(long_faceswap.CONTINUE_RUN, 8)
        # With a row of 3: parts 2 and 3 start from the part before (3 in a row with part 1), part 4 is made on its
        # own again, parts 5 and 6 start from the part before, part 7 on its own.
        self.assertEqual(run(continue_run=3), [False, True, True, False, True, True, False])
        self.assertEqual(run(continue_run=0), [False, True, True, True, True, True, True])
        self.assertEqual(run(long_parts='follow'), [False] * 7)

    def test_more_than_one_input_image_keeps_the_input_images(self):
        import torch
        from backend import long_faceswap
        events = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            events.append(prompt)
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16, 'reference_images': ['a.png', 'b.png'],
                   'long_parts': 'follow'}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]), \
                mock.patch.object(long_faceswap, 'best_reference_frame', lambda *a: self.fail('no pick with two people')):
            long_faceswap.swap_long(request, 'Faceswap', {}, Path('source.mp4'), lambda **values: None, generate,
                                    Path(folder) / 'out.mp4')
        self.assertEqual(events, ['Faceswap'] * 3)


class FaceGuardTests(unittest.TestCase):
    REQUEST = {'kind': 'reference-video', 'workflow': 'faceswap', 'steps': 8, 'source_start_seconds': 0,
               'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16, 'reference_images': ['a.png'],
               'seed': 100, 'long_parts': 'independent'}

    def swap(self, frames, generate, lost, encoder=None, updates=None):
        import torch
        from PIL import Image
        from backend import long_faceswap

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]), \
                mock.patch.object(long_faceswap, 'face_lost', lost):
            count, *_ = long_faceswap.swap_long({**self.REQUEST, 'frames': frames}, 'Faceswap',
                                                {'ref_image_1': Image.new('RGB', (8, 8), 'blue')}, Path('source.mp4'),
                                                lambda **values: (updates if updates is not None else []).append(values),
                                                generate, Path(folder) / 'out.mp4', encoder=encoder)
        return count

    def test_a_part_that_goes_back_to_the_source_face_is_made_once_more_from_the_frames_of_the_part_before(self):
        from backend import long_faceswap
        made, prepared, updates = [], [], []

        class Encoder:
            def prepare(self, request, prompt, images):
                prepared.append(prompt)
                return {'frames': request['frames'], 'id': len(prepared)}

            def encode_all(self, units):
                return [f'positive-{unit["id"]}' for unit in units]

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append((request['frames'], request['seed'], images['precomputed_positive'], 'continuity_guide' in images))
            return images['source_video'].clone(), None

        # The first try of part 2 shows the source face; every other try keeps the swap.
        count = self.swap(400, generate, lambda frames, source, reference, count=12: len(made) == 2, Encoder(), updates)
        self.assertEqual(count, 400)
        better = 'Faceswap' + long_faceswap.QUALITY_PROMPT
        # Part 2 is prepared once more, with the added prompt, and made once more with the same seed, starting from
        # the last frames of part 1. Parts 1 and 3 run once.
        self.assertEqual(prepared, ['Faceswap', 'Faceswap', 'Faceswap', better])
        self.assertEqual(made, [(124, 100, 'positive-1', False), (124, 100, 'positive-2', False),
                                (124, 100, 'positive-4', True), (175, 100, 'positive-3', False)])
        self.assertEqual([u['part_retries'] for u in updates if 'part_retries' in u], [1])
        # The log says which part was made again, which try comes and which check did not hold.
        self.assertEqual([u['part_retry'] for u in updates if 'part_retry' in u],
                         [{'part': 2, 'attempt': 2, 'face_kept': False, 'scene_kept': True, 'timing_kept': True,
                           'scene_change': 0.0, 'timing_lag': 0}])
        # It says so when the part is sent back, before the part is prepared again.
        sent_back = next(i for i, u in enumerate(updates) if 'part_retry' in u)
        prepared_again = [i for i, u in enumerate(updates) if u.get('stage') == 'preparing_parts' and u['preparing_part'] == 2][-1]
        self.assertLess(sent_back, prepared_again)

    def test_a_part_that_is_lost_twice_is_not_made_a_third_time(self):
        made = []

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append((request['frames'], request['seed'], 'continuity_guide' in images))
            return images['source_video'].clone(), None

        self.assertEqual(self.swap(243, generate, lambda *a, **k: True), 243)
        # Part 1 has no part before it: its second try is the next seed. Part 2: one more try, from part 1's frames.
        self.assertEqual(made, [(124, 100, False), (124, 101, False), (124, 100, False), (124, 100, True)])

    def test_a_part_whose_scene_leaves_part_1_is_made_once_more_from_the_frames_of_the_part_before(self):
        from backend import long_faceswap
        made = []

        def generate(request, prompt, images, progress, preview_directory=None):
            guided = 'continuity_guide' in images
            made.append((request['frames'], request['seed'], guided, prompt))
            frames = images['source_video'].clone()
            if len(made) > 1 and not guided:
                # Part 2 comes out with a dark garment until it starts from the frames of part 1.
                frames[:, 8:] = 0.05
            return frames, None

        self.assertEqual(self.swap(243, generate, lambda *a, **k: False), 243)
        self.assertEqual(made, [(124, 100, False, 'Faceswap'), (124, 100, False, 'Faceswap'),
                                (124, 100, True, 'Faceswap' + long_faceswap.QUALITY_PROMPT)])

    def test_the_face_is_lost_only_where_the_made_face_is_the_source_face(self):
        import numpy as np
        import torch
        from PIL import Image
        from backend import long_faceswap
        photo_face, swapped, original = (np.array(v, np.float32) for v in ([1, 0, 0], [0.8, 0, 0.6], [0, 1, 0]))

        def embedder():
            # The input image itself is nearly black. A dark image shows its person as the model draws him, a bright
            # one the source person, a gray one no face.
            return lambda bgr: photo_face if bgr.mean() < 15 else swapped if bgr.mean() < 60 else original if bgr.mean() > 190 else None

        photo = Image.new('RGB', (8, 8), (10, 10, 10))
        source = torch.full((24, 8, 8, 3), 0.9)
        with mock.patch.object(long_faceswap, '_face_embedder', embedder):
            kept = torch.full((24, 8, 8, 3), 0.1)
            self.assertFalse(long_faceswap.face_lost(kept, source, photo))
            covered = kept.clone()
            covered[6:] = 0.5  # no face to read in most of the part: objects in front of it, a turned head
            self.assertFalse(long_faceswap.face_lost(covered, source, photo))
            faded = kept.clone()
            faded[20:] = 0.9  # the source face is back at the end of the part
            self.assertTrue(long_faceswap.face_lost(faded, source, photo))
            shown = kept.clone()
            shown[20:] = 10 / 255  # the input image itself as the last shot of the part
            self.assertTrue(long_faceswap.face_lost(shown, source, photo))

    def test_a_source_that_already_shows_the_reference_person_is_not_a_lost_face(self):
        import numpy as np
        import torch
        from PIL import Image
        from backend import long_faceswap

        photo_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        source_face = np.array([0.6, 0.8, 0.0], dtype=np.float32)   # 0.6 like the photo: the same person
        made_face = np.array([0.5, 0.86, 0.1], dtype=np.float32)
        made_face /= np.linalg.norm(made_face)                       # more like the source than like the photo
        faces = lambda: lambda bgr: photo_face if bgr.mean() < 15 else made_face if bgr.mean() < 60 else source_face
        with mock.patch.object(long_faceswap, '_face_embedder', faces):
            self.assertFalse(long_faceswap.face_lost(torch.full((24, 8, 8, 3), 0.1), torch.full((24, 8, 8, 3), 0.9),
                                                     Image.new('RGB', (8, 8), (10, 10, 10))))

    def test_a_face_check_that_fails_does_not_stop_the_video(self):
        import torch
        from PIL import Image
        from backend import long_faceswap

        def broken():
            raise RuntimeError('no face model')

        with mock.patch.object(long_faceswap, '_face_embedder', broken):
            self.assertFalse(long_faceswap.face_lost(torch.zeros(4, 8, 8, 3), torch.zeros(4, 8, 8, 3), Image.new('RGB', (8, 8))))


class IndependentPartsTests(unittest.TestCase):
    def test_independent_parts_use_the_input_image_and_no_anchor(self):
        import torch
        from PIL import Image
        from backend import long_faceswap
        seen = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            seen.append((prompt, 'continuity_guide' in images, images['ref_image_1'].getpixel((0, 0))))
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16, 'reference_images': ['a.png'],
                   'long_parts': 'independent'}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]), \
                mock.patch.object(long_faceswap, 'best_reference_frame', lambda *a: self.fail('no frame pick')):
            long_faceswap.swap_long(request, 'Faceswap', {'ref_image_1': Image.new('RGB', (8, 8), 'blue')},
                                    Path('source.mp4'), lambda **values: None, generate, Path(folder) / 'out.mp4')
        self.assertEqual(seen, [('Faceswap', False, (0, 0, 255))] * 3)


class WorkingMemoryTests(unittest.TestCase):
    def test_later_parts_reserve_the_working_memory_measured_on_the_part_before(self):
        import torch
        from backend import long_faceswap
        reserved = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            reserved.append(request.get('working_memory_gb'))
            progress(sampling_working_gb=5.0)
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16}
        with tempfile.TemporaryDirectory() as folder,                 mock.patch('backend.reference_media.read_frames', read_frames),                 mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]):
            long_faceswap.swap_long(request, 'Faceswap', {}, Path('source.mp4'), lambda **values: None, generate, Path(folder) / 'out.mp4')
        # Part 1 keeps ComfyUI's estimate; part 2 (124 frames) 5 + 2 GB; part 3 (175 frames) scaled to its length.
        self.assertEqual(reserved, [None, 7.0, round(5.0 * 175 / 124 + 2.0, 2)])


class CameraViewPartsTests(unittest.TestCase):
    def test_camera_view_parts_are_whole_parts_without_the_continuity_anchor(self):
        import torch
        from backend import long_faceswap
        calls = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        def generate(request, prompt, images, progress, preview_directory=None):
            calls.append((request['frames'], 'continuity_guide' in images))
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'crossview', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 16, 'height': 16}
        cuts = mock.Mock(side_effect=AssertionError('Camera view parts are not split by shot'))
        with tempfile.TemporaryDirectory() as folder,                 mock.patch('backend.reference_media.read_frames', read_frames),                 mock.patch('backend.reference_shots.shot_bounds', cuts):
            count, *_ = long_faceswap.swap_long(request, 'crossview', {}, Path('source.mp4'), lambda **values: None, generate, Path(folder) / 'out.mp4')
        self.assertEqual(count, 400)
        self.assertEqual(calls, [(124, False), (124, False), (175, False)])


class SeamTests(unittest.TestCase):
    def test_the_seam_goes_from_the_previous_part_to_the_next_over_the_overlap_frames(self):
        import av
        import numpy as np
        import torch
        from backend import long_faceswap
        made, reads = [], []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            reads.append(count)
            return torch.full((count, 64, 64, 3), 0.2 if len(reads) == 1 else 0.6)

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append(request['frames'])
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 243, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 64, 'height': 64}
        with tempfile.TemporaryDirectory() as folder,                 mock.patch('backend.reference_media.read_frames', read_frames),                 mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]):
            destination = Path(folder) / 'out.mp4'
            count, *_ = long_faceswap.swap_long(request, 'Faceswap', {}, Path('source.mp4'), lambda **values: None, generate, destination)
            with av.open(str(destination)) as container:
                levels = [float(frame.to_ndarray(format='rgb24').mean()) / 255 for frame in container.decode(container.streams.video[0])]
        self.assertEqual((count, len(levels), made), (243, 243, [124, 124]))
        # Frames 0-118 are part 1, 119-123 the seam (part 1 going into part 2), 124-242 part 2.
        self.assertAlmostEqual(levels[100], 0.2, delta=0.02)
        self.assertAlmostEqual(levels[200], 0.6, delta=0.02)
        seam = levels[119:124]
        self.assertTrue(all(a < b for a, b in zip(seam, seam[1:])), seam)
        self.assertTrue(0.2 < seam[0] < 0.35 and 0.45 < seam[-1] < 0.6, seam)

    def test_a_part_that_started_from_the_part_before_joins_with_a_morph_too(self):
        import av
        import torch
        from PIL import Image
        from backend import long_faceswap
        reads = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            reads.append(count)
            return torch.full((count, 64, 64, 3), 0.2 if start_seconds == 0 else 0.6)

        def generate(request, prompt, images, progress, preview_directory=None):
            return images['source_video'].clone(), None

        def levels(**extra):
            request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 243, 'steps': 8, 'source_start_seconds': 0,
                       'source_audio': False, 'output_audio': 'mute', 'width': 64, 'height': 64, 'reference_images': ['a.png'], 'seed': 1, **extra}
            with tempfile.TemporaryDirectory() as folder,                     mock.patch('backend.reference_media.read_frames', read_frames),                     mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]),                     mock.patch.object(long_faceswap, 'best_reference_frame', lambda frames, reference: (Image.new('RGB', (8, 8), 'red'), 40, 0.7)),                     mock.patch.object(long_faceswap, 'face_lost', lambda *a, **k: False), \
                    mock.patch.object(long_faceswap, 'SOURCE_SCENE_LIMIT', 1e9):
                # The two parts' flat sources differ a lot; here they count as one scene, the seam is what is tested.
                destination = Path(folder) / 'out.mp4'
                long_faceswap.swap_long(request, 'Faceswap', {'ref_image_1': Image.new('RGB', (8, 8), 'blue')}, Path('source.mp4'),
                                        lambda **values: None, generate, destination)
                with av.open(str(destination)) as container:
                    return [float(frame.to_ndarray(format='rgb24').mean()) / 255 for frame in container.decode(container.streams.video[0])]

        # Part 2 started from the last frames of part 1 and rendered its own version of them: frames 119-123 go from
        # part 1's version to part 2's version, then part 2 goes on.
        continued = levels()
        self.assertEqual(len(continued), 243)
        seam = continued[119:124]
        self.assertTrue(0.2 < seam[0] < 0.35 and 0.45 < seam[-1] < 0.6, seam)
        self.assertTrue(all(a < b for a, b in zip(seam, seam[1:])), seam)
        self.assertAlmostEqual(continued[124], 0.6, delta=0.03)
        # Parts made on their own join the same way.
        apart = levels(long_parts='follow')[119:124]
        self.assertTrue(0.2 < apart[0] < 0.35 and 0.45 < apart[-1] < 0.6, apart)

    def test_the_seam_moves_a_shape_between_its_two_places_and_never_shows_it_twice(self):
        import numpy as np
        import torch
        from backend.long_faceswap import seam_morph

        def frames(left):
            # A soft bright blob on a textured dark ground, at column `left`.
            ys, xs = np.mgrid[0:96, 0:160].astype(np.float32)
            image = 0.15 + 0.03 * np.sin(xs / 5.0) * np.cos(ys / 7.0) + 0.7 * np.exp(-(((xs - left) / 12.0) ** 2 + ((ys - 48) / 12.0) ** 2))
            return torch.from_numpy(np.repeat(image[None, ..., None], 3, axis=3).astype(np.float32)).repeat(5, 1, 1, 1)

        held, ahead = frames(70.0), frames(82.0)
        seam = seam_morph(held, ahead)
        self.assertEqual(tuple(seam.shape), tuple(held.shape))
        row = seam[2, 48, :, 0].numpy()
        # Halfway through the seam the blob is one shape between its two places (about column 76) at close to its
        # full brightness; a plain mix would show two dimmer blobs at 70 and 82.
        self.assertTrue(73 <= int(row.argmax()) <= 79, int(row.argmax()))
        self.assertGreater(float(row.max()), 0.75)
        centers = [float((seam[i, 48, :, 0].numpy() * np.arange(160)).sum() / seam[i, 48, :, 0].numpy().sum()) for i in range(5)]
        self.assertEqual(centers, sorted(centers))


class SoundSeamTests(unittest.TestCase):
    def test_the_sound_of_one_part_fades_into_the_next_over_the_overlap(self):
        import torch
        from backend import long_faceswap
        finished = {}

        class Writer:
            def __init__(self, destination):
                self.frames, self.size = 0, (16, 16)

            def add(self, frames):
                self.frames += frames.shape[0]

            def finish(self, audio):
                finished['audio'] = audio

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.5)

        calls = []

        def generate(request, prompt, images, progress, preview_directory=None):
            calls.append(request['frames'])
            level = 0.2 if len(calls) == 1 else 0.6
            return images['source_video'].clone(), {'waveform': torch.full((1, 2, round(request['frames'] / 24 * 24000)), level),
                                                    'sample_rate': 24000}

        request = {'kind': 'reference-video', 'workflow': 'reference', 'frames': 243, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'generated', 'width': 16, 'height': 16}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch.object(long_faceswap, 'Mp4PartWriter', Writer), \
                mock.patch.object(long_faceswap, '_save_part', lambda *a: None):
            long_faceswap.swap_long(request, 'Prompt', {}, Path('source.mp4'), lambda **values: None, generate,
                                    Path(folder) / 'out.mp4')
        sound = finished['audio']['waveform'][0, 0]
        # 243 frames of sound at 24000 Hz; the 5 overlap frames (119 to 123) are 5000 samples.
        self.assertEqual(sound.shape[-1], 243000)
        self.assertAlmostEqual(float(sound[118000]), 0.2, places=4)
        self.assertAlmostEqual(float(sound[124500]), 0.6, places=4)
        seam = sound[119000:124000]
        self.assertTrue(bool((seam[1:] >= seam[:-1]).all()), 'the level only rises through the seam')
        self.assertTrue(0.2 < float(seam[0]) < 0.21 and 0.59 < float(seam[-1]) < 0.6)
        self.assertAlmostEqual(float(seam[2500]), 0.4, places=2)


class RepairTests(unittest.TestCase):
    def test_a_repair_keeps_the_parts_before_it_and_makes_the_others_again(self):
        import json
        import av
        import torch
        from backend import long_faceswap
        from backend.video_worker import save_mp4
        made = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.zeros(count, 64, 64, 3)

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append(request['frames'])
            return torch.full((request['frames'], 64, 64, 3), 0.6), None

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            jobs = folder / 'jobs'; (jobs / ('a' * 32)).mkdir(parents=True)
            original_video = folder / 'original.mp4'
            sound = {'waveform': torch.full((1, 2, round(400 / 24 * 32000)), 0.1), 'sample_rate': 32000}
            save_mp4(original_video, torch.full((400, 64, 64, 3), 0.2), sound)
            parts = [{'index': 1, 'start_seconds': 0.0, 'end_seconds': 124 / 24}, {'index': 2, 'start_seconds': 124 / 24, 'end_seconds': 243 / 24},
                     {'index': 3, 'start_seconds': 243 / 24, 'end_seconds': 400 / 24}]
            (jobs / ('a' * 32) / 'status.json').write_text(json.dumps({'status': 'succeeded', 'output_path': str(original_video), 'has_audio': True,
                'total_parts': 3, 'parts': parts, 'request': {'frames': 400}}), encoding='utf-8')
            request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 400, 'steps': 8, 'source_start_seconds': 0,
                       'source_audio': False, 'output_audio': 'generated', 'width': 64, 'height': 64,
                       'repair_of': 'a' * 32, 'repair_from_part': 2}
            with mock.patch('backend.common.JOBS_DIR', jobs),                     mock.patch('backend.reference_media.read_frames', read_frames),                     mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]):
                destination = folder / 'out.mp4'
                count, *_ = long_faceswap.swap_long(request, 'Faceswap', {}, Path('source.mp4'), lambda **values: None, generate, destination)
            with av.open(str(destination)) as container:
                levels = [float(frame.to_ndarray(format='rgb24').mean()) / 255 for frame in container.decode(container.streams.video[0])]
                has_sound = len(container.streams.audio) == 1
        # Only parts 2 and 3 are made again (part 2 with its 5 seam frames, part 3 with the last frames joined to it).
        self.assertEqual((count, len(levels), made, has_sound), (400, 400, [124, 175], True))
        # The new parts came out brighter (0.6) from the same source; they are matched to the kept part 1 (0.2).
        self.assertAlmostEqual(levels[60], 0.2, delta=0.02)
        self.assertAlmostEqual(levels[300], 0.2, delta=0.02)
        self.assertLess(max(levels) - min(levels), 0.04)


class LookTests(unittest.TestCase):
    def test_a_part_darker_than_part_1_from_the_same_source_is_brought_back_to_part_1(self):
        import torch
        from backend.long_faceswap import LookMatcher
        torch.manual_seed(0)
        source = torch.rand(40, 72, 128, 3) * 0.6 + 0.2
        part_1 = (source * 1.05).clamp(0, 1)
        darker = (source * 0.8).clamp(0, 1)
        looks = LookMatcher()
        self.assertIs(looks.apply(part_1, source), part_1, 'part 1 sets the look and stays as it is')
        matched = looks.apply(darker, source)
        brightness = lambda frames: LookMatcher.look(frames)[0][0]
        self.assertLess(abs(brightness(matched) - brightness(part_1)), 1.0)
        self.assertGreater(abs(brightness(darker) - brightness(part_1)), 10.0)

    def test_a_real_change_of_light_in_the_source_carries_through(self):
        import torch
        from backend.long_faceswap import LookMatcher
        looks = LookMatcher()
        looks.apply(torch.full((12, 72, 128, 3), 0.4), torch.full((12, 72, 128, 3), 0.4))
        brighter = looks.apply(torch.full((12, 72, 128, 3), 0.6), torch.full((12, 72, 128, 3), 0.6))
        self.assertAlmostEqual(float(brighter.mean()), 0.6, delta=0.03)


if __name__ == '__main__':
    unittest.main()


class PartsSoFarTests(unittest.TestCase):
    def test_the_finished_parts_are_one_playable_file_that_grows_with_each_part(self):
        import av
        import torch
        from backend import long_faceswap, parts_video

        def frames(path):
            with av.open(str(path)) as container:
                return sum(1 for _ in container.decode(container.streams.video[0])), bool(container.streams.audio)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.assertIsNone(parts_video.joined_parts(folder, 3))
            for index, count in enumerate((12, 10, 7)):
                sound = torch.zeros(1, 2, round(count / 24 * 48000))
                long_faceswap._save_part(folder, index, torch.full((count, 32, 32, 3), 0.2 * (index + 1)), sound, 48000)
            first = parts_video.joined_parts(folder, 2)
            self.assertEqual(first.name, 'parts-001-to-002.mp4')
            self.assertEqual(frames(first), (22, True))
            self.assertEqual(parts_video.joined_parts(folder, 2), first)
            third = parts_video.joined_parts(folder, 3)
            self.assertEqual(frames(third), (29, True))
            # One file of the run so far: the shorter one is removed, and no working file stays.
            self.assertEqual(sorted(path.name for path in folder.glob('*') if not path.name.startswith('part-')), ['parts-001-to-003.mp4'])
            # A part that is not on disk ends the join there.
            (folder / 'part-002.mp4').unlink()
            self.assertEqual(frames(parts_video.joined_parts(folder, 3)), (12, True))

    def test_only_a_job_that_did_not_finish_and_has_parts_counts(self):
        from backend.parts_video import unfinished_with_parts
        self.assertTrue(unfinished_with_parts({'status': 'running', 'parts_saved': 5, 'parts_folder': 'x'}))
        self.assertTrue(unfinished_with_parts({'status': 'cancelled', 'parts_saved': 15, 'parts_folder': 'x'}))
        self.assertTrue(unfinished_with_parts({'status': 'failed', 'parts_saved': 1, 'parts_folder': 'x'}))
        self.assertFalse(unfinished_with_parts({'status': 'succeeded', 'parts_saved': 17, 'parts_folder': 'x'}))
        self.assertFalse(unfinished_with_parts({'status': 'running', 'parts_saved': 0, 'parts_folder': 'x'}))
        self.assertFalse(unfinished_with_parts({'status': 'queued'}))


class SeamSourceTests(unittest.TestCase):
    def test_the_version_that_follows_the_source_wins_whole(self):
        import torch
        from backend.long_faceswap import closer_to_source
        street = torch.zeros(5, 64, 36, 3); street[:, :32] = 1.0          # the shot before the cut
        store = torch.zeros(5, 64, 36, 3); store[:, :, :18] = 1.0         # the shot after the cut
        self.assertEqual(closer_to_source(street, store, store), 'ahead')
        self.assertEqual(closer_to_source(store, street, store), 'held')
        self.assertIsNone(closer_to_source(store, store * 0.9, store))    # both follow the source: they are morphed




class OtherSceneTests(unittest.TestCase):
    def test_a_part_in_another_scene_is_not_anchored_to_part_1(self):
        import torch
        from PIL import Image
        from backend import long_faceswap
        seen = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            frames = torch.full((count, 64, 64, 3), 0.2)
            if start_seconds > 0:
                frames[:, :, 32:] = 0.9  # another place after a cut
            return frames

        def generate(request, prompt, images, progress, preview_directory=None):
            seen.append(('ref_image_2' in images, 'continuity_guide' in images, 'exactly as in <Picture 2>' in prompt))
            return images['source_video'].clone(), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 243, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 64, 'height': 64, 'reference_images': ['a.png'], 'seed': 1}
        def run(cuts):
            seen.clear()
            with tempfile.TemporaryDirectory() as folder, mock.patch('backend.reference_media.read_frames', read_frames),                     mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]),                     mock.patch.object(long_faceswap, 'source_cuts', lambda *a, **k: cuts),                     mock.patch.object(long_faceswap, 'best_reference_frame', lambda frames, reference: (Image.new('RGB', (8, 8), 'red'), 40, 0.7)),                     mock.patch.object(long_faceswap, 'face_lost', lambda *a, **k: False):
                long_faceswap.swap_long(request, 'Faceswap', {'ref_image_1': Image.new('RGB', (8, 8), 'blue')}, Path('source.mp4'),
                                        lambda **values: None, generate, Path(folder) / 'out.mp4')
            return seen[-1]

        # After a cut, part 2 gets neither the frame of part 1, nor the last frames of part 1, nor the follow sentence.
        self.assertEqual(run([119]), (False, False, False))
        # The same change with no cut in the source (one shot that zooms, 2026-12-03) is one scene: part 2 follows
        # part 1 and starts from its last frames.
        self.assertEqual(run([]), (True, True, True))
        # A cut inside part 2 (frame 180, too far from the border at 124 to move it there) counts as well: the part,
        # all of it in the other place here, gets neither the frame of part 1 nor the follow sentence. It has no cut
        # at its start, so it still starts from the last frames of part 1.
        self.assertEqual(run([180]), (False, True, False))


class CutPlanTests(unittest.TestCase):
    def test_part_borders_move_onto_source_cuts_near_them(self):
        from backend.long_faceswap import cut_plan, part_plan
        # The balcony, street and store source (2026-12-02): each part is one scene, with no seam.
        self.assertEqual(cut_plan(362, 124, {102, 227}), [(0, 102), (102, 227), (227, 362)])
        # No cuts: the same plan as before.
        self.assertEqual(cut_plan(1705, 124, set()), part_plan(1705, 124))
        # A cut far from every border leaves the borders alone.
        self.assertEqual(cut_plan(362, 124, {60}), part_plan(362, 124))


class TimingTests(unittest.TestCase):
    def test_a_part_that_runs_behind_its_source_is_measured(self):
        import torch
        from backend.long_faceswap import timing_lag
        torch.manual_seed(0)
        source = torch.rand(80, 64, 36, 3)
        self.assertEqual(timing_lag(source.clone(), source), 0)
        behind = torch.cat([source[:1].repeat(10, 1, 1, 1), source[:-10]])  # 10 frames late
        self.assertEqual(timing_lag(behind, source), -10)


class ChosenPersonTests(unittest.TestCase):
    def test_parts_without_the_chosen_person_stay_the_source(self):
        # 2026-12-03: one person chosen for replacement enters after the first part; the parts before swapped
        # whoever was in them.
        import av
        import torch
        from PIL import Image
        from backend import long_faceswap, reference_shots
        calls = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 64, 64, 3), 0.2)

        def generate(request, prompt, images, progress, preview_directory=None):
            calls.append((round(request['source_start_seconds'], 2), 'ref_image_2' in images, 'continuity_guide' in images))
            return torch.full((request['frames'], 64, 64, 3), 0.8), None

        request = {'kind': 'reference-video', 'workflow': 'faceswap', 'frames': 362, 'steps': 8, 'source_start_seconds': 0,
                   'source_audio': False, 'output_audio': 'mute', 'width': 64, 'height': 64, 'reference_images': ['a.png'], 'seed': 1,
                   'source_people': [{'id': 'person-1', 'time': 6.0, 'box': [0.4, 0.2, 0.2, 0.3]}], 'person_assignments': {'person-1': 'a.png'}}
        with tempfile.TemporaryDirectory() as folder, mock.patch('backend.reference_media.read_frames', read_frames), \
                mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]), \
                mock.patch.object(reference_shots, 'chosen_faces', lambda request, path: ['face']), \
                mock.patch.object(reference_shots, 'frames_with_person', lambda path, start, total, faces: list(range(130, 232, 6))), \
                mock.patch.object(reference_shots, 'has_face', lambda frames: True), \
                mock.patch.object(reference_shots, 'has_person', lambda frames, faces: True), \
                mock.patch.object(long_faceswap, 'best_reference_frame', lambda frames, reference: (Image.new('RGB', (8, 8), 'red'), 40, 0.7)), \
                mock.patch.object(long_faceswap, 'face_lost', lambda *a, **k: False):
            destination = Path(folder) / 'out.mp4'
            long_faceswap.swap_long(request, 'Faceswap', {'ref_image_1': Image.new('RGB', (8, 8), 'blue')}, Path('source.mp4'),
                                    lambda **values: None, generate, destination)
            with av.open(str(destination)) as container:
                levels = [float(frame.to_ndarray(format='rgb24').mean()) / 255 for frame in container.decode(container.streams.video[0])]
        # Only part 2 (frames 124 to 243) is made, as the first made part: no frame of another part as its picture.
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0][1:], (False, False))
        self.assertEqual(len(levels), 362)
        self.assertAlmostEqual(levels[60], 0.2, delta=0.02)    # part 1: the source
        self.assertAlmostEqual(levels[180], 0.8, delta=0.02)   # part 2: made
        self.assertAlmostEqual(levels[300], 0.2, delta=0.02)   # part 3: the source


class JoinTests(unittest.TestCase):
    """What a part takes from the part before it, and which frames the checks of a part look at."""

    REQUEST = {'kind': 'reference-video', 'workflow': 'faceswap', 'steps': 8, 'source_start_seconds': 0, 'source_audio': False,
               'output_audio': 'mute', 'width': 16, 'height': 16, 'reference_images': ['a.png'], 'seed': 100}

    def swap(self, request, generate, read_frames=None, patches=(), encoder=None, updates=None, written=None):
        """swap_long with a flat source, one shot per part and no file written; written collects the frames of the
        video in order."""
        import torch
        from contextlib import ExitStack
        from PIL import Image
        from backend import long_faceswap

        class Writer:
            def __init__(self, destination):
                self.frames, self.size = 0, (request['width'], request['height'])

            def add(self, frames):
                self.frames += frames.shape[0]
                if written is not None:
                    written.append(frames.clone())

            def finish(self, audio):
                pass

        def flat(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, request['height'], request['width'], 3), 0.5)

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            for patch in (mock.patch('backend.reference_media.read_frames', read_frames or flat),
                          mock.patch('backend.reference_shots.shot_bounds', lambda frames: [(0, frames.shape[0])]),
                          mock.patch.object(long_faceswap, 'Mp4PartWriter', Writer),
                          mock.patch.object(long_faceswap, '_save_part', lambda *a: None),
                          mock.patch.object(long_faceswap, 'face_lost', lambda *a, **k: False), *patches):
                stack.enter_context(patch)
            references = {'ref_image_1': Image.new('RGB', (8, 8), 'blue')} if request.get('reference_images') else {}
            return long_faceswap.swap_long(request, 'Faceswap', references, Path('source.mp4'),
                                           lambda **values: updates.append(values) if updates is not None else None,
                                           generate, Path(folder) / 'out.mp4', encoder=encoder)[0]

    @staticmethod
    def picked(frames, reference):
        from PIL import Image
        return Image.new('RGB', (8, 8), 'red'), 40, 0.7

    def test_parts_start_from_the_part_before_also_when_no_frame_of_part_1_is_picked(self):
        from backend import long_faceswap
        made = []

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append(('continuity_guide' in images, 'ref_image_2' in images, prompt))
            return images['source_video'].clone(), None

        def no_face(frames, reference):
            return None

        def broken(frames, reference):
            raise RuntimeError('no face model')

        later = 'Faceswap' + long_faceswap.QUALITY_PROMPT
        for pick in (no_face, broken):
            made.clear()
            self.assertEqual(self.swap({**self.REQUEST, 'frames': 400}, generate,
                                       patches=[mock.patch.object(long_faceswap, 'best_reference_frame', pick)]), 400)
            # The later parts keep the input image alone, and each one still starts from the last frames of the part
            # before it, with the prompt that goes with that start.
            self.assertEqual(made, [(False, False, 'Faceswap'), (True, False, later), (True, False, later)])

    def test_a_continued_part_that_only_runs_off_time_keeps_its_start_and_gets_the_next_seed(self):
        import torch
        from backend import long_faceswap
        made, written, updates, lags = [], [], [], iter([0, -9, 0])

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 16, 16, 3), 0.2 if start_seconds == 0 else 0.6)

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append((request['seed'], 'continuity_guide' in images))
            return images['source_video'].clone(), None

        self.swap({**self.REQUEST, 'frames': 243}, generate, read_frames, updates=updates, written=written, patches=[
            mock.patch.object(long_faceswap, 'best_reference_frame', self.picked),
            mock.patch.object(long_faceswap, 'timing_lag', lambda made_frames, source: next(lags))])
        # The first try of part 2 ends 9 frames behind its source: once more from the same last frames of part 1, with
        # the next seed.
        self.assertEqual(made, [(100, False), (100, True), (101, True)])
        self.assertEqual([u['part_retry']['timing_lag'] for u in updates if 'part_retry' in u], [-9])
        levels = torch.cat(written).mean(dim=(1, 2, 3)).tolist()
        self.assertEqual(len(levels), 243)
        # The join goes from part 1's version of frames 119 to 123 to part 2's version, and part 2 goes on after them.
        seam = levels[119:124]
        self.assertTrue(0.2 < seam[0] < 0.35 and 0.45 < seam[-1] < 0.6 and all(a < b for a, b in zip(seam, seam[1:])), seam)
        self.assertAlmostEqual(levels[124], 0.6, delta=0.01)

    def test_the_look_match_of_a_continued_part_comes_in_over_its_first_second(self):
        import torch
        from backend import long_faceswap

        def apply(matcher, frames, source):
            # Part 1 sets the look; the match moves every later part down by 0.1.
            if matcher.reference is None:
                matcher.reference = True
                return frames
            return frames - 0.1

        def levels(part_2):
            written = []

            def generate(request, prompt, images, progress, preview_directory=None):
                return torch.full_like(images['source_video'], part_2 if 'continuity_guide' in images else 0.4), None

            self.swap({**self.REQUEST, 'frames': 243}, generate, written=written, patches=[
                mock.patch.object(long_faceswap, 'best_reference_frame', self.picked),
                mock.patch.object(long_faceswap.LookMatcher, 'apply', apply),
                mock.patch.object(long_faceswap, 'SCENE_LIMIT', 1e9)])
            return torch.cat(written).mean(dim=(1, 2, 3)).tolist()

        # Part 2 goes on from the last frames of part 1 at their level (0.4), and the match moves it to 0.3: the move
        # comes in over 24 frames, with no step between the seam (119 to 123, part 1's frames) and frame 124.
        eased = levels(0.4)
        for level in eased[119:125]:
            self.assertAlmostEqual(level, 0.4, places=4)
        self.assertLess(max(abs(b - a) for a, b in zip(eased, eased[1:])), 0.005)
        self.assertAlmostEqual(eased[136], 0.35, places=3)
        # From one second on the part is at the matched level, the frames a next part would start from included.
        for level in eased[148:]:
            self.assertAlmostEqual(level, 0.3, places=4)
        # Part 2 came out lighter (0.5) than the frames it was given, and the match brings it back to them: the whole
        # part is matched from its first frame.
        for level in levels(0.5)[119:]:
            self.assertAlmostEqual(level, 0.4, places=4)

    def test_a_part_in_another_place_is_found_when_every_part_is_prepared_before_part_1_is_made(self):
        import torch
        from backend import long_faceswap
        updates, written = [], []

        class Encoder:
            def prepare(self, request, prompt, images):
                return {'frames': request['frames']}

            def encode_all(self, units):
                return ['positive'] * len(units)

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            frames = torch.full((count, 64, 64, 3), 0.2)
            if start_seconds > 0:
                frames[:, :, 32:] = 0.9  # another place after a cut
            return frames

        def generate(request, prompt, images, progress, preview_directory=None):
            return images['source_video'] + 0.05, None

        # Two input images: no part follows a frame of part 1, so all parts are prepared in one go.
        self.swap({**self.REQUEST, 'frames': 243, 'width': 64, 'height': 64, 'reference_images': ['a.png', 'b.png']}, generate,
                  read_frames, encoder=Encoder(), updates=updates, written=written,
                  patches=[mock.patch.object(long_faceswap, 'source_cuts', lambda *a, **k: [119])])
        self.assertEqual([u['other_scene_parts'] for u in updates if 'other_scene_parts' in u], [[2]])
        # A part in another place is not matched to the look of part 1: it stays as it was made.
        self.assertAlmostEqual(float(torch.cat(written)[119:].mean()), 0.6, places=3)

    def repair(self, cuts, read_frames, generate, updates=None):
        """A repair from part 2 of a 400-frame video of three parts (124, 119 and 157 frames)."""
        import json
        import torch
        from backend import long_faceswap
        from backend.video_worker import save_mp4
        with tempfile.TemporaryDirectory() as folder:
            jobs = Path(folder) / 'jobs'
            (jobs / ('a' * 32)).mkdir(parents=True)
            save_mp4(Path(folder) / 'original.mp4', torch.full((400, 64, 64, 3), 0.2), None)
            parts = [{'index': index + 1, 'start_seconds': start / 24, 'end_seconds': end / 24}
                     for index, (start, end) in enumerate(((0, 124), (124, 243), (243, 400)))]
            (jobs / ('a' * 32) / 'status.json').write_text(json.dumps({
                'status': 'succeeded', 'output_path': str(Path(folder) / 'original.mp4'), 'has_audio': False, 'total_parts': 3,
                'parts': parts, 'request': {'frames': 400}}), encoding='utf-8')
            request = {**self.REQUEST, 'frames': 400, 'width': 64, 'height': 64, 'repair_of': 'a' * 32, 'repair_from_part': 2}
            return self.swap(request, generate, read_frames, updates=updates, patches=[
                mock.patch('backend.common.JOBS_DIR', jobs),
                mock.patch.object(long_faceswap, 'source_cuts', lambda *a, **k: cuts),
                mock.patch.object(long_faceswap, 'best_reference_frame', self.picked)])

    def test_a_repaired_part_in_another_place_is_not_anchored_to_the_kept_part_1(self):
        import torch
        seen, updates = [], []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            frames = torch.full((count, 64, 64, 3), 0.2)
            if start_seconds > 0:
                frames[:, :, 32:] = 0.9  # another place after the cut at frame 124
            return frames

        def generate(request, prompt, images, progress, preview_directory=None):
            seen.append(('ref_image_2' in images, 'exactly as in <Picture 2>' in prompt))
            return images['source_video'].clone(), None

        self.assertEqual(self.repair([124], read_frames, generate, updates), 400)
        # Parts 2 and 3 are made again in the other place: neither gets the frame of part 1 or the follow sentence.
        self.assertEqual(seen, [(False, False), (False, False)])
        self.assertEqual([u['other_scene_parts'] for u in updates if 'other_scene_parts' in u], [[2], [2, 3]])

    def test_a_repair_keeps_a_border_that_the_original_video_has_one_frame_after_its_cut(self):
        import torch
        reads, made = [], []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            reads.append(round(start_seconds * 24))
            return torch.full((count, 64, 64, 3), 0.2)

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append(('continuity_guide' in images, request['frames']))
            return images['source_video'].clone(), None

        # The original plan has the border of part 2 at frame 124; the cut is read at frame 123.
        self.assertEqual(self.repair([123], read_frames, generate), 400)
        # Part 2 is read from its border with no overlap frames, as it was made; part 3 (no cut) starts 5 frames early.
        self.assertIn(124, reads)
        self.assertNotIn(119, reads)
        self.assertIn(238, reads)
        self.assertEqual(made, [(False, 124), (True, 175)])

    def test_the_checks_of_a_part_look_at_its_own_frames_and_not_at_the_frames_read_past_its_end(self):
        from backend import long_faceswap
        made, timed, faces = [], [], []

        def generate(request, prompt, images, progress, preview_directory=None):
            made.append((request['frames'], request['used_frames']))
            return images['source_video'].clone(), None

        def timing_lag(made_frames, source):
            timed.append((made_frames.shape[0], source.shape[0]))
            return 0

        def face_lost(frames, source, reference, count=12):
            faces.append((frames.shape[0], source.shape[0]))
            return False

        self.swap({**self.REQUEST, 'frames': 250}, generate, patches=[
            mock.patch.object(long_faceswap, 'best_reference_frame', lambda frames, reference: None),
            mock.patch.object(long_faceswap, 'timing_lag', timing_lag),
            mock.patch.object(long_faceswap, 'face_lost', face_lost)])
        # Part 2 is frames 124 to 250 and its 5 overlap frames: 131 frames of its own, read and made as 141.
        self.assertEqual(made, [(124, 124), (141, 131)])
        self.assertEqual(timed, [(124, 124), (131, 131)])
        self.assertEqual(faces, [(124, 124), (131, 131)])


class PartProgressTests(unittest.TestCase):
    """What a run in parts reports while it works: a stage for every step of a part, and which parts count as work."""

    REQUEST = JoinTests.REQUEST
    swap = JoinTests.swap
    repair = JoinTests.repair
    picked = staticmethod(JoinTests.picked)

    class Encoder:
        def prepare(self, request, prompt, images):
            return {'frames': request['frames']}

        def encode_all(self, units):
            return ['positive'] * len(units)

    @staticmethod
    def generate(request, prompt, images, progress, preview_directory=None):
        return images['source_video'].clone(), None

    def test_the_scan_of_the_source_and_the_check_and_the_save_of_a_part_are_stages(self):
        from backend import long_faceswap
        updates = []
        self.swap({**self.REQUEST, 'frames': 243}, self.generate, updates=updates, patches=[
            mock.patch.object(long_faceswap, 'best_reference_frame', self.picked)])
        staged = [u for u in updates if 'stage' in u]
        # The source is scanned for cuts and people before part 1; then each part starts, is checked and is saved.
        self.assertEqual([(u['stage'], u['message']) for u in staged], [
            ('decoding_source', 'Reading the source video…'),
            ('decoding_source', 'Starting part 1 of 2…'), ('checking_part', 'Checking part 1 of 2…'), ('saving_part', 'Saving part 1 of 2…'),
            ('decoding_source', 'Starting part 2 of 2…'), ('checking_part', 'Checking part 2 of 2…'), ('saving_part', 'Saving part 2 of 2…'),
            ('saving', 'Saving MP4…')])
        self.assertNotIn('part', staged[0])
        for number in (1, 2):
            saving = next(i for i, u in enumerate(updates) if u.get('stage') == 'saving_part' and str(number) + ' of 2' in u['message'])
            self.assertLess(saving, next(i for i, u in enumerate(updates) if u.get('parts_saved') == number))

    def test_part_1_is_saved_before_the_other_parts_are_prepared(self):
        from backend import long_faceswap
        updates = []
        self.swap({**self.REQUEST, 'frames': 400}, self.generate, updates=updates, encoder=self.Encoder(), patches=[
            mock.patch.object(long_faceswap, 'best_reference_frame', self.picked)])
        saved = next(i for i, u in enumerate(updates) if u.get('parts_saved') == 1)
        prepared = [i for i, u in enumerate(updates) if u.get('stage') == 'preparing_parts']
        self.assertEqual([updates[i]['preparing_part'] for i in prepared], [1, 2, 3])
        self.assertLess(prepared[0], saved)
        self.assertLess(saved, prepared[1])
        # While a part is prepared it is the part the status names, so its stage times are kept under it.
        self.assertEqual([updates[i]['part'] for i in prepared], [1, 2, 3])
        # The parts that follow are generated after their preparation.
        self.assertEqual([u['part'] for u in updates if u.get('stage') == 'decoding_source' and 'part' in u], [1, 2, 3])

    def test_the_time_range_of_every_part_is_reported_before_the_parts_are_prepared(self):
        from backend import long_faceswap
        updates = []
        # Cuts at frames 102 and 227 move the borders off the planned ones (124 and 243).
        self.swap({**self.REQUEST, 'frames': 362}, self.generate, updates=updates, encoder=self.Encoder(), patches=[
            mock.patch.object(long_faceswap, 'source_cuts', lambda *a, **k: [102, 227]),
            mock.patch.object(long_faceswap, 'best_reference_frame', self.picked)])
        reported = [i for i, u in enumerate(updates) if 'part_ranges' in u]
        self.assertEqual([updates[i]['part_ranges'] for i in reported], [[[0.0, 4.25], [4.25, 9.458], [9.458, 15.083]]])
        self.assertLess(reported[0], next(i for i, u in enumerate(updates) if u.get('stage') == 'preparing_parts'))
        # Each part is saved with the range that was reported for it.
        saved = [u['parts'] for u in updates if 'parts' in u][-1]
        self.assertEqual([[part['start_seconds'], part['end_seconds']] for part in saved], updates[reported[0]]['part_ranges'])

    def test_only_generated_parts_count_as_work(self):
        from backend import long_faceswap, reference_shots
        updates = []
        # One chosen person, seen only in part 2 of 3 (frames 124 to 243): parts 1 and 3 stay the source.
        self.swap({**self.REQUEST, 'frames': 362}, self.generate, updates=updates, encoder=self.Encoder(), patches=[
            mock.patch.object(reference_shots, 'chosen_faces', lambda request, path: ['face']),
            mock.patch.object(reference_shots, 'frames_with_person', lambda path, start, total, faces: list(range(130, 232, 6))),
            mock.patch.object(reference_shots, 'has_face', lambda frames: True),
            mock.patch.object(reference_shots, 'has_person', lambda frames, faces: True),
            mock.patch.object(long_faceswap, 'best_reference_frame', self.picked)])
        self.assertEqual([u['parts_to_generate'] for u in updates if 'parts_to_generate' in u], [[2]])
        self.assertEqual([u['parts_saved'] for u in updates if 'parts_saved' in u], [1, 2, 3])
        # The time of a part left as the source is not a time of a generated part.
        self.assertEqual(len([u['part_seconds'] for u in updates if 'part_seconds' in u][-1]), 1)
        self.assertEqual({u['preparing_part'] for u in updates if 'preparing_part' in u}, {2})

    def test_the_kept_parts_of_a_repair_are_saved_and_not_counted_as_generated(self):
        import torch
        updates = []

        def read_frames(path, count, start_seconds, end_seconds, progress=None):
            return torch.full((count, 64, 64, 3), 0.2)

        self.assertEqual(self.repair([], read_frames, self.generate, updates), 400)
        self.assertEqual([u['parts_to_generate'] for u in updates if 'parts_to_generate' in u], [[2, 3]])
        self.assertEqual(len([u['part_seconds'] for u in updates if 'part_seconds' in u][-1]), 2)
        kept = next(u for u in updates if u.get('part') == 1 and 'stage' in u)
        self.assertEqual((kept['stage'], kept['message']), ('saving_part', 'Saving part 1 of 3…'))
        # A repair reports the borders of the original video.
        self.assertEqual([u['part_ranges'] for u in updates if 'part_ranges' in u], [[[0.0, 5.167], [5.167, 10.125], [10.125, 16.667]]])

