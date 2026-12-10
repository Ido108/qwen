"""Shot-by-shot face swap: cuts, padding to the H3 grid and joining in source order."""
import unittest
from unittest import mock

import torch

from backend import reference_shots
from backend.reference_shots import grid_length, shot_bounds, swap_by_shot


def clip(*shots):
    """Frames whose brightness jumps at each shot start; small motion inside each shot."""
    parts = []
    for length, level in shots:
        ramp = torch.linspace(0, 0.02, length).view(-1, 1, 1, 1)
        parts.append((torch.full((length, 64, 36, 3), level) + ramp).clamp(0, 1))
    return torch.cat(parts)


class ShotTests(unittest.TestCase):
    def test_cuts_are_found_and_motion_is_not_a_cut(self):
        self.assertEqual(shot_bounds(clip((30, 0.1), (20, 0.8), (12, 0.3))), [(0, 30), (30, 50), (50, 62)])
        moving = torch.rand(40, 64, 36, 3) * 0.05 + torch.linspace(0, 0.6, 40).view(-1, 1, 1, 1)
        self.assertEqual(shot_bounds(moving), [(0, 40)])

    def test_a_cut_right_after_fast_motion_is_found(self):
        # 2026-12-02: the frame changes of a real source, motion of about 0.06 then a cut of 0.186 and a still shot.
        steps = [0.0, 0.044, 0.058, 0.048, 0.068, 0.044, 0.057, 0.186, 0.025, 0.017, 0.024, 0.015]
        levels = torch.tensor(steps).cumsum(0).view(-1, 1, 1, 1)
        self.assertEqual(shot_bounds(levels.expand(-1, 64, 36, 3).clone()), [(0, 7), (7, 12)])
        # The same jump inside motion that goes on is not a cut.
        moving = torch.tensor([0.0, 0.044, 0.058, 0.048, 0.068, 0.044, 0.057, 0.186, 0.07, 0.06, 0.065]).cumsum(0).view(-1, 1, 1, 1)
        self.assertEqual(shot_bounds(moving.expand(-1, 64, 36, 3).clone()), [(0, 11)])

    def test_grid_length(self):
        self.assertEqual([grid_length(n) for n in (1, 5, 6, 22, 23, 117, 124)], [5, 5, 22, 22, 39, 124, 124])

    def test_shots_with_faces_are_swapped_alone_and_joined_in_order(self):
        source = clip((30, 0.1), (20, 0.8), (12, 0.3))
        audio = {'waveform': torch.arange(62 * 1000, dtype=torch.float32).view(1, 1, -1).repeat(1, 2, 1), 'sample_rate': 24000}
        calls, updates = [], []

        def generate(request, prompt, images, progress, preview_directory=None):
            calls.append((request['frames'], request['source_start_seconds'], images['source_video'].shape[0],
                          images['source_audio']['waveform'].shape[-1]))
            progress(stage='generating', step=8, total_steps=8)
            return torch.full((request['frames'], 128, 72, 3), 0.5), {'waveform': torch.ones(1, 2, request['frames'] * 2000), 'sample_rate': 48000}

        # Output is larger than the source frames, as with a 480x848 source at 576x1024.
        request = {'steps': 8, 'frames': 62, 'source_start_seconds': 2.0, 'width': 72, 'height': 128}
        with mock.patch.object(reference_shots, 'has_face', side_effect=[True, False, True]):
            frames, sound = swap_by_shot(request, 'Faceswap', {'source_video': source, 'source_audio': audio},
                                         lambda **values: updates.append(values), generate)
        # Each shot is resampled up to its 17k+5 length (30 frames to 39, 12 to 22), not padded with a frozen end.
        self.assertEqual([call[:3] for call in calls], [(39, 2.0, 39), (22, 2.0 + 50 / 24, 22)])
        self.assertEqual([call[3] for call in calls], [39 * 1000, 22 * 1000])
        self.assertEqual(tuple(frames.shape), (62, 128, 72, 3))
        self.assertTrue(torch.allclose(frames[30:50].mean(dim=(1, 2, 3)), source[30:50].mean(dim=(1, 2, 3)), atol=1e-3))
        self.assertTrue(bool((frames[:30] == 0.5).all()) and bool((frames[50:] == 0.5).all()))
        self.assertEqual(sound['sample_rate'], 48000)
        self.assertEqual(sound['waveform'].shape, (1, 2, 62 * 2000))
        steps = [u['step'] for u in updates if u.get('stage') == 'generating']
        self.assertEqual(steps, [8, 16])
        self.assertEqual({u['total_steps'] for u in updates if 'total_steps' in u}, {16})
        self.assertEqual([(u['shot'], u['total_shots']) for u in updates if 'shot' in u], [(1, 2), (2, 2)])

    def test_single_shot_or_no_face_runs_one_generate(self):
        calls = []
        def generate(request, prompt, images, progress, preview_directory=None):
            calls.append(request['frames'])
            return 'frames', 'audio'
        with mock.patch.object(reference_shots, 'has_face', return_value=True):
            self.assertEqual(swap_by_shot({'steps': 8, 'frames': 40}, 'Faceswap', {'source_video': clip((40, 0.2))}, lambda **v: None, generate), ('frames', 'audio'))
        with mock.patch.object(reference_shots, 'has_face', return_value=False):
            swap_by_shot({'steps': 8, 'frames': 50}, 'Faceswap', {'source_video': clip((30, 0.1), (20, 0.8))}, lambda **v: None, generate)
        self.assertEqual(calls, [40, 50])

    def test_a_shot_past_the_end_of_a_part_is_not_made(self):
        # A part of a long video that ends on a cut: 94 frames of its own, read on to 107 frames, so the last 13
        # frames are the next shot.
        source = clip((94, 0.1), (13, 0.8))
        calls, updates = [], []

        def generate(request, prompt, images, progress, preview_directory=None):
            calls.append((request['frames'], images['source_video'].shape[0]))
            return torch.full((request['frames'], 64, 36, 3), 0.5), None

        request = {'steps': 8, 'frames': 107, 'source_start_seconds': 0.0, 'width': 36, 'height': 64}
        with mock.patch.object(reference_shots, 'has_face', return_value=True):
            frames, _ = swap_by_shot({**request, 'used_frames': 94}, 'Faceswap', {'source_video': source},
                                     lambda **values: updates.append(values), generate)
            self.assertEqual(calls, [(107, 107)])
            self.assertEqual(tuple(frames.shape), (107, 64, 36, 3))
            self.assertTrue(bool((frames[:94] == 0.5).all()))
            self.assertTrue(torch.allclose(frames[94:], source[94:], atol=1e-3))
            self.assertEqual([u['shots'] for u in updates if 'shots' in u],
                             [[{'start': 0, 'end': 94, 'swap': True}, {'start': 94, 'end': 107, 'swap': False}]])
            # A clip that is not a part of a long video has no such frames: every shot with a face is made.
            calls.clear()
            swap_by_shot(request, 'Faceswap', {'source_video': source}, lambda **values: None, generate)
            self.assertEqual(calls, [(107, 107), (22, 22)])


class ReferenceCropTests(unittest.TestCase):
    def test_picture_without_a_face_is_unchanged(self):
        from PIL import Image
        from backend.reference_people import crop_to_face
        picture = Image.new('RGB', (640, 480), 'gray')
        self.assertIs(crop_to_face(picture), picture)


if __name__ == '__main__':
    unittest.main()


class ResampleTests(unittest.TestCase):
    def test_a_shot_goes_up_to_its_grid_length_and_back_with_no_frame_shown_twice(self):
        from backend.reference_shots import nearest_grid, resample_frames, resample_audio
        self.assertEqual([nearest_grid(n) for n in (102, 125, 135, 17)], [107, 141, 141, 22])
        # 2026-12-03: shots of 113, 111 and 30 frames were made as 107, 107 and 22 frames, and the way back showed
        # 6, 4 and 8 frames twice.
        for count in (23, 30, 94, 111, 113, 125):
            shot = torch.arange(count, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)
            there = resample_frames(shot, nearest_grid(count))
            self.assertGreaterEqual(there.shape[0], count)
            back = resample_frames(there, count)
            self.assertTrue(torch.equal(back, shot), count)  # every frame of the shot, once, at its own place
        sound = {'waveform': torch.ones(1, 2, 1000), 'sample_rate': 1000}
        self.assertEqual(resample_audio(sound, 1.5)['waveform'].shape[-1], 1500)



class DarkSceneCutTests(unittest.TestCase):
    def test_a_cut_in_a_night_scene_is_found(self):
        import torch
        from backend.reference_shots import shot_bounds
        torch.manual_seed(3)
        first = torch.full((40, 72, 128, 3), 0.10) + torch.rand(40, 72, 128, 3) * 0.01
        second = torch.full((40, 72, 128, 3), 0.17) + torch.rand(40, 72, 128, 3) * 0.01
        self.assertEqual(shot_bounds(torch.cat([first, second])), [(0, 40), (40, 80)])

    def test_noise_in_a_dark_still_shot_is_not_a_cut(self):
        import torch
        from backend.reference_shots import shot_bounds
        torch.manual_seed(3)
        frames = torch.full((60, 72, 128, 3), 0.10) + torch.rand(60, 72, 128, 3) * 0.01
        frames[30:] += 0.015
        self.assertEqual(shot_bounds(frames), [(0, 60)])


class OnePersonShotTests(unittest.TestCase):
    def request(self):
        return {'workflow': 'faceswap', 'prompt': 'night street', 'reference_images': ['a.png', 'b.png'],
                'reference_people': [{'id': 'ref-a', 'images': ['a.png']}, {'id': 'ref-b', 'images': ['b.png']}],
                'source_people': [{'id': 'person-1', 'time': 0.2, 'box': [0.4, 0.2, 0.1, 0.1]},
                                  {'id': 'person-2', 'time': 2.2, 'box': [0.4, 0.3, 0.2, 0.3]},
                                  {'id': 'person-3', 'time': 7.0, 'box': [0.0, 0.5, 0.1, 0.1]}],
                'person_assignments': {'person-1': 'ref-b', 'person-2': 'ref-a', 'person-3': None},
                'steps': 8, 'frames': 80, 'width': 64, 'height': 36}

    def test_a_shot_of_one_chosen_person_gets_that_person_only(self):
        from backend.reference_prompt import build_reference_prompt
        from backend.reference_shots import chosen_ids, for_one_person
        request = self.request()
        self.assertEqual(chosen_ids(request), ['person-1', 'person-2'])
        prompt = build_reference_prompt(request) + ' TAIL'
        one, text, images = for_one_person(request, prompt, {'ref_image_1': 'A', 'ref_image_2': 'B', 'source_video': 'V'}, 'person-1')
        self.assertEqual((one['reference_images'], one['person_assignments']), (['b.png'], {'person-1': 'ref-b'}))
        self.assertEqual(images, {'ref_image_1': 'B', 'source_video': 'V'})
        self.assertEqual(text, 'Faceswap\n\nnight street TAIL')
        self.assertNotIn('Picture 2', text)

    def test_another_prompt_is_left_as_it_is(self):
        from backend.reference_shots import for_one_person
        request, images = self.request(), {'ref_image_1': 'A', 'ref_image_2': 'B'}
        self.assertEqual(for_one_person(request, 'enhanced text', images, 'person-1'), (request, 'enhanced text', images))

    def test_each_shot_runs_with_the_person_it_shows(self):
        from backend.reference_prompt import build_reference_prompt
        request = self.request()
        source = clip((40, 0.1), (40, 0.8))
        calls = []
        def generate(shot_request, prompt, images, progress, preview_directory=None):
            calls.append((shot_request['reference_images'], prompt.splitlines()[0], sorted(n for n in images if n.startswith('ref_image_'))))
            return torch.zeros(shot_request['frames'], 36, 64, 3), None
        seen = iter([{0}, {1}])
        with mock.patch.object(reference_shots, 'has_face', lambda frames: True), \
                mock.patch.object(reference_shots, 'has_person', lambda frames, faces: True), \
                mock.patch.object(reference_shots, 'people_seen', lambda frames, faces: next(seen)):
            swap_by_shot(request, build_reference_prompt(request), {'source_video': source, 'ref_image_1': 'A', 'ref_image_2': 'B',
                                                                    'chosen_faces': ['f1', 'f2']}, lambda **v: None, generate)
        self.assertEqual(calls, [(['b.png'], 'Faceswap', ['ref_image_1']), (['a.png'], 'Faceswap', ['ref_image_1'])])


class LaterPartOnePersonTests(OnePersonShotTests):
    def test_a_later_part_matches_the_prompt_of_the_selection(self):
        from backend.reference_prompt import build_reference_prompt
        from backend.reference_shots import for_one_person
        request = {**self.request(), 'source_start_seconds': 100.0}
        request['source_people'] = [{**person, 'time': person['time'] + 100} for person in request['source_people']]
        prompt = build_reference_prompt(request)
        part = {**request, 'source_start_seconds': 105.2, 'prompt_start_seconds': 100.0}
        one, text, _ = for_one_person(part, prompt, {'ref_image_1': 'A', 'ref_image_2': 'B'}, 'person-2')
        self.assertEqual((one['reference_images'], text), (['a.png'], 'Faceswap\n\nnight street'))


class ShotSearchTests(unittest.TestCase):
    def test_a_shot_is_searched_every_third_frame_between_8_and_48_frames(self):
        from backend.reference_shots import sample_count
        self.assertEqual([sample_count(total) for total in (5, 24, 49, 120, 400)], [8, 8, 16, 40, 48])

    def test_a_person_found_in_one_frame_beside_a_person_found_in_many_does_not_count(self):
        from backend.reference_shots import people_counted
        self.assertEqual([people_counted(found) for found in ([1, 30], [0, 0], [1, 0], [1, 1], [6, 30], [4, 30], [2, 3])],
                         [{1}, set(), {0}, {0, 1}, {0, 1}, {1}, {0, 1}])


class CutAfterMotionTests(unittest.TestCase):
    def test_a_change_twice_the_motion_before_it_into_a_still_picture_is_a_cut(self):
        import torch
        from backend.reference_shots import shot_bounds
        frames, value = [torch.full((36, 64, 3), 0.15)], 0.15
        for index, step in enumerate([0.025] * 12 + [0.062] + [0.01] * 12):
            value += step if index % 2 else -step
            frames.append(torch.full((36, 64, 3), value))
        self.assertEqual(shot_bounds(torch.stack(frames)), [(0, 13), (13, 26)])
