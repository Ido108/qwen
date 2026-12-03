import unittest, tempfile
from pathlib import Path
import torch
from backend.long_create import part_plan, create_long


class LongCreateTests(unittest.TestCase):
    def test_up_to_one_pass_is_untouched_and_longer_videos_keep_their_length(self):
        self.assertEqual(part_plan(362, 362, 17, 5), [(362, 362)])
        for total, maximum, step, offset in ((481, 362, 17, 5), (719, 362, 17, 5), (1076, 362, 17, 5), (1450, 362, 17, 5),
                                              (481, 361, 8, 1), (1441, 361, 8, 1)):
            plan = part_plan(total, maximum, step, offset)
            self.assertEqual(sum(keep for _, keep in plan), total)
            for index, (render, keep) in enumerate(plan):
                self.assertEqual(render % step, offset)
                self.assertLessEqual(render, maximum)
                self.assertLessEqual(keep, render if index == 0 else render - 1)
            self.assertEqual(plan[-1][1], plan[-1][0] - 1)  # the last part keeps all it renders after its start frame

    def test_each_part_starts_from_the_last_kept_frame_of_the_part_before(self):
        from PIL import Image
        from unittest import mock
        calls = []

        def make(request, prompt, images, progress, preview_directory=None):
            start = images.get('first_frame')
            level = 0.0 if start is None else start.getpixel((0, 0))[0] / 255
            calls.append((request['frames'], request['mode'], start is not None, 'last_frame' in images))
            frames = torch.stack([torch.full((32, 32, 3), min(1.0, level + i / 1000)) for i in range(request['frames'])])
            return frames, {'waveform': torch.ones(1, 2, round(request['frames'] / 24 * 8000)), 'sample_rate': 8000}

        request = {'kind': 'video', 'workflow': 'create', 'model_id': 'h3-int8', 'mode': 'text', 'frames': 481, 'steps': 8}
        with tempfile.TemporaryDirectory() as folder:
            count, first, has_audio, size, rate = create_long(request, 'a prompt', {'last_frame': Image.new('RGB', (32, 32))},
                                                              lambda **values: None, make, Path(folder) / 'out.mp4')
            import av
            with av.open(str(Path(folder) / 'out.mp4')) as media:
                written = sum(1 for _ in media.decode(video=0))
        self.assertEqual((count, written, has_audio, size, rate), (481, 481, True, (32, 32), 8000))
        self.assertEqual(calls, [(243, 'text', False, False), (243, 'image', True, True)])


if __name__ == '__main__':
    unittest.main()
