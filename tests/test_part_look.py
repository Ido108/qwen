import unittest

import numpy as np
import torch

from backend.part_look import SCALE, follow_look, hold_look, join, look_of


def scene(count, seed=3, height=96, width=160):
    """Frames of a textured still scene with a little noise from frame to frame."""
    import cv2
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((height, width, 3)).astype(np.float32), (0, 0), 1.2)
    base = (base - base.min()) / (base.max() - base.min()) * 0.6 + 0.2
    return torch.from_numpy(np.stack([np.clip(base + rng.normal(0, 0.002, base.shape), 0, 1) for _ in range(count)]).astype(np.float32))


def harder(frames, contrast=1.12, lift=0.03, sharpen=0.8):
    """The same frames as a later part renders them: more contrast, lighter, finer detail stronger."""
    import cv2
    out = []
    for frame in frames.numpy():
        soft = cv2.GaussianBlur(frame, (0, 0), 1.0)
        out.append(np.clip(((frame + sharpen * (frame - soft)) - 0.5) * contrast + 0.5 + lift, 0, 1))
    return torch.from_numpy(np.stack(out).astype(np.float32))


def look(frames):
    grey = frames.mean(-1) * 255
    return float(grey.mean()), float(grey.std()), float((grey[..., 1:] - grey[..., :-1]).abs().mean())


class PartLookTests(unittest.TestCase):
    def test_a_part_is_brought_to_the_look_of_the_frames_it_continues(self):
        frames = scene(12)
        held, made = frames[:5], harder(frames)
        before, raw, matched = look(held), look(made[5:]), look(follow_look(made, held)[5:])
        self.assertGreater(raw[1] - before[1], 2.0)
        self.assertGreater(raw[2] - before[2], 1.0)
        self.assertLess(abs(matched[0] - before[0]), 1.0)
        self.assertLess(abs(matched[1] - before[1]), 1.0)
        self.assertLess(abs(matched[2] - before[2]), 0.25 * (raw[2] - before[2]) + 0.3)

    def test_a_part_already_in_that_look_stays_as_it_is(self):
        frames = scene(10)
        matched = follow_look(frames, frames[:5])
        self.assertLess(float((matched - frames).abs().max()) * 255, 1.0)

    def test_detail_is_never_added_and_one_correction_is_limited(self):
        frames = scene(10)
        import cv2
        softer = torch.from_numpy(np.stack([cv2.GaussianBlur(f, (0, 0), 1.5) for f in frames.numpy()]))
        # The contrast may rise up to its limit; the fine detail the softer part lacks is not put back.
        self.assertLessEqual(look(follow_look(softer, frames[:5])[5:])[2], look(softer[5:])[2] * SCALE[1] + 0.2)
        self.assertLess(look(follow_look(softer, frames[:5])[5:])[2], look(frames[5:])[2] * 0.8)
        dark = (frames * 0.3).clamp(0, 1)
        moved = look(follow_look(dark, frames[:5])[5:])[0] - look(dark[5:])[0]
        self.assertLess(moved, 60.0)

    def test_the_join_moves_from_the_given_frames_to_the_parts_own(self):
        frames = scene(12)
        held, made = frames[:5], harder(frames)
        between, matched = join(made, held)
        self.assertEqual(tuple(between.shape), tuple(held.shape))
        self.assertEqual(tuple(matched.shape), tuple(made.shape))
        video = torch.cat([frames[:1], between, matched[5:]])
        steps = [(video[i] - video[i - 1]).abs().mean().item() * 255 for i in range(1, len(video))]
        cut = (matched[5] - held[-1]).abs().mean().item() * 255
        raw_cut = (made[5] - held[-1]).abs().mean().item() * 255
        self.assertLess(max(steps), raw_cut)
        self.assertLessEqual(cut, raw_cut)


    def test_a_later_part_ends_in_the_look_of_the_first_part(self):
        frames = scene(24)
        first = look_of(frames)
        drifted = harder(frames, contrast=1.05, lift=0.02, sharpen=0.3)  # a drift within one correction
        held = hold_look(drifted, first, 5)
        # The frames of the join stay as they are; the correction grows to the whole of it at the last frame.
        self.assertLess(float((held[:6] - drifted[:6]).abs().max()) * 255, 0.01)
        def spread(frame):
            return look_of(frame[None].repeat(4, 1, 1, 1))[1]
        start, raw, end = spread(frames[-1]), spread(drifted[-1]), spread(held[-1])
        self.assertGreater(float(abs(raw - start).sum()), 2.0)
        self.assertLess(float(abs(end - start).sum()), 0.3 * float(abs(raw - start).sum()))
        middle = float((held[14] - drifted[14]).abs().mean())
        self.assertGreater(middle, 0.0)
        self.assertLess(middle, float((held[-1] - drifted[-1]).abs().mean()))

    def test_a_part_already_in_the_first_look_stays_as_it_is(self):
        frames = scene(16)
        self.assertLess(float((hold_look(frames, look_of(frames), 5) - frames).abs().max()) * 255, 1.0)


if __name__ == '__main__':
    unittest.main()
