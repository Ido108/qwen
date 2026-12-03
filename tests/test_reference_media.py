"""The slot rule that places source frames at 24 fps: the plan of a long video and its parts read the same frames."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
import wave

from backend.long_faceswap import FPS, OVERLAP_FRAMES, cut_plan, source_cuts
from backend.reference_media import read_audio, read_frames, slots_filled
from backend.reference_shots import grid_length

# (name, frames per second, time base, time stamp of frame k): the frame times real files carry.
SOURCES = [
    ('24 fps mp4', 24.0, Fraction(1, 12288), lambda k: 512 * k),
    ('24 fps, time base 1/24', 24.0, Fraction(1, 24), lambda k: k),
    ('24 fps, time base 1/90000', 24.0, Fraction(1, 90000), lambda k: 3750 * k),
    ('24 fps in whole milliseconds (mkv, webm)', 24.0, Fraction(1, 1000), lambda k: round(k * 1000 / 24)),
    ('25 fps', 25.0, Fraction(1, 12800), lambda k: 512 * k),
    ('30 fps', 30.0, Fraction(1, 15360), lambda k: 512 * k),
    ('29.97 fps', 30000 / 1001, Fraction(1, 30000), lambda k: 1001 * k),
    ('23.976 fps', 24000 / 1001, Fraction(1, 24000), lambda k: 1001 * k),
]
TOTAL = 838


def frame_times(base, stamp, count=1400):
    """Frame times as PyAV gives them: the time stamp times the time base, as a float."""
    return [stamp(k) * base.numerator / base.denominator for k in range(count)]


def slots(times, rate, start, end, count):
    """The source frame number in each slot of a read, placed as read_frames places its frames."""
    slot, picked = (end - start) / count, []
    for number, seconds in enumerate(times):
        filled = slots_filled(seconds, rate, start, slot)
        if filled <= len(picked):
            continue
        if seconds > end + 0.5 / rate:
            break
        while len(picked) < min(filled, count):
            picked.append(number)
    return picked


class SlotRuleTests(unittest.TestCase):
    def test_every_part_reads_the_frames_the_whole_clip_has_at_its_place(self):
        for name, rate, base, stamp in SOURCES:
            times = frame_times(base, stamp)
            for clip_start in (0.0, 2.0, 1.0417, 3.37):
                whole = slots(times, rate, clip_start, clip_start + TOTAL / FPS, TOTAL)
                self.assertEqual(len(whole), TOTAL)
                for part in (124, 362):
                    for cuts in (set(), {119, 250, 470}):
                        for index, (start, end) in enumerate(cut_plan(TOTAL, part, cuts)):
                            # The same arithmetic as long_faceswap.swap_long.bounds.
                            lead = OVERLAP_FRAMES if index and start not in cuts else 0
                            length = grid_length(end - start + lead)
                            part_start = clip_start + (start - lead) / FPS
                            read = slots(times, rate, part_start, part_start + length / FPS, length)
                            inside = min(length, TOTAL - (start - lead))
                            self.assertEqual(read[:inside], whole[start - lead:start - lead + inside],
                                             (name, clip_start, part, start))

    def test_a_24_fps_source_is_read_frame_by_frame(self):
        for name, rate, base, stamp in SOURCES[:4]:
            times = frame_times(base, stamp)
            self.assertEqual(slots(times, rate, 0.0, TOTAL / FPS, TOTAL), list(range(TOTAL)), name)
            self.assertEqual(slots(times, rate, 2.0, 2.0 + TOTAL / FPS, TOTAL), list(range(48, 48 + TOTAL)), name)
            # A part of 141 frames from frame 463 (2026-12-03: read as 463, 465, 466, 466, 468, 469, 469...).
            start = 463 / FPS
            self.assertEqual(slots(times, rate, start, start + 141 / FPS, 141), list(range(463, 604)), name)

    def test_no_source_frame_shows_twice_when_the_source_has_24_frames_a_second_or_more(self):
        for name, rate, base, stamp in SOURCES:
            times = frame_times(base, stamp)
            for clip_start in (0.0, 2.0, 1.0417, 3.37):
                whole = slots(times, rate, clip_start, clip_start + TOTAL / FPS, TOTAL)
                repeated = sum(1 for a, b in zip(whole, whole[1:]) if a == b)
                self.assertTrue(all(a <= b for a, b in zip(whole, whole[1:])), name)
                # 23.976 fps has one frame less than 24 fps every 1001 frames: that one shows twice.
                self.assertLessEqual(repeated, 1 if rate < FPS else 0, (name, clip_start))

    def test_the_rule_is_the_first_frame_whose_middle_is_at_or_after_the_middle_of_the_slot(self):
        from backend.reference_media import SLOT_TOLERANCE
        for name, rate, base, stamp in SOURCES:
            times = frame_times(base, stamp)
            exact_rate = Fraction(rate).limit_denominator(1001)
            for clip_start in (0.0, 1.0417):
                whole = slots(times, rate, clip_start, clip_start + TOTAL / FPS, TOTAL)
                # The same rule in exact fractions, where rounding cannot move a frame.
                limit, exact, number = Fraction(SLOT_TOLERANCE), [], 0
                for slot in range(TOTAL):
                    middle = Fraction(clip_start) + Fraction(2 * slot + 1, 2 * FPS)
                    while stamp(number) * base + 1 / (2 * exact_rate) + limit < middle:
                        number += 1
                    exact.append(number)
                self.assertEqual(whole, exact, (name, clip_start))


def write_video(path, rate, pictures):
    """An H.264 MP4 of pictures ([N, H, W, 3] uint8) at rate frames per second, with B-frames as cameras write."""
    import av
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=rate)
        stream.width, stream.height, stream.pix_fmt = pictures.shape[2], pictures.shape[1], 'yuv420p'
        stream.options = {'crf': '12', 'preset': 'veryfast'}
        for number, picture in enumerate(pictures):
            frame = av.VideoFrame.from_ndarray(picture, format='rgb24')
            frame.pts, frame.time_base = number, 1 / Fraction(rate)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def two_cut_clip(count, first_cut, second_cut):
    """A dark shot, a bright shot and a dark shot again; a bar moves one step every frame."""
    import numpy as np
    pictures = np.full((count, 64, 96, 3), 40, np.uint8)
    pictures[first_cut:second_cut] = 215
    for number in range(count):
        column = 4 + number % 80
        pictures[number, 24:40, column:column + 8] = 128
    return pictures


class SourceFileTests(unittest.TestCase):
    """read_frames and source_cuts on real files: the cut the plan counts is the cut the parts read."""

    def check(self, rate, first_cut, second_cut, clip_start=0.0, total=175):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'source.mp4'
            write_video(path, rate, two_cut_clip(int(float(rate) * (clip_start + total / FPS)) + 12, first_cut, second_cut))
            whole = read_frames(path, total, start_seconds=clip_start, end_seconds=clip_start + total / FPS)
            bright = whole.mean(dim=(1, 2, 3)) > 0.5
            seen = [index for index in range(1, total) if bool(bright[index]) != bool(bright[index - 1])]
            self.assertEqual(len(seen), 2, (rate, seen))
            cuts = source_cuts(path, clip_start, total)
            self.assertEqual(cuts, seen, (rate, clip_start))
            # A part that ends at the first cut holds no frame of the bright shot, and the part after it starts there.
            length = grid_length(seen[0])
            before = read_frames(path, length, start_seconds=clip_start, end_seconds=clip_start + length / FPS)
            self.assertTrue(torch.equal(before[:seen[0]], whole[:seen[0]]))
            self.assertFalse(bool((before[:seen[0]].mean(dim=(1, 2, 3)) > 0.5).any()))
            start = clip_start + seen[0] / FPS
            after = read_frames(path, 22, start_seconds=start, end_seconds=start + 22 / FPS)
            self.assertTrue(torch.equal(after, whole[seen[0]:seen[0] + 22]))
            self.assertGreater(float(after[0].mean()), 0.5)
            # A part that starts 5 frames early holds the same 5 frames as the part before it.
            start = clip_start + (seen[1] - 40) / FPS
            overlap = read_frames(path, 39, start_seconds=start, end_seconds=start + 39 / FPS)
            self.assertTrue(torch.equal(overlap, whole[seen[1] - 40:seen[1] - 1]))
            if float(rate) >= FPS:
                moved = (whole[1:] - whole[:-1]).abs().flatten(1).amax(dim=1)
                self.assertGreater(float(moved.min()), 0.1, 'no frame of the source shows twice')

    def test_the_plan_and_the_parts_see_a_cut_at_the_same_frame(self):
        self.check(24, 57, 120)
        self.check(24, 57, 120, clip_start=1.0)
        self.check(25, 60, 162)
        self.check(25, 73, 149, clip_start=1.0417)
        self.check(30, 71, 190)
        self.check(30, 72, 193, clip_start=0.5)
        self.check(Fraction(30000, 1001), 71, 190)
        self.check(Fraction(24000, 1001), 57, 120)


class MonoSoundTests(unittest.TestCase):
    def test_a_mono_file_keeps_its_level_in_both_channels(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            for channels in (1, 2):
                path = Path(folder) / f'{channels}.wav'
                tone = np.round(np.sin(np.arange(32000) * 2 * np.pi * 440 / 32000) * 0.5 * 32767).astype('<i2')
                with wave.open(str(path), 'wb') as file:
                    file.setnchannels(channels)
                    file.setsampwidth(2)
                    file.setframerate(32000)
                    file.writeframes(np.repeat(tone, channels).tobytes())
                sound = read_audio(path, 1.0)['waveform']
                self.assertEqual(tuple(sound.shape), (1, 2, 32000))
                self.assertAlmostEqual(float(sound[0, 0].abs().max()), 0.5, delta=0.005)
                self.assertAlmostEqual(float(sound[0, 1].abs().max()), 0.5, delta=0.005)


if __name__ == '__main__':
    unittest.main()
