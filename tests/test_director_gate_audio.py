import tempfile
import unittest
from pathlib import Path
import numpy as np
from backend.director.analysis import audio_io
from backend.director.analysis.audio_io import gate_speakers, read_wav, rms_db, write_wav

SR = 48000


def tone(seconds, db=-12.0, channels=2):
    t = np.arange(int(seconds * SR)) / SR
    mono = (np.sin(2 * np.pi * 330 * t) * np.sqrt(2) * 10 ** (db / 20)).astype(np.float32)
    return np.repeat(mono[:, None], channels, 1)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.piece = write_wav(self.root / 'piece.wav', tone(6.0), SR)

    def tearDown(self):
        self.temp.cleanup()

    def test_other_speakers_are_30_db_lower_with_30_ms_fades(self):
        out = gate_speakers(self.piece, [(1.0, 2.0), (4.0, 4.5)])
        self.assertEqual(out, self.root / 'piece_gated.wav')
        before, _ = read_wav(self.piece)
        after, sr = read_wav(out)
        self.assertEqual((sr, after.shape), (SR, before.shape))
        for a, b in ((1.03, 1.97), (4.03, 4.47)):
            span = slice(int(a * SR), int(b * SR))
            self.assertAlmostEqual(rms_db(after[span]) - rms_db(before[span]), -30.0, delta=0.5)
        for a, b in ((0.0, 1.0), (2.0, 4.0), (4.5, 6.0)):                 # own words: bit for bit
            span = slice(int(a * SR), int(b * SR))
            np.testing.assert_array_equal(after[span], before[span])
        ratio = np.abs(after[:, 0]) / np.maximum(np.abs(before[:, 0]), 1e-4)
        start = int(1.0 * SR)
        ramp = ratio[start:start + int(0.03 * SR)]
        loud = np.abs(before[start:start + int(0.03 * SR), 0]) > 0.05
        self.assertTrue(np.all(np.diff(ramp[loud]) <= 0.02))              # falls over the 30 ms
        self.assertGreater(ramp[loud][0], 0.9)
        self.assertLess(ratio[start + int(0.03 * SR) + 50], 0.04)

    def test_other_levels_short_and_out_of_range_spans(self):
        out = gate_speakers(self.piece, [(5.9, 7.0), (3.0, 3.01), (-1.0, 0.0)], db=-20, dst=self.root / 'x' / 'g.wav')
        after, _ = read_wav(out)
        before, _ = read_wav(self.piece)
        tail = slice(int(5.93 * SR), len(before))                          # low right to the last sample
        self.assertAlmostEqual(rms_db(after[tail]) - rms_db(before[tail]), -20.0, delta=0.5)
        start, _ = read_wav(gate_speakers(self.piece, [(0.0, 0.5)], dst=self.root / 'start.wav'))
        head = slice(0, int(0.03 * SR))                                     # and from the first sample
        self.assertAlmostEqual(rms_db(start[head]) - rms_db(before[head]), -30.0, delta=0.5)
        short = after[int(3.0 * SR):int(3.01 * SR)]
        self.assertLess(np.abs(short).max(), np.abs(before[int(3.0 * SR):int(3.01 * SR)]).max())
        np.testing.assert_array_equal(after[:int(2.9 * SR)], before[:int(2.9 * SR)])
        self.assertEqual(gate_speakers(self.piece, [], dst=self.root / 'same.wav').read_bytes()[44:], self.piece.read_bytes()[44:])

    def test_cut_a_section(self):
        out = audio_io.cut(self.piece, 1.5, 2.0, self.root / 'cut.wav')
        samples, sr = read_wav(out)
        self.assertEqual((sr, samples.shape[1]), (48000, 2))
        self.assertAlmostEqual(len(samples) / sr, 2.0, delta=0.002)
        mono = audio_io.cut(self.piece, 5.0, None, self.root / 'tail.wav', ac=1, ar=16000)
        samples, sr = read_wav(mono)
        self.assertEqual((sr, samples.shape[1]), (16000, 1))
        self.assertAlmostEqual(len(samples) / sr, 1.0, delta=0.002)
        self.assertAlmostEqual(rms_db(samples), -12.0, delta=0.3)


if __name__ == '__main__':
    unittest.main()
