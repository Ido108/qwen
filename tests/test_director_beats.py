import tempfile
import unittest
from pathlib import Path
from backend.director.analysis import beats
from backend.director.schemas import Beats
from backend.director.steps.beats import STEP
from tests.fixtures.director.wp2.helpers import make_ctx, make_project, read, synth


class DetectTests(unittest.TestCase):
    def test_every_synthetic_bpm_within_a_tenth_and_phase_within_10_ms(self):
        for bpm in synth.BPMS:
            with self.subTest(bpm=bpm):
                found = beats.detect_samples(synth.click_track(bpm, 30.0, phase=0.25, sr=beats.RATE))
                self.assertAlmostEqual(found.bpm, bpm, delta=0.1)
                offset = (found.phase - 0.25) % found.beat
                self.assertLess(min(offset, found.beat - offset), 0.010)
                self.assertEqual(found.downbeat_index, 0)       # the louder click starts the bar
                self.assertAlmostEqual(found.bar, 4 * found.beat, places=3)

    def test_octave_relatives_are_scored_and_the_beat_wins(self):
        found = beats.detect_samples(synth.click_track(72, 30.0, phase=0.25, sr=beats.RATE))
        relatives = sorted(round(c.bpm) for c in found.candidates)
        self.assertIn(144, relatives)                           # the double tempo was a candidate
        self.assertAlmostEqual(found.bpm, 72, delta=0.1)
        found = beats.detect_samples(synth.click_track(174, 30.0, phase=0.25, sr=beats.RATE))
        self.assertIn(87, sorted(round(c.bpm) for c in found.candidates))
        self.assertAlmostEqual(found.bpm, 174, delta=0.1)

    def test_detect_reads_a_file_and_keeps_the_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = synth.write_wav(Path(folder) / 'click.wav', synth.click_track(125.145, 20.0, phase=0.25), 22050)
            found = beats.detect(path)
            Beats.model_validate(found.model_dump())
            self.assertAlmostEqual(found.bpm, 125.145, delta=0.1)
            self.assertAlmostEqual(found.seconds, 20.0, delta=0.05)


class StepTests(unittest.TestCase):
    def test_applies_to_music_only_and_writes_beats_json(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = {'upload_id': 'a' * 32 + '.wav'}
            speech = make_project(Path(folder) / 's', audio=audio, format='podcast_interview')
            self.assertFalse(STEP.applies(speech))
            self.assertFalse(STEP.applies(make_project(Path(folder) / 'n', format='music_clip')))   # no audio
            song = make_project(Path(folder) / 'm', audio=audio, format='music_clip')
            self.assertTrue(STEP.applies(song))
            (song / 'audio').mkdir()
            synth.write_wav(song / 'audio' / 'mix44.wav', synth.click_track(96, 20.0, phase=0.25, sr=44100), 44100)
            outputs = STEP.run(song, make_ctx(song))
            self.assertEqual(list(outputs), ['analysis/beats.json'])
            self.assertAlmostEqual(Beats.model_validate(read(song, 'analysis/beats.json')).bpm, 96, delta=0.1)
            auto = make_project(Path(folder) / 'a', audio=audio)
            (auto / 'stems').mkdir()
            (auto / 'stems' / 'stems.json').write_text('{"song_like": true}', encoding='utf-8')
            self.assertTrue(STEP.applies(auto))                 # auto format: the stems step's song guess


if __name__ == '__main__':
    unittest.main()
