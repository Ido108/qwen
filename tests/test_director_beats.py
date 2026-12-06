import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from backend.director.analysis import beats
from backend.director.analysis.files import audio_kind
from backend.director.schemas import Beats
from backend.director.steps.beats import STEP
from tests.director_fakes import FIXTURES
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

    def test_loud_vocals_over_the_drums_keep_the_clip3_beat(self):
        """The full mix, no separation: drums at the clip3 tempo and phase under sung syllables at the clip3 word times,
        the voice about 13 and 23 dB RMS over the drums. Every word is an onset of its own, mostly off the beat."""
        data = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))
        spans = [(w['start'], w['end']) for w in data['words'] if w['type'] == 'word']
        seconds = 60.0
        drums = 0.3 * synth.drum_track(data['beats']['bpm'], seconds, phase=data['beats']['phase'], sr=beats.RATE)
        voice = synth.sung_words(spans, seconds, sr=beats.RATE)
        rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
        for gain, over in ((0.3, 12.0), (1.0, 22.0)):
            with self.subTest(gain=gain):
                self.assertGreater(20 * np.log10(rms(gain * voice) / rms(drums)), over)
                found = beats.detect_samples(drums + gain * voice)
                self.assertAlmostEqual(found.bpm, data['beats']['bpm'], delta=0.1)
                offset = (found.phase - data['beats']['phase']) % found.beat
                self.assertLess(min(offset, found.beat - offset), 0.010)

    def test_loud_vocals_over_clicks_keep_the_beat(self):
        """Sung syllables at random times (seeded) 14 to 28 dB RMS over the click tracks. 174 bpm may come back as its
        half, 87, inside the preferred 85 to 160 range: the grid still sits on every other beat."""
        rng = np.random.default_rng(5)
        starts = np.cumsum(rng.uniform(0.18, 0.5, 200))
        voice = synth.sung_words([(a, a + rng.uniform(0.1, 0.3)) for a in starts[starts < 29.5]], 30.0, sr=beats.RATE)
        for bpm in synth.BPMS:
            for gain in (0.3, 1.0):
                with self.subTest(bpm=bpm, gain=gain):
                    found = beats.detect_samples(synth.click_track(bpm, 30.0, phase=0.25, sr=beats.RATE) + gain * voice)
                    allowed = (bpm, bpm / 2) if bpm / 2 >= beats.PREFERRED[0] and bpm > beats.PREFERRED[1] else (bpm,)
                    self.assertTrue(any(abs(found.bpm - b) <= 0.1 for b in allowed), found.bpm)
                    offset = (found.phase - 0.25) % (60.0 / bpm)
                    self.assertLess(min(offset, 60.0 / bpm - offset), 0.010)

    def test_song_guess_on_the_full_mix(self):
        with tempfile.TemporaryDirectory() as folder:
            data = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))
            spans = [(w['start'], w['end']) for w in data['words'] if w['type'] == 'word']
            song = 0.3 * synth.drum_track(125.145, 40.0, phase=0.376) + synth.sung_words(spans, 40.0)
            self.assertTrue(beats.song_guess(synth.write_wav(Path(folder) / 'song.wav', song, 22050)))
            talk = synth.speech_bursts([(s + 15 * k, e + 15 * k, f) for k in range(3) for s, e, f in synth.SPEECH], 45.0)
            self.assertFalse(beats.song_guess(synth.write_wav(Path(folder) / 'talk.wav', talk, 16000)))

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
            self.assertFalse(STEP.applies(auto))                # auto format before the mix exists: speech
            (auto / 'audio').mkdir()
            synth.write_wav(auto / 'audio' / 'mix44.wav', synth.click_track(96, 20.0, phase=0.25, sr=44100), 44100)
            self.assertTrue(STEP.applies(auto))                 # auto format: a steady beat in the full mix
            self.assertEqual(audio_kind(auto), 'music')
            talk = make_project(Path(folder) / 't', audio=audio)
            (talk / 'audio').mkdir()
            synth.write_wav(talk / 'audio' / 'mix44.wav', synth.speech_bursts(synth.SPEECH, 15.0), 16000)
            self.assertEqual(audio_kind(talk), 'speech')


if __name__ == '__main__':
    unittest.main()
