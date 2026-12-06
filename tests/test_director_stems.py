import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from backend import common
from backend.director.analysis import audio_io, stems_cache, stems_runtime, stems_worker
from backend.director.analysis.files import StepBlocked
from backend.director.steps import stems as stems_step
from backend.director.steps.ingest import EMPTY, STEP as INGEST
from backend.director.steps.stems import STEP as STEMS, stem_levels
from tests.director_fakes import FakeStems
from tests.fixtures.director.wp2.helpers import make_ctx, make_project, read, synth

UPLOAD = 'd' * 32 + '.wav'


def tone(seconds, db, sr=8000, f0=220.0, stereo=False):
    t = np.arange(int(seconds * sr)) / sr
    samples = (np.sin(2 * np.pi * f0 * t) * np.sqrt(2) * 10 ** (db / 20)).astype(np.float32)
    return np.stack([samples, samples], 1) if stereo else samples


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.uploads = self.root / 'uploads'
        self.uploads.mkdir()
        synth.write_wav(self.uploads / UPLOAD, synth.speech_bursts(synth.SPEECH, 15.0), 16000)
        self.patch = patch.object(common, 'AUDIO_UPLOADS_DIR', self.uploads)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_cuts_the_section_and_decodes_the_mix(self):
        project = make_project(self.root / 'p', audio={'upload_id': UPLOAD, 'start': 2.0, 'end': 6.0})
        self.assertEqual(INGEST.inputs(project), {'audio': {'upload_id': UPLOAD, 'name': '', 'start': 2.0, 'end': 6.0}})
        outputs = INGEST.run(project, make_ctx(project))
        self.assertEqual(sorted(outputs), ['audio/mix44.wav', 'audio/source.wav'])
        self.assertAlmostEqual(audio_io.duration(project / 'audio' / 'source.wav'), 4.0, delta=0.01)
        mix, sr = audio_io.read_wav(project / 'audio' / 'mix44.wav')
        self.assertEqual((sr, mix.shape[1]), (44100, 2))
        source, rate = audio_io.read_wav(project / 'audio' / 'source.wav')
        self.assertEqual(rate, 16000)                    # the section keeps the upload's own rate (the /part command)

    def test_open_end_whole_file_empty_section_and_missing_upload(self):
        project = make_project(self.root / 'whole', audio={'upload_id': UPLOAD})
        INGEST.run(project, make_ctx(project))
        self.assertAlmostEqual(audio_io.duration(project / 'audio' / 'source.wav'), 15.0, delta=0.01)
        project = make_project(self.root / 'empty', audio={'upload_id': UPLOAD, 'start': 30.0})
        with self.assertRaisesRegex(ValueError, EMPTY):
            INGEST.run(project, make_ctx(project))
        self.assertFalse((project / 'audio' / 'source.wav').exists())
        project = make_project(self.root / 'missing', audio={'upload_id': 'e' * 32 + '.wav'})
        with self.assertRaisesRegex(ValueError, 'Your audio was not found'):
            INGEST.run(project, make_ctx(project))
        project = make_project(self.root / 'none')
        self.assertEqual(INGEST.run(project, make_ctx(project)), {})


class StemsStepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixtures = self.root / 'fixtures'
        fixtures.mkdir()
        self.vocals = synth.write_wav(fixtures / 'vocals.wav', tone(6, -12, 44100, stereo=True), 44100)
        self.music = synth.write_wav(fixtures / 'music.wav', tone(6, -14, 44100, f0=80, stereo=True), 44100)
        self.patches = [patch.object(stems_cache, 'CACHE_DIR', self.root / '.stems'),
                        patch.object(stems_runtime, 'python', return_value=sys.executable),
                        patch.object(stems_step, 'POLL_SECONDS', 0)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def project(self, name='p', fmt='auto', mix=None, start=0.0):
        project = make_project(self.root / name, audio={'upload_id': UPLOAD, 'start': start}, format=fmt)
        (project / 'audio').mkdir()
        synth.write_wav(project / 'audio' / 'mix44.wav', mix if mix is not None else tone(6, -12, 44100, stereo=True), 44100)
        return project

    def test_separates_through_the_runner_and_links_the_stems(self):
        project = self.project()
        fake = FakeStems(self.vocals, self.music)
        outputs = STEMS.run(project, make_ctx(project, stems=fake))
        self.assertEqual(sorted(outputs), ['stems/music.wav', 'stems/stems.json', 'stems/vocals.wav'])
        job = next(iter(fake.jobs.values()))
        self.assertEqual(job['cache_key'], UPLOAD)
        self.assertEqual(Path(job['source']), (project / 'audio' / 'mix44.wav').resolve())
        self.assertEqual(job['out_dir'], (self.root / '.stems' / UPLOAD).resolve())
        info = read(project, 'stems/stems.json')
        self.assertEqual((info['engine'], info['fallback'], info['cache_key']), ('htdemucs', None, UPLOAD))
        self.assertEqual(info['files'], {'mix': 'audio/mix44.wav', 'vocals': 'stems/vocals.wav', 'music': 'stems/music.wav'})
        self.assertTrue(info['song_like'])                  # music all the time, 2 dB under the voice
        self.assertIsNone(stems_cache.pending_job(UPLOAD))
        self.assertEqual(STEMS.inputs(project), STEMS.inputs(project))
        self.assertNotIn('retry', STEMS.inputs(project))

    def test_levels_tell_a_song_from_a_music_bed_and_plain_speech(self):
        folder = self.root / 'levels'
        folder.mkdir()
        voice = synth.write_wav(folder / 'v.wav', tone(10, -12), 8000)
        song = stem_levels(voice, synth.write_wav(folder / 'm1.wav', tone(10, -15, f0=90), 8000))
        self.assertEqual((song['song_like'], song['music_bed'], song['music_active']), (True, True, 1.0))
        bed = stem_levels(voice, synth.write_wav(folder / 'm2.wav', tone(10, -27, f0=90), 8000))
        self.assertEqual((bed['song_like'], bed['music_bed']), (False, True))
        self.assertAlmostEqual(bed['music_minus_vocals_db'], -15.0, delta=0.3)
        plain = stem_levels(voice, synth.write_wav(folder / 'm3.wav', tone(10, -60, f0=90), 8000))
        self.assertEqual((plain['song_like'], plain['music_bed'], plain['music_active']), (False, False, 0.0))

    def test_a_job_left_by_an_earlier_run_is_adopted_not_submitted_again(self):
        project = self.project()
        fake = FakeStems(self.vocals, self.music, instant=False)
        polls = []
        with self.assertRaises(InterruptedError):
            STEMS.run(project, make_ctx(project, stems=fake, cancelled=lambda: polls.append(1) or True))
        self.assertEqual(len(fake.jobs), 1)
        self.assertIsNotNone(stems_cache.pending_job(UPLOAD))
        fake.tick()
        STEMS.run(project, make_ctx(project, stems=fake))
        self.assertEqual(len(fake.jobs), 1)
        self.assertEqual(read(project, 'stems/stems.json')['engine'], 'htdemucs')

    def test_a_job_ido_cancelled_is_never_enqueued_again(self):
        project = self.project()
        fake = FakeStems(self.vocals, self.music, instant=False)
        events = []
        with patch.object(stems_step.time, 'sleep', lambda s: [fake.cancel(j) for j in list(fake.jobs)]):
            outputs = STEMS.run(project, make_ctx(project, stems=fake, events=events))
        self.assertEqual(list(outputs), ['stems/stems.json'])
        info = read(project, 'stems/stems.json')
        self.assertEqual((info['engine'], info['fallback'], info['files']['vocals']), ('none', 'cancelled', None))
        self.assertTrue(stems_cache.cancelled(UPLOAD))
        self.assertTrue(events)
        before = STEMS.inputs(project)
        self.assertEqual(before['retry'], {'tools_ready': True, 'cached': False, 'cancelled': True})
        STEMS.run(project, make_ctx(project, stems=fake))
        self.assertEqual(len(fake.jobs), 1)                  # no new job
        stems_cache.clear_cancelled(UPLOAD)                  # "Separate again"
        self.assertNotEqual(STEMS.inputs(project), before)
        fake.instant = True
        STEMS.run(project, make_ctx(project, stems=fake))
        self.assertEqual(len(fake.jobs), 2)
        self.assertEqual(read(project, 'stems/stems.json')['fallback'], None)

    def test_failed_separation_takes_the_fallback(self):
        project = self.project()

        class Failing(FakeStems):
            def status(self, job_id):
                return {**super().status(job_id), 'status': 'failed'}

        fake = Failing(self.vocals, self.music, instant=False)
        STEMS.run(project, make_ctx(project, stems=fake))
        self.assertEqual(read(project, 'stems/stems.json')['fallback'], 'failed')
        self.assertFalse((project / 'stems' / 'vocals.wav').exists())

    def test_not_installed_speech_falls_back_and_music_blocks(self):
        fake = FakeStems(self.vocals, self.music)
        with patch.object(stems_runtime, 'python', return_value=None):
            project = self.project('speech', fmt='podcast_interview', mix=tone(6, -12, 44100, stereo=True))
            STEMS.run(project, make_ctx(project, stems=fake))
            info = read(project, 'stems/stems.json')
            self.assertEqual(info['fallback'], 'not_installed')
            self.assertFalse(info['song_like'])
            project = self.project('song', fmt='music_clip')
            with self.assertRaises(StepBlocked) as blocked:
                STEMS.run(project, make_ctx(project, stems=fake))
            self.assertEqual(blocked.exception.reason, 'audio_tools')
            self.assertIn('3.2 GB', blocked.exception.message)
            clicks = synth.click_track(125.145, 12.0, phase=0.25, sr=44100)
            project = self.project('auto', mix=np.stack([clicks, clicks], 1))
            with self.assertRaises(StepBlocked):              # auto format with a steady beat counts as a song
                STEMS.run(project, make_ctx(project, stems=fake))
        self.assertEqual(fake.jobs, {})


FAKE_SEPARATE = r'''
import json, sys, wave
from pathlib import Path
out = Path(sys.argv[2])
print(json.dumps({'stage': 'loading', 'message': 'Loading'}), flush=True)
print('a plain log line', flush=True)
print(json.dumps({'stage': 'separating', 'message': 'Separating'}), flush=True)
if 'fail' in sys.argv[1]:
    sys.exit(3)
for name in ('vocals', 'music'):
    with wave.open(str(out / f'{name}.wav'), 'wb') as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(44100); f.writeframes(b'\0\0\0\0' * 4410)
print(json.dumps({'stage': 'done', 'seconds': 0.1, 'device': 'cpu'}), flush=True)
'''


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = synth.write_wav(self.root / 'mix44.wav', tone(1, -12, 44100, stereo=True), 44100)

    def tearDown(self):
        self.temp.cleanup()

    def run_worker(self, source):
        updates = []
        request = {'kind': 'audio-stems', 'source': str(source), 'out_dir': str(self.root / 'out'), 'cache_key': 'k'}
        with patch.object(stems_runtime, 'python', return_value=sys.executable), \
                patch.object(stems_runtime, 'SEPARATE_SCRIPT', FAKE_SEPARATE):
            stems_worker.run(request, {'id': 'f' * 32, 'started_at': 1.0}, self.root, lambda **v: updates.append(v))
        return updates

    def test_worker_reports_stages_and_finishes_with_the_vocal_stem(self):
        updates = self.run_worker(self.source)
        self.assertEqual([u.get('stage') for u in updates], ['loading', 'loading', 'separating', 'complete'])
        final = updates[-1]
        self.assertEqual(final['status'], 'succeeded')
        self.assertEqual(final['output_path'], str(self.root / 'out' / 'vocals.wav'))
        self.assertEqual(final['audio_url'], f'/api/jobs/{"f" * 32}/audio')
        stems = json.loads((self.root / 'out' / 'stems.json').read_text(encoding='utf-8'))
        self.assertEqual((stems['engine'], stems['cache_key']), ('htdemucs', 'k'))

    def test_worker_failures(self):
        failing = synth.write_wav(self.root / 'fail.wav', tone(1, -12, 44100), 44100)
        with self.assertRaisesRegex(RuntimeError, 'a plain log line'):
            self.run_worker(failing)
        with patch.object(stems_runtime, 'python', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'not installed'):
                stems_worker.run({'source': str(self.source), 'out_dir': str(self.root)}, {'id': 'x'}, self.root,
                                 lambda **v: None)

    def test_production_runner_uses_the_internal_queue_kind(self):
        calls = []
        with patch('backend.server.enqueue_internal', side_effect=lambda kind, data: calls.append((kind, data)) or {'id': 'j1'}), \
                patch('backend.server.read_job', return_value={'id': 'j1', 'status': 'running', 'output_path': 'x'}):
            runner = stems_worker.ProductionStems()
            self.assertEqual(runner.separate(self.source, self.root / 'out', 'k'), 'j1')
            self.assertEqual(runner.status('j1')['status'], 'running')
            self.assertNotIn('output_path', runner.status('j1'))
        self.assertEqual(calls, [('audio-stems', {'source': str(self.source.resolve()),
                                                  'out_dir': str((self.root / 'out').resolve()), 'cache_key': 'k'})])

    def test_a_job_deleted_from_the_queue_is_submitted_again(self):
        from fastapi import HTTPException
        with patch('backend.server.read_job', side_effect=HTTPException(404, 'Generation not found.')):
            with self.assertRaises(KeyError):
                stems_worker.ProductionStems().status('a' * 32)


if __name__ == '__main__':
    unittest.main()
