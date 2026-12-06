import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend import server, worker
from backend.portrait_settings import AUDIO_KINDS, PORTRAIT_KINDS

DATA = {'source': 'C:/data/director/p/audio/mix44.wav', 'out_dir': 'C:/data/director/.stems/k', 'cache_key': 'k'}


class KindWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'jobs').mkdir()
        self.patch = patch.multiple(server, DATA_DIR=self.root, JOBS_DIR=self.root / 'jobs', pending_jobs=[],
                                    queue_paused=True, active_job=None)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_kind_lists(self):
        self.assertIn('audio-stems', AUDIO_KINDS)
        self.assertNotIn('audio-stems', PORTRAIT_KINDS)

    def test_enqueue_internal_queues_a_job_like_queue_portrait(self):
        job = server.enqueue_internal('audio-stems', DATA)
        saved = server.read_job(job['id'])
        self.assertEqual({k: saved[k] for k in ('kind', 'status', 'message', 'stage', 'seed', 'rewritten_prompt', 'step', 'total_steps')},
                         {'kind': 'audio-stems', 'status': 'queued', 'message': 'Waiting in queue', 'stage': 'queued', 'seed': 0,
                          'rewritten_prompt': '', 'step': 0, 'total_steps': 0})
        self.assertEqual(saved['request'], {**DATA, 'kind': 'audio-stems', 'execution': 'local'})
        request = json.loads((self.root / 'jobs' / job['id'] / 'request.json').read_text(encoding='utf-8'))
        self.assertEqual(request, saved['request'])
        self.assertEqual(server.pending_jobs, [job['id']])                    # paused queue: it waits its turn
        self.assertEqual(json.loads((self.root / 'queue-state.json').read_text(encoding='utf-8'))['pending'], [job['id']])
        self.assertNotIn('output_path', job)

    def test_no_image_models_are_prepared(self):
        with patch.object(server.models, 'required_image', side_effect=AssertionError('no models')), \
                patch.object(server.models, 'required_video', side_effect=AssertionError('no models')):
            self.assertIsNone(server.prepare_job_models('f' * 32, {'kind': 'audio-stems', **DATA}))

    def test_retry_enqueues_the_same_separation(self):
        job = server.enqueue_internal('audio-stems', DATA)
        status = server.read_job(job['id'])
        status.update(status='failed', message='Voice separation failed')
        (self.root / 'jobs' / job['id'] / 'status.json').write_text(json.dumps(status), encoding='utf-8')
        again = server.retry_job(job['id'])
        self.assertNotEqual(again['id'], job['id'])
        self.assertEqual(server.read_job(again['id'])['request'], {**DATA, 'kind': 'audio-stems', 'execution': 'local'})
        self.assertEqual(server.pending_jobs, [job['id'], again['id']])

    def test_stems_jobs_stay_out_of_the_gallery(self):
        job = server.enqueue_internal('audio-stems', DATA)
        status = server.read_job(job['id'])
        status.update(status='succeeded', output_path=str(self.root / 'vocals.wav'))
        (self.root / 'jobs' / job['id'] / 'status.json').write_text(json.dumps(status), encoding='utf-8')
        with patch.object(server.models, 'catalog', return_value=[]):
            self.assertEqual(server.library_jobs('all', ''), [])

    def test_worker_dispatches_to_the_stems_worker(self):
        request, job, directory = {'kind': 'audio-stems', **DATA}, {'id': 'a' * 32}, self.root / 'job'
        calls = []
        with patch.multiple(worker, request=request, job=job, directory=directory, update=lambda **values: None),                 patch('backend.director.analysis.stems_worker.run', lambda *args: calls.append(args)),                 patch('backend.portrait_worker.run', side_effect=AssertionError('not a portrait job')):
            worker.run()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:3], (request, job, directory))


if __name__ == '__main__':
    unittest.main()
