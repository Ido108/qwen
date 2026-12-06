"""Kie.ai video models: key, API answers, uploads, jobs and the catalog, against a fake Kie (no real calls, no spending)."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
import wave
from unittest.mock import patch

temporary = tempfile.TemporaryDirectory(prefix='qwen-kie-tests-')
os.environ.setdefault('QWEN_DATA_DIR', temporary.name)
FIXTURE = Path(__file__).parent / 'fixtures' / 'kie' / 'catalog.json'
os.environ['QWEN_KIE_CATALOG'] = str(FIXTURE)

import httpx

from backend import common, kie, kie_catalog, kie_jobs

KEY = 'test-key-123456'


def make_video(path: Path, seconds=1, audio=False):
    import av
    import numpy as np
    with av.open(str(path), 'w') as media:
        stream = media.add_stream('libx264', rate=8)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        for index in range(8 * seconds):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), index * 20, np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                media.mux(packet)
        for packet in stream.encode():
            media.mux(packet)
    return path


def make_wav(path: Path, seconds=1):
    with wave.open(str(path), 'wb') as sound:
        sound.setnchannels(1); sound.setsampwidth(2); sound.setframerate(16000)
        sound.writeframes(b'\0\1' * 16000 * seconds)
    return path


class FakeKie:
    """createTask, recordInfo (waiting, generating, then success or fail), credit, upload and the result file."""
    def __init__(self, result: bytes = b'', states=('waiting', 'generating', 'success'), fail='', result_name='out.mp4'):
        self.result, self.states, self.fail, self.result_name = result, list(states), fail, result_name
        self.created, self.uploads, self.polls, self.headers = [], 0, 0, []

    def __call__(self, request: httpx.Request):
        path = request.url.path
        self.headers.append(request.headers.get('authorization'))
        if path.endswith('/api/v1/jobs/createTask'):
            self.created.append(json.loads(request.content))
            return httpx.Response(200, json={'code': 200, 'msg': 'success', 'data': {'taskId': 'task-1'}})
        if path.endswith('/api/v1/jobs/recordInfo'):
            state = self.states[min(self.polls, len(self.states) - 1)]
            self.polls += 1
            data = {'taskId': 'task-1', 'state': state, 'creditsConsumed': 315 if state == 'success' else 0}
            if state == 'success':
                data['resultJson'] = json.dumps({'resultUrls': [f'https://tempfile.example/{self.result_name}']})
            if state == 'fail':
                data.update(failCode='400', failMsg=self.fail)
            return httpx.Response(200, json={'code': 200, 'msg': 'success', 'data': data})
        if path.endswith('/api/v1/chat/credit'):
            return httpx.Response(200, json={'code': 200, 'msg': 'success', 'data': 1234.5})
        if path.endswith('/api/file-stream-upload'):
            self.uploads += 1
            return httpx.Response(200, json={'success': True, 'code': 200, 'msg': 'File upload successful',
                                             'data': {'downloadUrl': f'https://tempfile.redpandaai.co/qwen/{self.uploads}'}})
        if request.url.host == 'tempfile.example':
            return httpx.Response(200, content=self.result)
        return httpx.Response(404)


class KieTestCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.root = root
        for name in ('uploads', 'uploads/videos', 'uploads/audio', 'jobs', 'out', 'auth'):
            (root / name).mkdir(parents=True, exist_ok=True)
        self.patches = [patch.object(common, 'UPLOADS_DIR', root / 'uploads'),
                        patch.object(common, 'VIDEO_UPLOADS_DIR', root / 'uploads/videos'),
                        patch.object(common, 'AUDIO_UPLOADS_DIR', root / 'uploads/audio'),
                        patch.object(kie, 'KEY_FILE', root / 'auth/kie.dpapi'),
                        patch.object(kie, 'UPLOADS_FILE', root / 'kie-uploads.json'),
                        patch.object(kie, '_sleep', lambda seconds: None),
                        patch.object(kie_jobs, 'POLL_FIRST', 0.01), patch.object(kie_jobs, 'POLL_MAX', 0.01),
                        patch.dict(os.environ, {'KIE_API_KEY': KEY})]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        kie.TRANSPORT = None
        self.folder.cleanup()

    def fake(self, **options):
        fake = FakeKie(**options)
        kie.TRANSPORT = httpx.MockTransport(fake)
        return fake

    def image(self, name='face.png'):
        from PIL import Image
        Image.new('RGB', (32, 32), 'red').save(self.root / 'uploads' / name)
        return name

    def video(self, name='a' * 32 + '.mp4', **options):
        make_video(self.root / 'uploads/videos' / name, **options)
        return name

    def job(self, model_id, values, **status):
        job_id = os.urandom(16).hex()
        directory = self.root / 'jobs' / job_id
        directory.mkdir()
        request = {'kind': 'kie-video', 'model_id': model_id, 'values': values, 'output_dir': str(self.root / 'out'), 'prompt': ''}
        common.write_json(directory / 'request.json', request)
        common.write_json(directory / 'status.json', {'id': job_id, 'kind': 'kie-video', 'status': 'running', 'stage': 'uploading',
                                                      'created_at': time.time(), 'started_at': time.time(), 'request': request, **status})
        return job_id

    def status(self, job_id):
        return common.read_json(self.root / 'jobs' / job_id / 'status.json')


class KeyAndApiTests(KieTestCase):
    @unittest.skipUnless(os.name == 'nt', 'DPAPI is Windows only')
    def test_key_is_saved_encrypted_and_removed(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('KIE_API_KEY')
            self.assertEqual(kie.key(), '')
            kie.save_key(' saved-key ')
            self.assertNotIn(b'saved-key', kie.KEY_FILE.read_bytes())
            self.assertEqual(kie.key(), 'saved-key')
            kie.save_key('')
            self.assertFalse(kie.KEY_FILE.exists())
            self.assertEqual(kie.key(), '')

    def test_env_key_wins_and_goes_only_into_the_header(self):
        fake = self.fake()
        self.assertEqual(kie.balance(), 1234.5)
        self.assertEqual(fake.headers, [f'Bearer {KEY}'])

    def test_codes_become_messages_about_the_task(self):
        cases = {401: 'The Kie.ai key was not accepted. Check it in Settings.', 402: 'Not enough Kie.ai credits.',
                 422: 'duration must be between 4 and 30', 500: kie.GENERIC, 501: kie.GENERIC, 455: kie.GENERIC}
        for code, message in cases.items():
            kie.TRANSPORT = httpx.MockTransport(lambda r, code=code: httpx.Response(200, json={'code': code, 'msg': 'duration must be between 4 and 30'}))
            with self.assertRaises(kie.KieError) as caught:
                kie.create('m', {})
            self.assertEqual(str(caught.exception), message)
            self.assertNotIn(KEY, str(caught.exception))

    def test_no_key_asks_for_one(self):
        os.environ.pop('KIE_API_KEY')
        with self.assertRaises(kie.KieError) as caught:
            kie.balance()
        self.assertIn('Settings', str(caught.exception))

    def test_rate_limit_waits_and_sends_again(self):
        answers = iter([{'code': 429, 'msg': 'slow down'}] * 2 + [{'code': 200, 'data': {'taskId': 't'}}])
        kie.TRANSPORT = httpx.MockTransport(lambda r: httpx.Response(200, json=next(answers)))
        self.assertEqual(kie.create('m', {}), 't')
        kie.TRANSPORT = httpx.MockTransport(lambda r: httpx.Response(200, json={'code': 429}))
        with self.assertRaises(kie.KieError) as caught:
            kie.create('m', {})
        self.assertIn('busy', str(caught.exception))

    def test_callback_only_for_models_that_require_it(self):
        sent = []
        kie.TRANSPORT = httpx.MockTransport(lambda r: sent.append(json.loads(r.content)) or httpx.Response(200, json={'code': 200, 'data': {'taskId': 't'}}))
        kie.create('kling-3.0/motion-control', {})
        kie.create('video/upscale', {})
        self.assertEqual(sent[0]['callBackUrl'], kie.PLACEHOLDER_CALLBACK)
        self.assertNotIn('callBackUrl', sent[1])

    def test_offline_is_a_plain_message(self):
        def refuse(request):
            raise httpx.ConnectError('refused', request=request)
        kie.TRANSPORT = httpx.MockTransport(refuse)
        with self.assertRaises(kie.KieError) as caught:
            kie.record('x')
        self.assertEqual(str(caught.exception), kie.OFFLINE)

    def test_upload_is_cached_for_twenty_hours(self):
        fake = self.fake()
        path = self.root / 'uploads' / self.image()
        first = kie.upload(path)
        self.assertEqual(kie.upload(path), first)
        self.assertEqual(fake.uploads, 1)
        saved = json.loads(kie.UPLOADS_FILE.read_text())
        for item in saved.values():
            item['at'] -= 21 * 3600
        kie.UPLOADS_FILE.write_text(json.dumps(saved))
        self.assertNotEqual(kie.upload(path), first)
        self.assertEqual(fake.uploads, 2)


class JobTests(KieTestCase):
    def test_video_job_uploads_creates_polls_and_saves(self):
        fake = self.fake(result=make_video(self.root / 'result.mp4').read_bytes())
        image = self.image()
        job_id = self.job('kie:bytedance/seedance-2-5', {'_scenario': 'first_frame', 'prompt': 'A dog runs', 'first_frame_url': image, 'resolution': '480p'})
        kie_jobs.run(job_id, self.root / 'jobs')
        status = self.status(job_id)
        self.assertEqual(status['status'], 'succeeded', status.get('message'))
        self.assertEqual(status['remote_id'], 'task-1')
        self.assertEqual(status['credits'], 315)
        self.assertEqual((status['width'], status['height']), (64, 48))
        self.assertTrue(Path(status['output_path']).is_file())
        self.assertTrue((self.root / 'jobs' / job_id / 'poster.png').is_file())
        self.assertEqual(fake.created, [{'model': 'bytedance/seedance-2-5', 'input': {
            'prompt': 'A dog runs', 'first_frame_url': 'https://tempfile.redpandaai.co/qwen/1', 'resolution': '480p'}}])
        self.assertGreaterEqual(fake.polls, 3)
        self.assertNotIn(KEY, json.dumps(status))

    def test_failed_task_shows_kie_reason(self):
        self.fake(states=('waiting', 'fail'), fail='The prompt was blocked by content moderation.')
        job_id = self.job('kie:bytedance/seedance-2-5', {'prompt': 'x'})
        kie_jobs.run(job_id, self.root / 'jobs')
        status = self.status(job_id)
        self.assertEqual((status['status'], status['message']), ('failed', 'The prompt was blocked by content moderation.'))

    def test_audio_result_is_saved_and_put_on_the_source_video(self):
        sound = make_wav(self.root / 'sound.wav').read_bytes()
        self.fake(result=sound, result_name='sound.wav')
        video = self.video()
        job_id = self.job('kie:bytedance/seed-audio-1-5-video-to-audio', {'prompt': 'She says "hello"', 'video_url': video})
        kie_jobs.run(job_id, self.root / 'jobs')
        status = self.status(job_id)
        self.assertEqual(status['status'], 'succeeded', status.get('message'))
        self.assertTrue(status['has_audio'])
        self.assertTrue(status['output_path'].endswith('.mp4'))
        self.assertTrue(Path(status['audio_path']).is_file())
        self.assertTrue(status['audio_path'].endswith('.wav'))

    def test_restart_resumes_a_task_kie_already_has(self):
        fake = self.fake(result=make_video(self.root / 'result.mp4').read_bytes(), states=('generating', 'success'))
        job_id = self.job('kie:bytedance/seedance-2-5', {'prompt': 'x'}, remote_id='task-1', stage='generating')
        done = threading.Event()
        kie_jobs.resume(self.status(job_id), self.root / 'jobs', lambda finished: done.set())
        self.assertTrue(done.wait(20))
        self.assertEqual(self.status(job_id)['status'], 'succeeded')
        self.assertEqual(fake.created, [])

    def test_restart_without_task_fails_plainly(self):
        job_id = self.job('kie:bytedance/seedance-2-5', {'prompt': 'x'})
        kie_jobs.resume(self.status(job_id), self.root / 'jobs', lambda finished: None)
        status = self.status(job_id)
        self.assertEqual((status['status'], status['message']), ('failed', 'Stopped when Qwen closed.'))

    def test_cancel_stops_polling_and_stays_cancelled(self):
        fake = self.fake(states=('generating',))
        job_id = self.job('kie:bytedance/seedance-2-5', {'prompt': 'x'})
        done = threading.Event()
        kie_jobs.start(job_id, self.root / 'jobs', lambda finished: done.set())
        deadline = time.time() + 10
        while fake.polls < 2 and time.time() < deadline:
            time.sleep(0.02)
        kie_jobs.cancel(job_id, self.root / 'jobs')
        self.assertTrue(done.wait(10))
        polls = fake.polls
        time.sleep(0.1)
        self.assertEqual(fake.polls, polls)
        self.assertEqual(self.status(job_id)['status'], 'cancelled')
        self.assertNotIn(job_id, kie_jobs.running)


class CatalogTests(KieTestCase):
    def test_fixture_entries_are_valid(self):
        models = kie_catalog.catalog()
        self.assertEqual(len(models), 4)
        self.assertEqual(len({m['id'] for m in models}), 4)
        for item in models:
            self.assertEqual(kie_catalog.problems(item), [], item['id'])

    def test_real_catalog_entries_are_valid(self):
        real = kie_catalog.DEFAULT_PATH
        if not real.is_file():
            self.skipTest('reference/kie-video-catalog.json is not there yet')
        with patch.dict(os.environ, {'QWEN_KIE_CATALOG': str(real)}):
            models = kie_catalog.catalog()
            self.assertEqual(len({m['id'] for m in models}), len(models), 'ids repeat')
            found = [problem for item in models for problem in kie_catalog.problems(item)]
            self.assertEqual(found, [])

    def test_problems_are_found(self):
        item = json.loads(json.dumps(kie_catalog.entry('kie:video/upscale')))
        item['pages'].append('nowhere')
        item['fields'][1]['default'] = '8K'
        item['fields'].append({'key': 'x', 'label': 'X', 'type': 'integer', 'min': 1, 'max': 3, 'default': 9})
        found = ' '.join(kie_catalog.problems(item))
        for part in ('nowhere', "'8K'", 'outside'):
            self.assertIn(part, found)

    def test_validation(self):
        seedance = kie_catalog.entry('kie:bytedance/seedance-2-5')
        clean = kie_catalog.validate(seedance, {'_scenario': 'reference', 'prompt': 'x', 'first_frame_url': 'hidden.png', 'reference_image_urls': [],
                                                'resolution': '1080p', 'duration': '-1', 'generate_audio': False})
        self.assertEqual(clean, {'_scenario': 'reference', 'prompt': 'x', 'generate_audio': False, 'resolution': '1080p', 'duration': -1})
        self.assertNotIn('_scenario', kie_catalog.build_input(seedance, clean, lambda path: 'url'))
        for values, message in (({'resolution': '8k'}, 'Resolution'), ({'duration': 31}, 'Duration'),
                                ({'prompt': 'x' * 20481}, 'longer'), ({'generate_audio': 'yes'}, 'on or off'),
                                ({'_scenario': 'first_frame'}, 'First frame is required'),
                                ({'_scenario': 'first_frame', 'first_frame_url': 'missing.png'}, 'not found')):
            with self.assertRaises(ValueError) as caught:
                kie_catalog.validate(seedance, values)
            self.assertIn(message, str(caught.exception))
        reference = kie_catalog.entry('kie:fixture/reference-to-video')
        with self.assertRaisesRegex(ValueError, 'Reference images is required'):
            kie_catalog.validate(reference, {'prompt': 'x'})
        image = self.image()
        with self.assertRaisesRegex(ValueError, 'up to 3'):
            kie_catalog.validate(reference, {'prompt': 'x', 'image_urls': [image] * 4})
        # A field shown only for another scenario is not required and not sent.
        self.assertEqual(kie_catalog.validate(reference, {'prompt': 'x', 'image_urls': [image], 'first_frame_url': image}),
                         {'prompt': 'x', 'image_urls': [image]})
        self.assertEqual(kie_catalog.validate(reference, {'prompt': 'x', 'scenario': 'first_frame', 'image_urls': [image], 'first_frame_url': image}),
                         {'prompt': 'x', 'scenario': 'first_frame', 'first_frame_url': image})
        # Rows of a list field: each row checked, its files uploaded.
        make_wav(self.root / 'uploads/audio/voice.wav')
        values = {'prompt': 'x', 'image_urls': [image], 'voices': [{'name': 'Ann', 'audio_url': 'voice.wav'}]}
        clean = kie_catalog.validate(reference, values)
        self.assertEqual(kie_catalog.build_input(reference, clean, lambda path: 'https://u/' + path.name)['voices'],
                         [{'name': 'Ann', 'audio_url': 'https://u/voice.wav'}])
        with self.assertRaisesRegex(ValueError, 'Name is required'):
            kie_catalog.validate(reference, {**values, 'voices': [{'audio_url': 'voice.wav'}]})
        with self.assertRaisesRegex(ValueError, 'not valid JSON'):
            kie_catalog.validate(reference, {**values, 'voices': '[{'})


class EndpointTests(KieTestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from backend.server import app
        cls.client = TestClient(app)
        cls.headers = {'X-Studio-Token': cls.client.get('/api/config').json()['token']}

    def setUp(self):
        from backend import server
        super().setUp()
        server.recent_jobs.clear()  # jobs of other tests, in folders that are gone

    def test_generate_runs_beside_the_queue_and_retry_makes_a_new_job(self):
        from backend import server
        self.fake(result=make_video(self.root / 'result.mp4').read_bytes())
        with patch.object(server, 'JOBS_DIR', self.root / 'jobs'):
            body = {'model_id': 'kie:video/upscale', 'values': {'video_url': self.video(), 'resolution': '4K'}, 'output_dir': str(self.root / 'out')}
            response = self.client.post('/api/kie/generate', json=body, headers=self.headers)
            self.assertEqual(response.status_code, 202, response.text)
            job = response.json()
            self.assertEqual((job['kind'], job['status']), ('kie-video', 'running'))
            self.assertEqual(server.pending_jobs, [])
            deadline = time.time() + 20
            while job['id'] in kie_jobs.running and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(self.status(job['id'])['status'], 'succeeded')
            self.assertEqual(self.client.get(f'/api/jobs/{job["id"]}/video').status_code, 200)
            self.assertIn(job['id'], [j['id'] for j in self.client.get('/api/queue').json()['recent']])
            again = self.client.post(f'/api/jobs/{job["id"]}/retry', headers=self.headers)
            self.assertEqual(again.status_code, 202, again.text)
            self.assertNotEqual(again.json()['id'], job['id'])
            self.assertEqual(again.json()['request']['values'], job['request']['values'])
            while again.json()['id'] in kie_jobs.running and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(self.status(again.json()['id'])['status'], 'succeeded')

    def test_running_job_is_listed_and_can_be_cancelled(self):
        from backend import server
        self.fake(states=('generating',))
        with patch.object(server, 'JOBS_DIR', self.root / 'jobs'):
            job = self.client.post('/api/kie/generate', headers=self.headers,
                                   json={'model_id': 'kie:bytedance/seedance-2-5', 'values': {'prompt': 'x'}, 'output_dir': str(self.root / 'out')}).json()
            queue = self.client.get('/api/queue').json()
            self.assertIn(job['id'], [j['id'] for j in queue['cloud_jobs']], queue)
            self.assertEqual(self.client.post(f'/api/jobs/{job["id"]}/cancel', headers=self.headers).status_code, 200)
            deadline = time.time() + 10
            while job['id'] in kie_jobs.running and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(self.status(job['id'])['status'], 'cancelled')
            self.assertEqual(self.client.get('/api/queue').json()['cloud_jobs'], [])

    def test_bad_values_and_missing_key_are_refused(self):
        response = self.client.post('/api/kie/generate', headers=self.headers, json={'model_id': 'kie:video/upscale', 'values': {}})
        self.assertEqual((response.status_code, response.json()['detail']), (400, 'Video is required.'))
        os.environ.pop('KIE_API_KEY')
        with patch.object(kie, 'key', return_value=''):
            response = self.client.post('/api/kie/generate', headers=self.headers, json={'model_id': 'kie:video/upscale', 'values': {}})
            self.assertEqual(response.json()['detail'], 'Add your Kie.ai API key in Settings.')
            self.assertEqual(self.client.get('/api/kie/status').json(), {'ready': False, 'balance': None, 'error': ''})

    def test_status_and_catalog(self):
        self.fake()
        self.assertEqual(self.client.get('/api/kie/status').json(), {'ready': True, 'balance': 1234.5, 'error': ''})
        self.assertEqual(len(self.client.get('/api/kie/catalog').json()['models']), 4)


if __name__ == '__main__':
    unittest.main()
