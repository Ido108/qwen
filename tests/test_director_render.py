"""Render (design 12, 17, 18.2, 18.3): payloads, waves, the re-render policy, retries, user cancels, adoption on
resume, LoopbackJobApi, the step contract and delivery. FakeJobApi writes real MP4s; nothing uses the GPU."""
import os
import tempfile
from pathlib import Path
TEMP = Path(__file__).resolve().parents[1] / '.engine-tests' / 'director-tests'
TEMP.mkdir(parents=True, exist_ok=True)
if 'QWEN_TEST_DATA_DIR' not in os.environ:      # one data folder for every director test module, removed at exit
    _data = tempfile.TemporaryDirectory(prefix='data-', dir=TEMP)
    os.environ['QWEN_TEST_DATA_DIR'] = _data.name
os.environ['QWEN_DATA_DIR'] = os.environ['QWEN_TEST_DATA_DIR']
import json
import re
import unittest
from unittest.mock import patch
import httpx
import numpy as np
from scipy.io import wavfile
from backend.director import schemas
from backend.director.job_api import JobApiError, LoopbackJobApi
from backend.director.render import RenderBlocked, estimate, files, keyframes, pieces, status, submit, wait
from backend.director.steps import assemble as assemble_step, captions, deliver, qa as qa_step, redo, render
from backend.director.steps.base import Ctx, input_hash
from tests.director_fakes import FakeJobApi, FakeLlm, set_prompt, write_json, write_render_project

PARTS = [{'keep': 69, 'shots': 2}, {'keep': 92, 'shots': 3, 'section': 'chorus'}, {'keep': 52, 'shots': 2},
         {'keep': 69, 'shots': 2, 'engine': 't2v'}]


class RenderCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=TEMP)
        self.root = Path(self.folder.name)
        self.videos = self.root / 'videos'
        self.jobs = FakeJobApi(self.root / 'renders-out', videos=True)
        self.events = []
        for target, value in ((submit, 'videos_dir'), (estimate, 'speed_file')):
            patcher = patch.object(target, value, (lambda v=self.videos: v) if value == 'videos_dir'
                                   else (lambda r=self.root: r / '.speed.json'))
            patcher.start()
            self.addCleanup(patcher.stop)
        for module in (wait, keyframes):
            sleeper = patch.object(module, 'sleep', self.jobs.tick)
            sleeper.start()
            self.addCleanup(sleeper.stop)

    def tearDown(self):
        self.folder.cleanup()

    def project(self, parts=PARTS, **kwargs):
        return write_render_project(self.root / 'project', parts, **kwargs)

    def ctx(self, cancelled=lambda: False):
        return Ctx(llm=FakeLlm(), jobs=self.jobs, log=self.events.append, clock=lambda: self.jobs.now,
                   cancelled=cancelled)

    def history(self, p, index):
        return files.takes(p).get(str(index), [])


class PayloadTests(RenderCase):
    def test_ref2va_and_t2v_payloads_follow_the_design(self):
        p = self.project()
        ctx = self.ctx()
        submit.submit_take(p, ctx, 1, 'first')
        submit.submit_take(p, ctx, 3, 'first')
        ref, t2v = self.history(p, 1)[0], self.history(p, 3)[0]
        self.assertEqual((ref['kind'], ref['endpoint']), ('multi-reference', '/api/multi-reference/generate'))
        payload = ref['payload']
        self.assertEqual(payload['model_id'], 'h3-ref-base-int8')
        self.assertEqual(payload['image_labels'], ['characters'])
        self.assertEqual(payload['seed'], 20261206 + 1 * 10 + 1)
        self.assertEqual((payload['frames'], payload['fps'], payload['width'], payload['height']), (107, 24, 256, 256))
        self.assertIs(payload['randomize_seed'], False)
        self.assertIs(payload['audio_length'], False)
        self.assertEqual(payload['output_dir'], str(self.videos))
        self.assertRegex(payload['audio_guide'], r'^[0-9a-f]{32}\.wav$')
        self.assertEqual(payload['reference_images'], ref['ref_uploads'])
        self.assertEqual(ref['ref_files'], ['refs/lineup_test.png'])
        self.assertEqual(ref['final_prompt_hash'], files.script(p).parts[1].final_prompt_hash)
        self.assertEqual(t2v['kind'], 'video')
        self.assertEqual({k: t2v['payload'][k] for k in ('workflow', 'model_id', 'mode', 'first_frame', 'enhance')},
                         {'workflow': 'create', 'model_id': 'h3-int8', 'mode': 'text', 'first_frame': None,
                          'enhance': False})
        self.assertNotIn('reference_images', t2v['payload'])
        names = [u['name'] for u in self.jobs.uploads.values()]
        self.assertIn('Rooftop song part 02.wav', names)
        for take in (ref, t2v):
            schemas.Take.model_validate(take)

    def test_audio_piece_is_render_long_and_made_once(self):
        p = self.project()
        part = files.grid(p).parts[1]
        piece = pieces.audio_piece(p, part, 'music')
        rate, data = wavfile.read(piece)
        self.assertEqual((rate, data.shape[1]), (48000, 2))
        self.assertAlmostEqual(len(data) / rate, part.render / 24, delta=0.002)
        self.assertEqual(pieces.audio_piece(p, part, 'music'), piece)
        self.assertNotEqual(pieces.audio_piece(p, part, 'silence'), piece)
        self.assertEqual(np.abs(wavfile.read(pieces.audio_piece(p, part, 'silence'))[1]).max(), 0)

    def guided(self, fmt: str, turns=None, song_lines=None, words=None, audio: bool = True):
        """A one-part project (158 render frames, 6.58 s) of `fmt` over a steady 220 Hz mix, with its transcript."""
        p = self.project([{'keep': 154, 'shots': 1, 'kind': 'sung' if song_lines else 'speech'}], audio=audio)
        data = json.loads((p.root / 'input.json').read_text(encoding='utf-8'))
        data['format'] = fmt
        if not audio:
            data['options']['voice_mode'] = 'tts'
            from tests.director_fakes import write_wav
            write_wav(p.root / 'audio' / 'mix44.wav', 154 / 24)
        write_json(p.root / 'input.json', data)
        write_json(p.root / 'analysis' / 'words.json', {'duration': 6.6, 'words': words or []})
        write_json(p.root / 'analysis' / 'speakers.json', {'turns': turns or [], 'song_lines': song_lines or []})
        return p, files.grid(p).parts[0]

    def levels(self, p, part, source: str):
        """dB of the piece against the unchanged mix, per window of seconds."""
        rate, data = wavfile.read(pieces.audio_piece(p, part, source))
        def at(a, b):
            return 20 * np.log10(float(np.sqrt(np.mean(data[int(a * rate):int(b * rate)].astype(float) ** 2))) + 1e-9)
        full = at(5.9, 6.4) if source == 'music' else None
        return at, full

    def test_every_guide_is_the_full_song_with_nothing_lowered(self):
        """A sung lead, a choir and another singer: the music guide and each singer's guide are the same full mix."""
        lines = [{'start': 0.5, 'end': 1.5, 'voice': 'lead', 'n_words': 2, 'singer': 'S1'},
                 {'start': 2.0, 'end': 2.6, 'voice': 'choir', 'n_words': 2, 'singer': None},
                 {'start': 3.0, 'end': 4.0, 'voice': 'lead', 'n_words': 2, 'singer': 'S2'}]
        p, part = self.guided('music_clip', song_lines=lines)
        guide = pieces.audio_piece(p, part, 'mix')
        for source in ('music', 'speaker:S1', 'speaker:S2'):
            self.assertEqual(pieces.audio_piece(p, part, source), guide)
        at, _ = self.levels(p, part, 'music')
        for a, b in ((0.6, 1.4), (2.1, 2.5), (3.1, 3.9)):              # the voiced lines are as loud as the rest
            self.assertAlmostEqual(at(a, b) - at(4.5, 6.4), 0, delta=0.1, msg=(a, b))
        self.assertEqual(np.abs(wavfile.read(pieces.audio_piece(p, part, 'silence'))[1]).max(), 0)
        # a lip sync part hears the voice alone when the project has one, and the mix when it has none
        self.assertEqual(pieces.audio_piece(p, part, 'mix', voice_only=True), guide)
        from tests.director_fakes import write_wav
        write_wav(p.root / 'audio' / 'lead_voice.wav', 154 / 24)
        alone = pieces.audio_piece(p, part, 'mix', voice_only=True)
        self.assertNotEqual(alone, guide)
        self.assertEqual(pieces.audio_piece(p, part, 'mix'), guide)
        self.assertEqual(np.abs(wavfile.read(pieces.audio_piece(p, part, 'silence', voice_only=True))[1]).max(), 0)

    def test_the_voice_track_is_made_once_and_only_with_the_tool(self):
        from backend.director.render import voice_track
        p, _ = self.guided('music_clip')
        with patch.object(voice_track, 'tool', return_value=None):
            self.assertIsNone(voice_track.ensure(p))                  # no tool on this computer: the mix stays the guide
        from tests.director_fakes import write_wav
        write_wav(p.root / 'audio' / 'lead_voice.wav', 1.0)
        with patch.object(voice_track, 'tool', side_effect=AssertionError('the project has its voice file')):
            self.assertEqual(voice_track.ensure(p), p.root / 'audio' / 'lead_voice.wav')

    def test_no_guide_when_the_video_model_makes_the_sound(self):
        p = self.project(PARTS[:1], options={'voice_mode': 'model'}, audio=False)
        submit.submit_take(p, self.ctx(), 0, 'first')
        self.assertIsNone(self.history(p, 0)[0]['payload']['audio_guide'])


class ModelChoiceTests(RenderCase):
    def test_no_model_is_chosen_for_ido_and_the_render_asks(self):
        p = self.project(options={'ref_model': None, 't2v_model': None})
        with self.assertRaises(RenderBlocked) as caught:
            submit.submit_wave(p, self.ctx())
        self.assertEqual(caught.exception.reason, 'choose_model')
        self.assertIn('the video model for the parts with characters', caught.exception.message)
        self.assertIn('the video model for the parts without characters', caught.exception.message)
        self.assertEqual(self.jobs.jobs, {})

    def test_only_character_parts_need_only_the_reference_model(self):
        p = self.project(parts=PARTS[:3], options={'t2v_model': None})
        submit.submit_wave(p, self.ctx())
        self.assertEqual(len(self.jobs.jobs), 3)

    def test_keyframe_needs_the_image_and_the_video_model(self):
        p = self.project(options={'technique': 'keyframe', 'ref_model': None})
        with self.assertRaises(RenderBlocked) as caught:
            submit.submit_wave(p, self.ctx())
        self.assertEqual(caught.exception.message,
                         'Choose the image model for the first frames, then continue.')


class KeyframeTests(RenderCase):
    def test_each_part_starts_from_a_frame_the_image_model_drew_from_its_pictures(self):
        p = self.project(options={'technique': 'keyframe', 'image_model': 'uc-int8-convrot', 'ref_model': None})
        render.STEP.run(p, self.ctx())
        kinds = [self.jobs.jobs[j]['kind'] for j in self.jobs.order]
        self.assertEqual(kinds, ['image'] * 4 + ['video'] * 4)     # every frame first: the image model loads once
        images = {j: self.jobs.jobs[j]['request'] for j in self.jobs.order[:4]}
        drawn = keyframes._entries(p)
        for index in range(4):
            [take] = self.history(p, index)
            self.assertEqual(take['status'], 'succeeded')
            frame = drawn[str(index)]
            self.assertEqual(take['payload']['first_frame'], f'job-{frame["job_id"]}.png')
            self.assertEqual((take['payload']['mode'], take['payload']['model_id']), ('image', 'h3-int8'))
            self.assertNotIn('@Image', take['payload']['prompt'])
            request = images[frame['job_id']]
            self.assertEqual((request['model_id'], request['width'], request['height']), ('uc-int8-convrot', 256, 256))
            self.assertEqual(len(request['images']), 0 if index == 3 else 1)    # part 3 has no characters
        render.STEP.run(p, self.ctx())
        self.assertEqual(len(self.jobs.jobs), 8)                    # nothing is drawn or submitted twice

    def test_render_again_draws_a_new_frame(self):
        p = self.project(options={'technique': 'keyframe', 'image_model': 'uc-int8-convrot'})
        ctx = self.ctx()
        submit.submit_take(p, ctx, 0, 'first')
        first = keyframes._entries(p)['0']['job_id']
        submit.rerender(p, ctx, 0)
        second = keyframes._entries(p)['0']['job_id']
        self.assertNotEqual(first, second)
        self.assertEqual([t['payload']['first_frame'] for t in self.history(p, 0)],
                         [f'job-{first}.png', f'job-{second}.png'])

    def test_a_frame_that_fails_waits_for_ido_and_the_others_go_on(self):
        p = self.project(options={'technique': 'keyframe', 'image_model': 'uc-int8-convrot'})
        self.jobs.inject = ['failed']
        ctx = self.ctx()
        submit.submit_take(p, ctx, 0, 'first')
        self.assertEqual(self.history(p, 0), [])
        self.assertIn('needs_you', files.part_state(files.state(p), 0))
        submit.submit_take(p, ctx, 1, 'first')
        self.assertEqual(len(self.history(p, 1)), 1)

    def test_the_video_prompt_points_at_the_first_frame(self):
        text = ('Everyone is in the same style as the reference picture (@Image1). Shot 1: Lead Singer (number 1 in '
                '@Image1, the man with dark hair) walks. The woman from @Image1 waves.')
        self.assertEqual(keyframes.video_prompt(text),
                         'Everyone is in the same style as the first frame. Shot 1: Lead Singer (the man with dark '
                         'hair) walks. The woman from the first frame waves.')


class OwnFirstFrameTests(RenderCase):
    def test_keyframe_uses_idos_picture_and_draws_nothing_for_that_part(self):
        parts = [dict(PARTS[0], first_frame='mine.png'), PARTS[1]]
        p = self.project(parts, options={'technique': 'keyframe', 'image_model': 'uc-int8-convrot', 'ref_model': None})
        render.STEP.run(p, self.ctx())
        self.assertEqual([self.jobs.jobs[j]['kind'] for j in self.jobs.order].count('image'), 1)
        self.assertEqual(self.history(p, 0)[0]['payload']['first_frame'], 'mine.png')
        self.assertNotIn('0', keyframes._entries(p))

    def test_a_ref2va_part_opens_on_idos_picture_next_to_the_character_pictures(self):
        p = self.project([dict(PARTS[0], first_frame='mine.png'), PARTS[2]])
        render.STEP.run(p, self.ctx())
        first, second = self.history(p, 0)[0], self.history(p, 1)[0]
        self.assertEqual((first['kind'], first['payload']['first_frame']), ('multi-reference', 'mine.png'))
        self.assertTrue(first['payload']['reference_images'])
        self.assertNotIn('first_frame', second['payload'])


class WaveTests(RenderCase):
    def test_preview_order_first_last_and_the_first_chorus(self):
        p = self.project(PARTS + [{'keep': 52}])
        self.assertEqual(submit.preview_order(files.grid(p)), [0, 1, 4, 2, 3])

    def test_take_is_written_as_submitting_before_the_post(self):
        p = self.project(PARTS[:1])
        seen = []
        self.jobs.on_submit = lambda request: seen.append(self.history(p, 0)[-1])
        submit.submit_take(p, self.ctx(), 0, 'first')
        self.assertEqual(seen[0]['status'], 'submitting')
        self.assertIsNone(seen[0]['job_id'])
        self.assertEqual(seen[0]['payload']['seed'], 20261207)
        self.assertEqual(self.history(p, 0)[0]['status'], 'queued')

    def test_render_step_submits_every_part_at_once_and_waits(self):
        p = self.project()
        out = render.STEP.run(p, self.ctx())
        self.assertEqual([self.jobs.jobs[j]['request']['seed'] for j in self.jobs.order],
                         [20261207, 20261217, 20261237, 20261227])          # part 0, the chorus, the last part, 2
        for index in range(4):
            [take] = self.history(p, index)
            self.assertEqual(take['status'], 'succeeded')
            self.assertTrue(Path(take['video_path']).is_file())
        self.assertEqual(json.loads(out['renders/render.json'].read_text())['0'], {'take': 1, 'status': 'succeeded'})
        self.assertEqual(len([e for e in self.events if e['event'] == 'job_submitted']), 4)
        render.STEP.run(p, self.ctx())
        self.assertEqual(len(self.jobs.jobs), 4)                    # nothing is submitted twice

    def test_disk_space_blocks_before_submitting(self):
        p = self.project()
        with patch.object(submit, 'free_bytes', lambda folder: 10):
            with self.assertRaises(RenderBlocked) as caught:
                submit.submit_wave(p, self.ctx())
        self.assertEqual(caught.exception.reason, 'disk_space')
        self.assertEqual(self.jobs.jobs, {})

    def test_cloud_not_ready_blocks_and_submits_again_later(self):
        p = self.project(PARTS[:1])
        self.jobs.unavailable = 'Connect a RunPod video endpoint and network volume in Settings.'
        with self.assertRaises(RenderBlocked) as caught:
            render.STEP.run(p, self.ctx())
        self.assertEqual(caught.exception.reason, 'app_rendering_cloud')
        self.assertEqual(self.history(p, 0)[0]['status'], 'failed')
        self.jobs.unavailable = None
        render.STEP.run(p, self.ctx())
        self.assertEqual([t['status'] for t in self.history(p, 0)], ['failed', 'succeeded'])

    def test_a_refused_payload_waits_for_ido_and_the_others_go_on(self):
        p = self.project(PARTS[:2])
        real = self.jobs.submit_reference

        def refuse(payload):
            if payload['frames'] == 107:
                raise JobApiError(400, 'Image 2 is not selected. Add it or remove its mention.')
            return real(payload)
        with patch.object(self.jobs, 'submit_reference', refuse):
            render.STEP.run(p, self.ctx())
        self.assertEqual(self.history(p, 0)[0]['status'], 'succeeded')
        self.assertEqual(status.part_states(p)[1], 'needs_you')
        self.assertIn('Image 2', files.state(p)['parts']['1']['needs_you'])

    def test_pause_stops_at_a_safe_point_and_the_next_run_goes_on(self):
        p = self.project(PARTS[:2])
        with self.assertRaises(InterruptedError):
            render.STEP.run(p, self.ctx(cancelled=lambda: True))
        render.STEP.run(p, self.ctx())
        self.assertEqual(len(self.jobs.jobs), 2)

    def test_cancel_open_cancels_only_queued_and_running_jobs(self):
        p = self.project(PARTS[:2])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        cancelled = submit.cancel_open(p, ctx)
        self.assertEqual(sorted(cancelled), sorted(self.jobs.order))
        self.assertTrue(all(t['cancelled_by'] == 'director' for i in (0, 1) for t in self.history(p, i)))

    def test_run_again_after_a_project_cancel_renders_the_cancelled_parts(self):
        p = self.project(PARTS[:2])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        submit.cancel_open(p, ctx)
        render.STEP.run(p, ctx)
        for index in (0, 1):
            old, new = self.history(p, index)
            self.assertEqual((old['status'], new['status'], new['reason']), ('cancelled', 'succeeded', 'resubmit'))
        self.assertEqual(len(self.jobs.jobs), 4)

    def test_a_job_that_finished_before_the_cancel_is_kept(self):
        p = self.project(PARTS[:1])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        self.jobs.tick(), self.jobs.tick()          # finished in the queue, not polled yet
        self.assertEqual(submit.cancel_open(p, ctx), [])
        wait.poll_once(p, ctx)
        self.assertEqual(self.history(p, 0)[0]['status'], 'succeeded')


class PolicyTests(RenderCase):
    def test_changed_prompt_cancels_a_queued_job_but_keeps_running_and_finished_takes(self):
        p = self.project(PARTS[:3] + [{'keep': 52, 'pinned_take': 1}, {'keep': 52, 'validation_ok': False}])
        ctx = self.ctx()
        submit.submit_wave(p, ctx, [1])
        self.jobs.tick(), self.jobs.tick()           # part 1 finished
        submit.submit_wave(p, ctx, [0])
        self.jobs.tick()                             # part 0 running
        submit.submit_wave(p, ctx, [2])              # part 2 queued
        wait.poll_once(p, ctx)
        for index in (0, 1, 2, 3):
            set_prompt(p, index, f'STYLE. Shot 1: a new idea {index}. Cut to shot 2: more.')
        submitted = submit.submit_wave(p, ctx)
        self.assertEqual(submitted, [2])
        old, new = self.history(p, 2)
        self.assertEqual((old['status'], old['cancelled_by']), ('cancelled', 'director'))
        self.assertEqual((new['take'], new['seed'], new['status']), (2, 20261206 + 20 + 2, 'queued'))
        self.assertEqual(len(self.history(p, 0)), 1)
        self.assertEqual(len(self.history(p, 1)), 1)
        self.assertEqual(self.history(p, 3), [])     # pinned: never a new take
        self.assertEqual(self.history(p, 4), [])     # did not validate
        self.assertIn(old['job_id'], self.jobs.cancelled)

    def test_failure_retries_once_then_a_new_seed_then_needs_you(self):
        p = self.project(PARTS[:1])
        self.jobs.inject = ['failed'] * 4
        render.STEP.run(p, self.ctx())
        first, second = self.history(p, 0)
        self.assertEqual((first['status'], len(first['previous_job_ids'])), ('failed', 1))
        self.assertEqual((second['status'], len(second['previous_job_ids'])), ('failed', 1))
        self.assertEqual((first['seed'], second['seed']), (20261207, 20261208))
        self.assertEqual(len(self.jobs.jobs), 4)
        self.assertEqual(files.state(p)['parts']['0']['needs_you'], 'Out of memory.')
        self.assertEqual(status.part_states(p)[0], 'needs_you')

    def test_app_closed_is_retried_with_the_same_seed(self):
        p = self.project(PARTS[:1])
        self.jobs.inject = ['app_closed']
        render.STEP.run(p, self.ctx())
        [take] = self.history(p, 0)
        self.assertEqual(take['status'], 'succeeded')
        self.assertEqual(self.jobs.jobs[take['job_id']]['request']['seed'], take['seed'])
        self.assertEqual(take['previous_job_ids'], [self.jobs.order[0]])

    def test_a_server_error_while_polling_keeps_the_take_open(self):
        p = self.project(PARTS[:1])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        with patch.object(self.jobs, 'job', side_effect=JobApiError(500, 'Internal Server Error')):
            with self.assertRaises(JobApiError):
                wait.poll_once(p, ctx)
        self.assertEqual(self.history(p, 0)[0]['status'], 'queued')
        with patch.object(self.jobs, 'job', side_effect=JobApiError(404, 'Not found')):
            wait.update(p, ctx, 0, 1)
        self.assertEqual(self.history(p, 0)[0]['message'], wait.NOT_SAVED)

    def test_a_refused_retry_fails_the_take_and_a_new_seed_follows(self):
        p = self.project(PARTS[:1])
        self.jobs.inject = ['failed']
        with patch.object(self.jobs, 'retry', side_effect=JobApiError(400, 'Download the model first.')):
            render.STEP.run(p, self.ctx())
        first, second = self.history(p, 0)
        self.assertEqual((first['status'], first['message']), ('failed', 'Download the model first.'))
        self.assertEqual((second['reason'], second['status']), ('failure', 'succeeded'))

    def test_a_finished_job_whose_video_is_gone_gets_a_new_take(self):
        p = self.project(PARTS[:1])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        self.jobs.tick(), self.jobs.tick()
        with patch.object(self.jobs, 'video_path', side_effect=JobApiError(404, 'Saved video not found.')):
            wait.update(p, ctx, 0, 1)
        first, second = self.history(p, 0)
        self.assertEqual((first['status'], first['message']), ('failed', wait.NOT_SAVED))
        self.assertEqual((second['reason'], second['status']), ('failure', 'queued'))

    def test_an_old_failure_does_not_count_against_a_later_take(self):
        p = self.project(PARTS[:1])
        self.jobs.inject = ['failed', 'failed']
        render.STEP.run(p, self.ctx())                  # take 1 failed twice, take 2 succeeded
        self.assertEqual([t['status'] for t in self.history(p, 0)], ['failed', 'succeeded'])
        self.jobs.inject = ['failed', 'failed']
        submit.rerender(p, self.ctx(), 0)
        wait.wait_all(p, self.ctx())
        takes = self.history(p, 0)
        self.assertEqual([t['status'] for t in takes], ['failed', 'succeeded', 'failed', 'succeeded'])
        self.assertNotIn('needs_you', files.state(p)['parts'].get('0', {}))

    def test_a_queued_job_the_server_lost_is_replaced_on_a_prompt_change(self):
        p = self.project(PARTS[:1])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        set_prompt(p, 0, 'STYLE. Shot 1: a new idea. Cut to shot 2: more.')
        lost = self.history(p, 0)[0]['job_id']
        del self.jobs.jobs[lost]
        self.assertEqual(submit.submit_wave(p, ctx), [0])
        old, new = self.history(p, 0)
        self.assertEqual((old['status'], old['message'], new['reason']), ('failed', wait.NOT_SAVED, 'prompt'))
        self.assertEqual(submit.cancel_open(p, ctx), [new['job_id']])

    def test_cancel_open_marks_a_job_the_server_lost(self):
        p = self.project(PARTS[:1])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        lost = self.history(p, 0)[0]['job_id']
        del self.jobs.jobs[lost]
        with patch.object(self.jobs, 'cancel', side_effect=JobApiError(404, 'Not found')):
            self.assertEqual(submit.cancel_open(p, ctx), [lost])
        self.assertEqual(self.history(p, 0)[0]['cancelled_by'], 'director')

    def test_a_job_ido_cancelled_is_never_submitted_again_by_an_automatic_path(self):
        p = self.project(PARTS[:2])
        ctx = self.ctx()
        submit.submit_wave(p, ctx)
        self.jobs.cancel_by_user(self.history(p, 1)[0]['job_id'])
        render.STEP.run(p, ctx)
        take = self.history(p, 1)[0]
        self.assertEqual((take['status'], take['cancelled_by']), ('cancelled', 'user'))
        self.assertEqual(status.part_states(p)[1], 'cancelled')
        set_prompt(p, 1, 'STYLE. Shot 1: a changed idea. Cut to shot 2: more. Cut to shot 3: end.')
        render.STEP.run(p, ctx)                          # a new wave and a resume
        self.assertEqual(redo.candidates(p), [])         # QA redo skips it
        self.assertEqual(len(self.history(p, 1)), 1)
        submit.rerender(p, ctx, 1, 'try again')          # only Ido's Render again
        self.assertEqual(len(self.history(p, 1)), 2)


class ResumeTests(RenderCase):
    def crash_after_post(self, p):
        real = submit._post

        def post_then_crash(ctx, kind, payload):
            real(ctx, kind, payload)
            raise RuntimeError('the app closed')
        with patch.object(submit, '_post', post_then_crash):
            with self.assertRaises(RuntimeError):
                submit.submit_take(p, self.ctx(), 0, 'first')
        self.assertEqual(self.history(p, 0)[0]['status'], 'submitting')

    def test_a_take_cut_off_after_the_post_adopts_the_queued_job(self):
        p = self.project(PARTS[:1])
        self.crash_after_post(p)
        render.STEP.run(p, self.ctx())
        [take] = self.history(p, 0)
        self.assertEqual((take['job_id'], take['status']), (self.jobs.order[0], 'succeeded'))
        self.assertEqual(len(self.jobs.jobs), 1)
        self.assertTrue(any(e['event'] == 'take_adopted' for e in self.events))

    def test_a_finished_job_is_found_in_the_history(self):
        p = self.project(PARTS[:1])
        self.crash_after_post(p)
        self.jobs.tick(), self.jobs.tick()
        with patch.object(self.jobs, 'queue', lambda: {'paused': False, 'active': None, 'pending': [], 'recent': []}):
            render.STEP.run(p, self.ctx())
        self.assertEqual(self.history(p, 0)[0]['status'], 'succeeded')
        self.assertEqual(len(self.jobs.jobs), 1)

    def test_a_take_cut_off_before_the_post_is_submitted_once(self):
        p = self.project(PARTS[:1])
        with patch.object(submit, '_post', side_effect=RuntimeError('the app closed')):
            with self.assertRaises(RuntimeError):
                submit.submit_take(p, self.ctx(), 0, 'first')
        render.STEP.run(p, self.ctx())
        self.assertEqual(len(self.jobs.jobs), 1)
        self.assertEqual(self.history(p, 0)[0]['status'], 'succeeded')

    def test_a_resubmit_the_server_refuses_on_resume_waits_for_ido(self):
        p = self.project(PARTS[:1])
        with patch.object(submit, '_post', side_effect=RuntimeError('the app closed')):
            with self.assertRaises(RuntimeError):
                submit.submit_take(p, self.ctx(), 0, 'first')
        with patch.object(self.jobs, 'submit_reference', side_effect=JobApiError(400, 'Image 1 is missing.')):
            wait.poll_once(p, self.ctx())
        [take] = self.history(p, 0)
        self.assertEqual((take['status'], take['message']), ('failed', 'Image 1 is missing.'))
        self.assertEqual(status.part_states(p)[0], 'needs_you')
        self.assertEqual(self.jobs.jobs, {})


class LoopbackTests(unittest.TestCase):
    def api(self, handler, folder=None):
        client = httpx.Client(base_url='http://127.0.0.1:52817', transport=httpx.MockTransport(handler))
        return LoopbackJobApi('http://127.0.0.1:52817', 'session-token', download_dir=folder, client=client)

    def test_every_call_has_the_token_and_the_server_shapes(self):
        seen = []

        def handler(request):
            seen.append(request)
            path = request.url.path
            if path == '/api/uploads':
                return httpx.Response(200, json=[{'id': 'a' * 32 + '.png', 'name': 'x.png'}])
            if path == '/api/audio-uploads':
                return httpx.Response(200, json={'id': 'b' * 32 + '.wav', 'name': 'p.wav', 'url': '/x'})
            if path.endswith('/generate') or path.endswith('/retry'):
                return httpx.Response(202, json={'id': 'c' * 32, 'status': 'queued'})
            if path == '/api/history':
                return httpx.Response(200, json=[{'id': 'd' * 32, 'q': request.url.params['kind']}])
            if path.endswith('/cancel'):
                return httpx.Response(409, json={'detail': 'This generation is no longer running.'})
            return httpx.Response(200, json={'id': 'e' * 32, 'status': 'running'})
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            picture, sound = Path(folder) / 'lineup.png', Path(folder) / 'piece.wav'
            picture.write_bytes(b'png'), sound.write_bytes(b'wav')
            api = self.api(handler)
            self.assertEqual(api.upload_image(picture)['id'], 'a' * 32 + '.png')
            self.assertEqual(api.upload_audio(sound, 'Song part 01.wav')['id'], 'b' * 32 + '.wav')
            self.assertEqual(api.submit_reference({'prompt': 'x'}), 'c' * 32)
            self.assertEqual(api.submit_video({'prompt': 'x'}), 'c' * 32)
            self.assertEqual(api.retry('c' * 32), 'c' * 32)
            api.cancel('c' * 32)                                     # 409 is ignored
            self.assertEqual(api.history('video')[0]['q'], 'video')
            self.assertEqual(api.job('e' * 32)['status'], 'running')
        self.assertTrue(all(r.headers['X-Studio-Token'] == 'session-token' for r in seen))
        self.assertIn(b'name="files"; filename="lineup.png"', seen[0].content)
        self.assertIn(b'name="file"; filename="Song part 01.wav"', seen[1].content)
        self.assertIn(b'Content-Type: audio/wav', seen[1].content)
        self.assertEqual(json.loads(seen[2].content), {'prompt': 'x'})
        self.assertEqual(seen[2].url.path, '/api/multi-reference/generate')
        self.assertEqual(seen[3].url.path, '/api/video/generate')

    def test_errors_carry_the_server_detail(self):
        api = self.api(lambda request: httpx.Response(503, json={'detail': 'Connect a RunPod video endpoint.'}))
        with self.assertRaises(JobApiError) as caught:
            api.submit_video({'prompt': 'x'})
        self.assertEqual((caught.exception.status, caught.exception.detail), (503, 'Connect a RunPod video endpoint.'))
        with self.assertRaises(JobApiError):
            api.cancel('c' * 32)

    def test_video_path_from_the_output_folder_or_downloaded(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            folder = Path(folder)
            job_id = 'f' * 32
            (folder / f'2026-12-06_10-00-00_{job_id[:8]}.video.mp4').write_bytes(b'part')
            api = self.api(lambda request: httpx.Response(200, content=b'mp4 bytes'), folder / 'dl')
            downloaded = api.video_path({'id': job_id, 'request': {'output_dir': str(folder)}})
            self.assertEqual((downloaded, downloaded.read_bytes()), (folder / 'dl' / f'{job_id}.mp4', b'mp4 bytes'))
            saved = folder / f'2026-12-06_10-00-00_{job_id[:8]}.mp4'
            saved.write_bytes(b'video')
            self.assertEqual(api.video_path({'id': job_id, 'request': {'output_dir': str(folder)}}), saved)


class StepContractTests(RenderCase):
    def test_steps_have_graph_names_and_stable_input_hashes(self):
        p = self.project(PARTS[:1])
        steps = [render.STEP, qa_step.STEP, redo.STEP, assemble_step.STEP, captions.STEP, deliver.STEP]
        self.assertEqual([s.name for s in steps], ['render', 'qa', 'redo', 'assemble', 'captions', 'deliver'])
        for step in steps:
            self.assertTrue(set(step.needs) <= set(schemas.STEP_NAMES), step.name)
            self.assertTrue(input_hash(step, p).startswith('sha256:'))
        self.assertFalse(captions.STEP.applies(p))
        before = input_hash(render.STEP, p)
        self.assertEqual(input_hash(render.STEP, p), before)
        set_prompt(p, 0, 'STYLE. Shot 1: another idea. Cut to shot 2: more.')
        self.assertNotEqual(input_hash(render.STEP, p), before)

    def test_render_to_delivery_end_to_end(self):
        p = self.project()
        llm = FakeLlm(handler=lambda step, index, request: {'parts': [
            {'index': int(i), 'verdict': 'ok', 'severity': None, 'problems': [], 'fix': ''}
            for i in re.findall(r'^Part (\d+):', request['user'], re.M)]})
        ctx = Ctx(llm=llm, jobs=self.jobs, log=self.events.append, clock=lambda: 1765030000.0)
        for step in (render.STEP, qa_step.STEP, redo.STEP, assemble_step.STEP):
            step.run(p, ctx)
        out = deliver.STEP.run(p, ctx)
        final = json.loads(out['final/final.json'].read_text())
        self.assertEqual(final['frames'], sum(part['keep'] for part in PARTS))
        self.assertEqual(final['takes_used'], {'0': 1, '1': 1, '2': 1, '3': 1})
        copy = Path(final['copied_to'])
        self.assertEqual(copy.parent, self.videos)
        self.assertRegex(copy.name, r'^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_director_ab12cd\.mp4$')
        self.assertEqual(json.loads(copy.with_suffix('.json').read_text())['project_id'], p.id)
        self.assertEqual(status.part_states(p), {0: 'passed', 1: 'passed', 2: 'passed', 3: 'passed'})


if __name__ == '__main__':
    unittest.main()
