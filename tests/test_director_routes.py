"""The Director HTTP API (design 6, 18.2, 18.3): every endpoint shape, gates, 409 on a double run, since_revision,
messages, border moves, speaker merges, takes, cancel, and the activity field."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRATCH = REPO / '.engine-tests' / 'director-tests'
SCRATCH.mkdir(parents=True, exist_ok=True)
TEMP = tempfile.TemporaryDirectory(prefix='routes-', dir=SCRATCH)
os.environ.setdefault('QWEN_DATA_DIR', TEMP.name)

from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.director import pipeline, project as project_module, routes, runner
from backend.director.project import Project
from backend.director.schemas import ProjectView
from backend.director.steps.base import Ctx
from tests.director_fakes import FakeJobApi, FakeLlm
from tests.test_director_pipeline import Ticker

AUDIO = {'upload_id': '0' * 32 + '.wav', 'name': 'song.wav', 'start': 0, 'end': 12.0}


def eventually(check, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError('condition not reached')


MODELS = {'ref_model': 'h3-ref-base-int8', 't2v_model': 'h3-int8'}


class RouteCase(unittest.TestCase):
    def setUp(self):
        # The orchestrator is tested on the stub steps (small plans, no fixture answers); the real steps run end to
        # end in test_director_integration.
        pipeline.use_stubs(True)
        self.addCleanup(pipeline.use_stubs, False)
        folder = tempfile.TemporaryDirectory(prefix='case-', dir=SCRATCH)
        self.addCleanup(folder.cleanup)
        project_module.ROOT = Path(folder.name) / 'director'
        self.addCleanup(setattr, project_module, 'ROOT', None)
        self.jobs = FakeJobApi(Path(folder.name) / 'videos')
        self.llm = FakeLlm()
        runner.CTX_FACTORY = lambda project: Ctx(llm=self.llm, jobs=self.jobs)
        self.addCleanup(setattr, runner, 'CTX_FACTORY', None)
        self.ticker = Ticker(self.jobs)
        self.addCleanup(self.ticker.close)
        app = FastAPI()
        app.include_router(routes.router)
        self.client = TestClient(app)
        self.addCleanup(self.stop_all)

    def stop_all(self):
        for project_id in list(runner._runs):
            runner.stop(project_id, 'pause', wait=5)

    def create(self, **options) -> str:
        answer = self.client.post('/api/director/projects', json={'title': 'Night', 'brief': 'a night out', 'audio': AUDIO,
                                                                  'options': {**MODELS, **options}})
        self.assertEqual(answer.status_code, 201, answer.text)
        return answer.json()['id']

    def view(self, project_id, **params) -> dict:
        answer = self.client.get(f'/api/director/projects/{project_id}', params=params)
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()

    def run_to(self, project_id, state):
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/run', json={}).status_code, 202)
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], state)


class ProjectRouteTests(RouteCase):
    def test_create_list_get_and_delete(self):
        project_id = self.create()
        self.assertRegex(project_id, r'^d\d{8}-\d{6}-[0-9a-f]{6}$')
        listed = self.client.get('/api/director/projects').json()['projects']
        self.assertEqual([(p['id'], p['state'], p['format']) for p in listed], [(project_id, 'draft', 'auto')])
        view = self.view(project_id)
        ProjectView.model_validate(view)
        self.assertEqual((view['state'], view['stop_after'], view['parts'], view['analysis']), ('draft', 'never', [], None))
        self.assertEqual(self.client.delete(f'/api/director/projects/{project_id}').json(), {'ok': True})
        self.assertEqual(self.client.get(f'/api/director/projects/{project_id}').status_code, 404)
        self.assertTrue(any((project_module.root() / '.trash').iterdir()))

    def test_unknown_or_malformed_ids_are_not_saved(self):
        for project_id in ('d20990101-000000-abcdef', 'x', 'D20990101-000000-abcdef'):
            answer = self.client.get(f'/api/director/projects/{project_id}')
            self.assertEqual((answer.status_code, answer.json()['detail']), (404, 'This project is not saved.'))

    def test_since_revision_answers_204_until_anything_is_written(self):
        project_id = self.create()
        revision = self.view(project_id)['revision']
        answer = self.client.get(f'/api/director/projects/{project_id}', params={'since_revision': revision})
        self.assertEqual((answer.status_code, answer.content), (204, b''))
        Project.open(project_id).add_message('user', 'hello')
        self.assertEqual(self.client.get(f'/api/director/projects/{project_id}', params={'since_revision': revision}).status_code, 200)

    def test_patch_merges_partial_options_and_rejects_bad_values(self):
        project_id = self.create()
        view = self.client.patch(f'/api/director/projects/{project_id}', json={'title': 'Day', 'options': {'content_level': 'clean'}}).json()
        self.assertEqual((view['title'], view['input']['options']['content_level'], view['input']['options']['width']), ('Day', 'clean', 1344))
        answer = self.client.patch(f'/api/director/projects/{project_id}', json={'options': {'content_level': 'loud'}})
        self.assertEqual(answer.status_code, 400)
        self.assertEqual(self.view(project_id)['input']['options']['content_level'], 'clean')

    def test_run_to_the_end_and_a_second_run_while_running_is_409(self):
        project_id = self.create()
        self.ticker.paused.set()
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/run', json={}).status_code, 202)
        answer = self.client.post(f'/api/director/projects/{project_id}/run', json={})
        self.assertEqual(answer.status_code, 409)
        self.ticker.paused.clear()
        runner.wait(project_id)
        view = self.view(project_id, full='true')
        self.assertEqual(view['state'], 'done')
        self.assertTrue(view['parts'] and all(p['state'] == 'passed' for p in view['parts']))
        self.assertTrue(view['analysis']['words'])
        self.assertIsNone(self.view(project_id)['analysis']['words'])
        self.assertEqual(view['estimate']['render_frames'], sum(p['render'] for p in view['parts']))
        steps = {s['name']: s['state'] for s in view['steps']}
        self.assertEqual(steps['render'], 'done')

    def test_gates_approve_and_a_patch_that_removes_the_gate(self):
        project_id = self.create(stop_after='analysis')
        self.run_to(project_id, 'waiting')
        self.assertEqual(self.view(project_id)['waiting_for'], 'review_cast')
        answer = self.client.post(f'/api/director/projects/{project_id}/approve', json={'gate': 'review_cast'})
        self.assertEqual(answer.json(), {'state': 'running'})
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['waiting_for'], 'approve_render')
        self.assertTrue(self.view(project_id)['cast']['confirmed_by_user'])
        self.client.patch(f'/api/director/projects/{project_id}', json={'stop_after': 'never'})
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], 'done')

    def test_blocked_without_a_model_then_continue(self):
        self.llm._connected = {role: False for role in self.llm._connected}
        project_id = self.create()
        self.run_to(project_id, 'blocked')
        self.assertEqual(self.view(project_id)['blocked']['reason'], 'connect_llm')
        self.llm._connected = {role: True for role in self.llm._connected}
        self.run_to(project_id, 'done')
        self.assertIsNone(self.view(project_id)['blocked'])

    def test_pause_and_cancel(self):
        project_id = self.create()
        self.ticker.paused.set()
        self.client.post(f'/api/director/projects/{project_id}/run', json={})
        eventually(lambda: len(self.jobs.order) >= 1)
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/pause', json={}).json(), {'state': 'paused'})
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], 'paused')
        self.assertEqual(self.jobs.cancelled, [])                 # pausing never cancels jobs
        answer = self.client.post(f'/api/director/projects/{project_id}/cancel', json={'cancel_jobs': True}).json()
        self.assertEqual(answer['state'], 'cancelled')
        self.assertEqual(sorted(answer['cancelled_jobs']), sorted(self.jobs.cancelled))
        self.assertTrue(answer['cancelled_jobs'])
        takes = [t for items in Project.open(project_id).takes().values() for t in items]
        self.assertTrue(all(t['cancelled_by'] == 'director' for t in takes if t['job_id'] in answer['cancelled_jobs']))

    def test_activity_counts_running_projects_only(self):
        project_id = self.create()
        self.ticker.paused.set()
        self.client.post(f'/api/director/projects/{project_id}/run', json={})
        eventually(lambda: runner.activity()['running'] == 1)
        found = runner.activity()['projects'][0]
        self.assertEqual((found['id'], found['title']), (project_id, 'Night'))
        self.ticker.paused.clear()
        runner.wait(project_id)
        self.assertEqual(runner.activity(), {'running': 0, 'projects': []})

    def test_events(self):
        project_id = self.create()
        self.run_to(project_id, 'done')
        answer = self.client.get(f'/api/director/projects/{project_id}/events').json()
        self.assertEqual(answer['next'], len(answer['events']))
        self.assertTrue(any(e.get('step') == 'transcribe' for e in answer['events']))
        later = self.client.get(f'/api/director/projects/{project_id}/events', params={'after': answer['next']}).json()
        self.assertEqual((later['events'], later['next']), ([], answer['next']))


class EditRouteTests(RouteCase):
    def done_project(self, **options) -> str:
        project_id = self.create(**options)
        self.run_to(project_id, 'waiting' if options.get('stop_after') == 'plan' else 'done')
        return project_id

    def test_messages_with_parts_rewrite_those_parts_and_whole_piece_notes_wait(self):
        project_id = self.done_project(stop_after='plan')
        answer = self.client.post(f'/api/director/projects/{project_id}/messages', json={'text': 'Make it rain.', 'parts': None})
        self.assertEqual(answer.status_code, 202)
        message = answer.json()['message']
        project = Project.open(project_id)
        self.assertEqual([m.id for m in project.pending_notes()], [message['id']])
        self.assertEqual(project.chat()[-1].text, 'Saved for the next writing.')
        answer = self.client.post(f'/api/director/projects/{project_id}/messages', json={'text': 'On a beach.', 'parts': [0, 1]})
        self.assertEqual(answer.status_code, 202)
        runner.wait(project_id)
        project = Project.open(project_id)
        self.assertEqual(project.chat()[-1].text, 'Parts 1 to 2 were rewritten.')
        self.assertTrue(project.chat()[-2].applied_in)
        script = project.read('plan/script.json')['parts']
        self.assertIn('On a beach.', script[0]['final_prompt'])
        self.assertNotIn('On a beach.', script[2]['writer_prompt'])
        self.assertEqual(self.view(project_id)['waiting_for'], 'approve_render')
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/messages',
                                          json={'text': 'x', 'parts': [99]}).status_code, 400)

    def test_border_move_snaps_to_a_candidate_and_rejects_far_or_off_grid_places(self):
        project_id = self.done_project(stop_after='plan')
        parts = self.view(project_id)['parts']
        border = parts[1]['end']
        target = border + 0.5                               # the next beat at 120 bpm
        view = self.client.post(f'/api/director/projects/{project_id}/parts/1/border', json={'end': target + 0.07}).json()
        moved = view['parts']
        self.assertAlmostEqual(moved[1]['end'], target, places=3)
        self.assertEqual((moved[1]['keep'] + moved[2]['keep'], moved[0]), (parts[1]['keep'] + parts[2]['keep'], parts[0]))
        self.assertEqual(moved[2]['first_frame'] if 'first_frame' in moved[2] else round(moved[2]['start'] * 24), round(target * 24))
        self.assertTrue(all(p['render'] % 17 == 5 and p['render'] - p['keep'] >= 4 for p in moved))
        project = Project.open(project_id)
        self.assertEqual((project.edits().borders[0].after, project.edits().borders[0].t), (1, target))
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], 'waiting')
        steps = {s['name']: s['state'] for s in self.view(project_id)['steps']}
        self.assertEqual(steps['write'], 'done')            # the rewrite answered the move: the plan is not out of date
        self.assertFalse(any(p['needs_rewrite'] for p in self.view(project_id)['parts']))
        for index, end in ((1, border + 5.0), (0, 0.2), (2, 11.0)):
            answer = self.client.post(f'/api/director/projects/{project_id}/parts/{index}/border', json={'end': end})
            self.assertEqual((answer.status_code, answer.json()['detail']), (400, 'Choose a place nearer a pause or a beat.'))

    def test_edits_answer_409_while_the_plan_is_being_written(self):
        project_id = self.done_project(stop_after='plan')
        gate = threading.Event()
        real = pipeline.STEPS['write']
        def slow(p, c):
            gate.wait(10)
            return pipeline._stub_write(p, c)
        pipeline.STEPS['write'] = pipeline.StubStep('write', real.needs, slow, lambda p: True)
        self.addCleanup(pipeline.STEPS.__setitem__, 'write', real)
        self.client.post(f'/api/director/projects/{project_id}/plan/rewrite', json={'keep_locked': True})
        eventually(lambda: (runner.live_activity(project_id) or None) is not None and runner.live_activity(project_id).step == 'write')
        for answer in (self.client.put(f'/api/director/projects/{project_id}/parts/0', json={'locked': True}),
                       self.client.post(f'/api/director/projects/{project_id}/parts/0/border', json={'end': 3.0}),
                       self.client.post(f'/api/director/projects/{project_id}/plan/rewrite', json={'keep_locked': True})):
            self.assertEqual((answer.status_code, answer.json()['detail']), (409, 'The Director is busy with this part. Pause it first.'))
        gate.set()
        runner.wait(project_id)

    def test_part_edit_keeps_only_sent_keys_and_validates_the_cast(self):
        project_id = self.done_project(stop_after='plan')
        answer = self.client.put(f'/api/director/projects/{project_id}/parts/1', json={'writer_prompt': 'Shot 1: {C1} sings.', 'lipsync': None})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()['part']['writer_prompt'], 'Shot 1: {C1} sings.')
        saved = Project.open(project_id).read('plan/edits.json')['parts']['1']
        self.assertEqual(saved, {'writer_prompt': 'Shot 1: {C1} sings.', 'lipsync': None})
        self.assertEqual(self.client.put(f'/api/director/projects/{project_id}/parts/1', json={'cast': ['C9']}).status_code, 400)
        self.assertEqual(self.client.put(f'/api/director/projects/{project_id}/parts/99', json={'locked': True}).status_code, 404)

    def test_speaker_merges_only_from_suggestions_and_line_edits_mark_parts(self):
        project_id = self.done_project()
        project = Project.open(project_id)
        project.update('analysis/speakers.json', lambda s: {**s, 'speakers': s['speakers'] + [{'id': 'S2', 'seconds': 1.0}],
                                                           'suggestions': {'speaker_merges': [{'from': 'S2', 'into': 'S1', 'why': 'same voice', 'confidence': 0.6}]}})
        url = f'/api/director/projects/{project_id}/speakers'
        self.assertEqual(self.client.put(url, json={'merges': [{'from': 'S1', 'into': 'S2'}]}).status_code, 400)
        self.assertEqual(self.client.put(url, json={'line_speaker': [{'line': 'L999', 'speaker': 'S1'}]}).status_code, 400)
        view = self.client.put(url, json={'renames': {'S1': 'Doron'}}).json()
        self.assertEqual(view['analysis']['speakers'][0]['name'], 'Doron')
        self.assertFalse(any(p['needs_rewrite'] for p in view['parts']))
        view = self.client.put(url, json={'merges': [{'from': 'S2', 'into': 'S1'}], 'line_voice': [{'line': 'L0', 'voice': 'choir'}]}).json()
        self.assertEqual(view['suggestions']['speaker_merges'], [])
        self.assertEqual([s['id'] for s in view['analysis']['speakers']], ['S1'])
        self.assertEqual(view['analysis']['lines'][0]['voice'], 'choir')
        self.assertTrue(view['parts'][0]['needs_rewrite'])
        self.assertEqual(len(view['parts'][0]['takes']), 1)

    def test_rerender_choose_and_use_anyway(self):
        project_id = self.done_project()
        answer = self.client.post(f'/api/director/projects/{project_id}/parts/0/rerender', json={'reason': 'darker'})
        self.assertEqual((answer.status_code, answer.json()), (202, {'take': 2}))
        runner.wait(project_id)
        takes = self.view(project_id)['parts'][0]['takes']
        self.assertEqual([t['take'] for t in takes], [1, 2])
        self.assertEqual(len(self.view(project_id)['parts'][1]['takes']), 1)
        part = self.client.post(f'/api/director/projects/{project_id}/parts/0/choose', json={'take': 1}).json()['part']
        self.assertEqual([t['chosen'] for t in part['takes']], [True, False])
        project = Project.open(project_id)
        project.update_takes(lambda d: {**d, '1': [{**d['1'][0], 'qa': {'verdict': 'redo', 'severity': 'hard',
                                                                        'problems': [{'class': 'child_like', 'detail': 'x'}]}}]})
        answer = self.client.post(f'/api/director/projects/{project_id}/parts/1/accept', json={'take': 1})
        self.assertEqual((answer.status_code, answer.json()['detail']), (409, 'This take has a problem that cannot be used.'))
        project.update_takes(lambda d: {**d, '1': [{**d['1'][0], 'qa': {'verdict': 'redo', 'severity': 'soft',
                                                                        'problems': [{'class': 'off_style', 'detail': 'x'}]}}]})
        part = self.client.post(f'/api/director/projects/{project_id}/parts/1/accept', json={'take': 1}).json()['part']
        self.assertEqual((part['state'], part['takes'][0]['chosen']), ('passed', True))
        self.assertTrue(Project.open(project_id).takes()['1'][0]['accepted_by_user'])

    def test_cast_and_sections_edits(self):
        project_id = self.done_project()
        answer = self.client.put(f'/api/director/projects/{project_id}/cast', json={'characters': [{'id': 'C1', 'look': 'red coat'}],
                                                                                  'speaker_map': {'S1': 'C1'}})
        self.assertEqual(answer.json()['cast']['characters'][0]['look'], 'red coat')
        self.assertTrue(all(p['outdated'] for p in self.view(project_id)['parts']))
        self.assertEqual(self.client.put(f'/api/director/projects/{project_id}/cast', json={'characters': [{'id': 'C7'}]}).status_code, 400)
        sections = [{'label': 'intro', 'start': 0, 'end': 5}, {'label': 'chorus', 'start': 5, 'end': 12}]
        view = self.client.put(f'/api/director/projects/{project_id}/sections', json={'sections': sections}).json()
        self.assertEqual([s['label'] for s in view['analysis']['structure']], ['intro', 'chorus'])
        self.assertEqual(self.client.put(f'/api/director/projects/{project_id}/sections',
                                         json={'sections': [{'label': 'intro', 'start': 5, 'end': 1}]}).status_code, 400)

    def test_a_character_takes_another_picture_or_a_new_person_in_its_own_picture(self):
        from unittest import mock
        from PIL import Image
        from backend import common
        project_id = self.done_project()
        import uuid
        scene, head, missing = (uuid.uuid4().hex + '.png' for _ in range(3))
        Image.new('RGB', (1024, 1536), 'gray').save(common.UPLOADS_DIR / scene)
        Image.new('RGB', (512, 512), 'white').save(common.UPLOADS_DIR / head)
        url = f'/api/director/projects/{project_id}/cast/C1'
        self.assertEqual(self.client.post(url + '/pick', json={'image_id': missing}).status_code, 400)
        view = self.client.post(url + '/pick', json={'image_id': scene}).json()
        self.assertEqual(view['cast']['characters'][0]['reference']['image_ids'], [scene])
        self.assertTrue(all(p['outdated'] for p in self.view(project_id)['parts'] if 'C1' in p['cast']))
        faces = {'faces': [{'id': 'face-1', 'box': [0.4, 0.1, 0.1, 0.1]}, {'id': 'face-2', 'box': [0.1, 0.1, 0.3, 0.3]}],
                 'revision': 'f' * 24}
        with mock.patch('backend.image_people.analyze_image', return_value=faces):
            answer = self.client.post(url + '/swap', json={'image_id': head, 'seed': 7})
        self.assertEqual(answer.status_code, 200, answer.text)
        request = self.jobs.jobs[answer.json()['job_id']]['request']
        self.assertEqual((request['tool_id'], request['images'], request['width'], request['height'], request['seed']),
                         ('head-swap', [scene, head], 1024, 1536, 7))
        # the biggest face is the character; the picture keeps its size, so the lineup keeps its frame
        self.assertEqual(request['swap_selection']['assignments'], {'face-2': '2'})
        with mock.patch('backend.image_people.analyze_image', return_value={'faces': [], 'revision': 'f' * 24}):
            self.assertEqual(self.client.post(url + '/swap', json={'image_id': head}).status_code, 400)
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/cast/C9/swap', json={'image_id': head}).status_code, 404)

    def test_rewrite_releases_held_steps_and_drops_unlocked_prompt_edits(self):
        project_id = self.done_project()
        self.client.put(f'/api/director/projects/{project_id}/parts/0', json={'writer_prompt': 'Shot 1: kept.', 'locked': True})
        self.client.put(f'/api/director/projects/{project_id}/parts/1', json={'writer_prompt': 'Shot 1: dropped.'})
        self.client.patch(f'/api/director/projects/{project_id}', json={'brief': 'a day at the beach'})
        runner.start(project_id)
        runner.wait(project_id)
        self.assertEqual({s['name']: s['state'] for s in self.view(project_id)['steps']}['write'], 'pending')
        answer = self.client.post(f'/api/director/projects/{project_id}/plan/rewrite', json={'note': 'More sun.', 'keep_locked': True})
        self.assertEqual(answer.status_code, 202)
        runner.wait(project_id)
        edits = Project.open(project_id).read('plan/edits.json')['parts']
        self.assertEqual(edits['0']['writer_prompt'], 'Shot 1: kept.')
        self.assertNotIn('writer_prompt', edits.get('1', {}))
        self.assertEqual({s['name']: s['state'] for s in self.view(project_id)['steps']}['write'], 'done')


class RenderTimeEditTests(RouteCase):
    """Edits that arrive while render waits on jobs are applied at once (design 3.5, 12.5), and Continue right after
    Pause starts again."""

    def rendering(self) -> str:
        project_id = self.create()
        self.ticker.paused.set()
        self.client.post(f'/api/director/projects/{project_id}/run', json={})
        eventually(lambda: len(self.jobs.order) == 3 and (runner.live_activity(project_id) or {}) and
                   runner.live_activity(project_id).step == 'render')
        return project_id

    def test_a_prompt_edit_while_rendering_replaces_the_queued_job_without_waiting_for_the_wave(self):
        project_id = self.rendering()
        old = Project.open(project_id).takes()['1'][0]['job_id']
        self.assertEqual(self.client.put(f'/api/director/projects/{project_id}/parts/1',
                                         json={'writer_prompt': 'Shot 1: {C1} dances.'}).status_code, 200)
        eventually(lambda: [t['status'] for t in Project.open(project_id).takes()['1']] == ['cancelled', 'queued'])
        first, second = Project.open(project_id).takes()['1']
        self.assertEqual((first['status'], first['cancelled_by']), ('cancelled', 'director'))
        self.assertEqual(self.jobs.cancelled, [old])
        self.assertEqual(self.jobs.jobs[second['job_id']]['request']['prompt'], 'Shot 1: the man dances.')
        self.assertTrue(runner.running(project_id))
        self.assertEqual([len(Project.open(project_id).takes()[k]) for k in ('0', '2')], [1, 1])
        self.ticker.paused.clear()
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], 'done')

    def test_render_again_while_rendering_is_submitted_at_once(self):
        project_id = self.rendering()
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/parts/0/rerender', json={}).json(), {'take': 2})
        eventually(lambda: len(Project.open(project_id).takes()['0']) == 2)
        self.assertTrue(runner.running(project_id))
        self.assertEqual(self.jobs.cancelled, [])
        self.ticker.paused.clear()
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], 'done')

    def test_continue_right_after_pause_starts_again(self):
        project_id = self.rendering()
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/pause', json={}).json(), {'state': 'paused'})
        self.assertEqual(self.client.post(f'/api/director/projects/{project_id}/run', json={}).status_code, 202)
        self.assertEqual(self.view(project_id)['state'], 'running')
        self.ticker.paused.clear()
        runner.wait(project_id)
        self.assertEqual(self.view(project_id)['state'], 'done')
        self.assertEqual(len(self.jobs.order), 3)                 # the open takes were adopted, nothing submitted twice

    def test_a_part_edit_at_the_plan_gate_is_validated_at_once_and_the_gate_stays(self):
        project_id = self.create(stop_after='plan')
        self.run_to(project_id, 'waiting')
        self.client.put(f'/api/director/projects/{project_id}/parts/1', json={'writer_prompt': 'Shot 1: {C1} sings.'})
        runner.wait(project_id)
        script = Project.open(project_id).read('plan/script.json')['parts']
        self.assertEqual(script[1]['final_prompt'], 'Shot 1: the man sings.')
        view = self.view(project_id)
        self.assertEqual((view['state'], view['waiting_for']), ('waiting', 'approve_render'))
        self.assertEqual(self.jobs.order, [])


class PreviewRouteTests(RouteCase):
    def setUp(self):
        super().setUp()
        from unittest.mock import patch
        from backend.director.render import assemble as assemble_module
        self.builds = []

        def assemble(project, partial=False):
            self.builds.append(partial)
            path = project.path('final/preview.mp4')
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b'preview %d' % len(self.builds))
            return path
        patcher = patch.object(assemble_module, 'assemble', assemble)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_preview_is_rebuilt_at_most_every_minute_and_only_after_a_new_take(self):
        project_id = self.create()
        project = Project.open(project_id)
        url = f'/api/director/projects/{project_id}/preview'
        self.assertEqual(self.client.get(url).status_code, 404)                  # nothing rendered yet
        project.write('plan/grid.json', {'parts': []})
        project.update_takes(lambda d: {'0': [{'take': 1, 'status': 'succeeded', 'seed': 1, 'finished_at': time.time() - 200}]})
        self.assertEqual(self.client.get(url).content, b'preview 1')
        self.assertEqual(self.client.get(url).headers['cache-control'], 'no-store')
        path = project.path('final/preview.mp4')
        project.update_takes(lambda d: {'0': [{'take': 1, 'status': 'succeeded', 'seed': 1, 'finished_at': time.time() - 100}]})
        self.assertEqual(self.client.get(url).content, b'preview 1')            # built less than a minute ago
        os.utime(path, (time.time() - 120, time.time() - 120))
        self.assertEqual(self.client.get(url).content, b'preview 2')            # a take finished since
        os.utime(path, (time.time() - 90, time.time() - 90))
        self.assertEqual(self.client.get(url).content, b'preview 2')            # nothing new since
        self.assertEqual(self.builds, [True, True])


class FileAndSettingsRouteTests(RouteCase):
    def test_missing_files_are_404_and_settings_read_and_save(self):
        from unittest.mock import patch
        from backend.director import settings as settings_module
        project_id = self.create()
        for path in ('final', 'preview', 'parts/0/sheet?take=1', 'samples/S1', 'lines/L0/audio'):
            self.assertEqual(self.client.get(f'/api/director/projects/{project_id}/{path}').status_code, 404, path)
        # No saved key, no relay on this machine, and the settings file in the test data folder.
        for name, value in (('own_key', lambda: ''), ('moise_available', lambda: False),
                            ('SETTINGS_FILE', Path(project_module.root()) / 'director-settings.json')):
            patcher = patch.object(settings_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        settings = self.client.get('/api/director/settings').json()
        self.assertEqual(settings, {'elevenlabs_saved': False, 'elevenlabs_source': 'own', 'moise_available': False})
        self.assertEqual(self.client.put('/api/director/settings', json={'elevenlabs_source': 'moise'}).json()['elevenlabs_source'], 'moise')

    def test_final_video_is_served_with_a_download_name(self):
        project_id = self.create()
        project = Project.open(project_id)
        project.path('final').mkdir(exist_ok=True)
        project.path('final/clean.mp4').write_bytes(b'mp4')
        answer = self.client.get(f'/api/director/projects/{project_id}/final', params={'download': 'true'})
        self.assertEqual((answer.status_code, answer.content), (200, b'mp4'))
        self.assertIn('Night.mp4', answer.headers['content-disposition'])
        self.assertEqual(self.view(project_id)['final']['state'], 'ready')


class ServerWiringTests(unittest.TestCase):
    def test_the_app_mounts_the_router_and_reports_director_activity(self):
        from backend import server
        client = TestClient(server.app)
        self.assertEqual(client.get('/api/director/projects/d20990101-000000-abcdef').json(), {'detail': 'This project is not saved.'})
        self.assertEqual(client.post('/api/director/projects', json={}).status_code, 403)     # the session token is required
        self.assertEqual(server.get_activity()['director'], {'running': 0, 'projects': []})


if __name__ == '__main__':
    unittest.main()
