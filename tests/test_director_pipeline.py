"""The Director step graph (design 3.2, 3.4, 17, 18.2): runs to the end with stand-ins, skips done steps by hash,
resumes without submitting twice, stops at gates, blocks without a model, holds writing steps after the plan."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRATCH = REPO / '.engine-tests' / 'director-tests'
SCRATCH.mkdir(parents=True, exist_ok=True)
TEMP = tempfile.TemporaryDirectory(prefix='pipeline-', dir=SCRATCH)
os.environ.setdefault('QWEN_DATA_DIR', TEMP.name)

from backend.director import pipeline, project as project_module
from backend.director.project import Project, project_view
from backend.director.schemas import CreateProjectBody, STEP_NAMES
from backend.director.steps.base import Ctx
from backend.llm.api import LlmError
from tests.director_fakes import FakeJobApi, FakeLlm, FakeStems


class Ticker:
    """Moves FakeJobApi jobs on while a step waits for them."""

    def __init__(self, jobs: FakeJobApi):
        self.jobs, self.paused, self.stop = jobs, threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.stop.wait(0.01):
            if not self.paused.is_set():
                self.jobs.tick()

    def close(self):
        self.stop.set()
        self.thread.join(2)


class DirectorCase(unittest.TestCase):
    def setUp(self):
        # The orchestrator is tested on the stub steps (small plans, no fixture answers); the real steps run end to
        # end in test_director_integration.
        pipeline.use_stubs(True)
        self.addCleanup(pipeline.use_stubs, False)
        self.folder = tempfile.TemporaryDirectory(prefix='case-', dir=SCRATCH)
        self.addCleanup(self.folder.cleanup)
        project_module.ROOT = Path(self.folder.name) / 'director'
        self.addCleanup(setattr, project_module, 'ROOT', None)
        self.jobs = FakeJobApi(Path(self.folder.name) / 'videos')
        self.llm = FakeLlm()
        silence = Path(self.folder.name) / 'silence.wav'
        silence.write_bytes(b'')
        self.stems = FakeStems(silence, silence)
        self.ticker = Ticker(self.jobs)
        self.addCleanup(self.ticker.close)
        self.stop = threading.Event()

    def ctx(self, **changes) -> Ctx:
        return Ctx(llm=changes.get('llm', self.llm), jobs=self.jobs, stems=self.stems, cancelled=self.stop.is_set)

    def make(self, audio=True, **options) -> Project:
        body = {'title': 'Test song', 'brief': 'a night out', 'options': options}
        if audio:
            body['audio'] = {'upload_id': '0' * 32 + '.wav', 'name': 'song.wav', 'start': 0, 'end': 12.0}
        return Project.create(CreateProjectBody.model_validate(body))

    def submissions(self) -> int:
        return len(self.jobs.order)

    def stop_when_all_submitted(self, p: Project) -> None:
        """Asks the walk to stop once every part has a job waiting (the jobs do not move while the ticker pauses)."""
        def watch():
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                grid = p.read('plan/grid.json') or {}
                open_jobs = [j for j in self.jobs.jobs.values() if j['status'] == 'queued']
                if grid.get('parts') and len(open_jobs) >= len(grid['parts']):
                    self.stop.set()
                    return
                time.sleep(0.01)
        threading.Thread(target=watch, daemon=True).start()


class PipelineTests(DirectorCase):
    def test_runs_to_the_end_with_stand_ins(self):
        p = self.make()
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        states = pipeline.status(p)
        self.assertEqual(set(states), set(STEP_NAMES))
        self.assertTrue(all(s in ('done', 'skipped') for s in states.values()), states)
        grid = p.read('plan/grid.json')['parts']
        self.assertEqual(sum(g['keep'] for g in grid), 12 * 24)
        self.assertTrue(all(g['render'] % 17 == 5 and g['render'] - g['keep'] >= 4 for g in grid))
        takes = p.takes()
        self.assertEqual(sorted(takes), [str(g['index']) for g in grid])
        self.assertTrue(all(len(t) == 1 and t[0]['status'] == 'succeeded' for t in takes.values()))
        self.assertEqual(p.read('final/final.json')['frames'], 12 * 24)
        self.assertEqual(self.submissions(), len(grid))

    def test_a_second_run_skips_every_done_step(self):
        p = self.make()
        pipeline.run(p, self.ctx())
        pipeline.run(p, self.ctx())     # takes.json was changed by qa after render: one settling pass
        attempts = {n: s.attempts for n, s in p.manifest().steps.items()}
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        self.assertEqual({n: s.attempts for n, s in p.manifest().steps.items()}, attempts)
        self.assertEqual(self.submissions(), len(p.read('plan/grid.json')['parts']))

    def test_a_crash_in_any_step_resumes_without_running_done_steps_or_submitting_twice(self):
        for name in ('transcribe', 'cast', 'write', 'compose', 'render', 'assemble'):
            with self.subTest(step=name):
                p = self.make()
                real = pipeline.STEPS[name]
                failing = type('Failing', (), {'name': name, 'code_version': real.code_version, 'needs': real.needs,
                                               'applies': real.applies, 'inputs': real.inputs,
                                               'run': lambda self_, p_, c_: (_ for _ in ()).throw(RuntimeError('crash'))})()
                pipeline.STEPS[name] = failing
                try:
                    self.assertEqual(pipeline.run(p, self.ctx()), 'failed')
                finally:
                    pipeline.STEPS[name] = real
                self.assertEqual(p.step_state(name).state, 'failed')
                self.assertEqual(p.step_state(name).error, 'crash')
                before = {n: s.attempts for n, s in p.manifest().steps.items() if s.state == 'done'}
                start = self.submissions()
                self.assertEqual(pipeline.run(p, self.ctx()), 'done')
                after = p.manifest().steps
                self.assertEqual({n: after[n].attempts for n in before}, before)
                self.assertEqual(self.submissions() - start, len(p.read('plan/grid.json')['parts']) if name != 'assemble' else 0)
                self.assertTrue(all(len(t) == 1 for t in p.takes().values()))

    def test_stopping_during_render_then_resuming_adopts_open_takes(self):
        p = self.make()
        self.ticker.paused.set()                    # jobs stay queued
        self.stop_when_all_submitted(p)
        self.assertEqual(pipeline.run(p, self.ctx()), 'stopped')
        self.assertEqual(p.step_state('render').state, 'pending')
        submitted = self.submissions()
        self.assertGreater(submitted, 0)
        self.stop.clear()
        self.ticker.paused.clear()
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        self.assertEqual(self.submissions(), submitted)

    def test_a_changed_prompt_rerenders_only_that_part_while_its_job_waits(self):
        p = self.make()
        self.ticker.paused.set()
        self.stop_when_all_submitted(p)
        pipeline.run(p, self.ctx())
        self.stop.clear()
        before = {k: [t['job_id'] for t in v] for k, v in p.takes().items()}
        p.update_edits(lambda edits, extra: edits.parts.__setitem__('1', type(edits).model_fields['parts'].annotation.__args__[1](writer_prompt='Shot 1: {C1} dances on a roof.')))
        self.ticker.paused.clear()
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        takes = p.takes()
        for key, jobs in before.items():
            if key == '1':
                self.assertEqual([t['status'] for t in takes[key]], ['cancelled', 'succeeded'])
                self.assertEqual(takes[key][0]['cancelled_by'], 'director')
            else:
                self.assertEqual([t['job_id'] for t in takes[key]], jobs)
        self.assertIn('dances on a roof', p.read('plan/script.json')['parts'][1]['final_prompt'])

    def test_a_job_cancelled_by_the_user_is_never_submitted_again(self):
        p = self.make()
        self.ticker.paused.set()
        self.stop_when_all_submitted(p)
        pipeline.run(p, self.ctx())
        self.stop.clear()
        job = p.takes()['0'][0]['job_id']
        self.jobs.cancel_by_user(job)
        self.ticker.paused.clear()
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        self.assertEqual(pipeline.run(p, self.ctx(), force=('render',)), 'done')
        takes = p.takes()['0']
        self.assertEqual(len(takes), 1)
        self.assertEqual(takes[0]['cancelled_by'], 'user')
        self.assertEqual(project_view(p).parts[0].state, 'cancelled')


class GateTests(DirectorCase):
    def test_stop_after_plan_waits_before_rendering_until_approved(self):
        p = self.make(stop_after='plan')
        self.assertEqual(pipeline.run(p, self.ctx()), 'waiting')
        m = p.manifest()
        self.assertEqual((m.state, m.waiting_for), ('waiting', 'approve_render'))
        self.assertEqual(self.submissions(), 0)
        self.assertEqual(p.step_state('compose').state, 'done')
        p.update_state(lambda s: {**s, 'approved': {'approve_render': 1}})
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        self.assertGreater(self.submissions(), 0)

    def test_stop_after_analysis_waits_at_the_cast_then_before_rendering(self):
        p = self.make(stop_after='analysis')
        self.assertEqual(pipeline.run(p, self.ctx()), 'waiting')
        self.assertEqual(p.manifest().waiting_for, 'review_cast')
        self.assertIsNone(p.step_state('grid'))
        p.update_state(lambda s: {**s, 'approved': {'review_cast': 1}})
        self.assertEqual(pipeline.run(p, self.ctx()), 'waiting')
        self.assertEqual(p.manifest().waiting_for, 'approve_render')

    def test_never_runs_through_and_a_low_confidence_cast_forces_the_review_only_with_plan(self):
        real = pipeline.STEPS['cast']
        unsure = pipeline.StubStep('cast', real.needs, lambda p, c: {'plan/cast.json': {'characters': [
            {'id': 'C1', 'name': 'Lead', 'kind': 'invented', 'confidence': 0.3}], 'speaker_map': {}}})
        pipeline.STEPS['cast'] = unsure
        self.addCleanup(pipeline.STEPS.__setitem__, 'cast', real)
        self.assertEqual(pipeline.run(self.make(stop_after='never'), self.ctx()), 'done')
        p = self.make(stop_after='plan')
        self.assertEqual(pipeline.run(p, self.ctx()), 'waiting')
        self.assertEqual(p.manifest().waiting_for, 'review_cast')

    def test_gate_needed_follows_the_current_stop_after(self):
        p = self.make(stop_after='plan')
        self.assertTrue(pipeline.gate_needed('approve_render', p))
        p.save_input(p.input.model_copy(update={'options': p.input.options.model_copy(update={'stop_after': 'never'})}))
        self.assertFalse(pipeline.gate_needed('approve_render', p))


class BlockedTests(DirectorCase):
    def test_no_connected_model_blocks_at_the_first_llm_step_and_continue_resumes_there(self):
        offline = FakeLlm(connected={role: False for role in ('analyze_audio', 'plan', 'write', 'check')})
        p = self.make()
        self.assertEqual(pipeline.run(p, self.ctx(llm=offline)), 'blocked')
        m = p.manifest()
        self.assertEqual((m.state, m.blocked.reason), ('blocked', 'connect_llm'))
        self.assertEqual(p.step_state('voice_traits').state, 'pending')
        transcribe = p.step_state('transcribe').attempts
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        self.assertEqual(p.step_state('transcribe').attempts, transcribe)

    def test_a_step_can_block_with_its_own_reason(self):
        real = pipeline.STEPS['stems']
        def needs_tools(p, c):
            raise pipeline.StepBlocked('audio_tools', 'Voice separation is not installed.')
        pipeline.STEPS['stems'] = pipeline.StubStep('stems', real.needs, needs_tools, lambda p: True)
        self.addCleanup(pipeline.STEPS.__setitem__, 'stems', real)
        p = self.make()
        self.assertEqual(pipeline.run(p, self.ctx()), 'blocked')
        self.assertEqual(p.manifest().blocked.model_dump(), {'reason': 'audio_tools', 'message': 'Voice separation is not installed.'})

    def test_llm_errors_map_to_connect_llm_and_others_fail(self):
        self.assertEqual(pipeline.blocked_reason(LlmError('OAUTH_RECONNECT_REQUIRED')), 'connect_llm')
        self.assertIsNone(pipeline.blocked_reason(LlmError('CONTENT_REFUSED')))
        self.assertIsNone(pipeline.blocked_reason(RuntimeError('x')))


class HeldStepTests(DirectorCase):
    def test_a_brief_change_after_the_plan_shows_plan_out_of_date_and_rewrites_only_when_asked(self):
        p = self.make()
        pipeline.run(p, self.ctx())
        writes = p.step_state('write').attempts
        p.save_input(p.input.model_copy(update={'brief': 'a day at the beach'}))
        self.assertEqual(pipeline.run(p, self.ctx()), 'done')
        self.assertEqual(p.step_state('write').attempts, writes)
        self.assertIn('write', p.state()['held'])
        self.assertEqual(next(s.state for s in project_view(p).steps if s.name == 'write'), 'pending')
        self.assertEqual(pipeline.run(p, self.ctx(), release=True, force=('story', 'write')), 'done')
        self.assertEqual(p.step_state('write').attempts, writes + 1)
        self.assertEqual(p.state()['held'], {})

    def test_a_later_step_rewriting_a_shared_file_does_not_rerun_the_writer(self):
        p = self.make()
        pipeline.run(p, self.ctx())
        p.update('plan/script.json', lambda s: {**s, 'style': {'prefix': 'x'}})
        pipeline.record_outputs(p, 'fix', ['plan/script.json'])
        writes = p.step_state('write').attempts
        pipeline.run(p, self.ctx())
        self.assertEqual(p.step_state('write').attempts, writes)
        self.assertNotIn('write', p.state().get('held') or {})

    def test_registry_uses_a_real_step_module_when_it_exists(self):
        self.assertTrue(all(hasattr(pipeline.STEPS[n], 'run') for n in STEP_NAMES))
        self.assertEqual(list(pipeline.STEPS), list(STEP_NAMES))


if __name__ == '__main__':
    unittest.main()
