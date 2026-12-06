"""QA (design 13, 18.3): code checks on real MP4s, the vision rules (reference as second image, the hard check,
the strict second look), the take choice, the redo limits, the safe filler and Use anyway."""
import os
import tempfile
from pathlib import Path
TEMP = Path(__file__).resolve().parents[1] / '.engine-tests' / 'director-tests'
TEMP.mkdir(parents=True, exist_ok=True)
if 'QWEN_TEST_DATA_DIR' not in os.environ:      # one data folder for every director test module, removed at exit
    _data = tempfile.TemporaryDirectory(prefix='data-', dir=TEMP)
    os.environ['QWEN_TEST_DATA_DIR'] = _data.name
os.environ['QWEN_DATA_DIR'] = os.environ['QWEN_TEST_DATA_DIR']
import re
import unittest
from collections import defaultdict
from unittest.mock import patch
from backend.director.render import files, qa, status, submit, wait
from backend.director.steps import qa as qa_step, redo, render
from backend.director.steps.base import Ctx
from tests.director_fakes import FakeLlm, set_prompt, synthetic_video, write_json
from tests.test_director_render import RenderCase

OK = {'verdict': 'ok', 'severity': None, 'problems': [], 'fix': ''}
SOFT = {'verdict': 'redo', 'severity': 'soft', 'problems': [{'class': 'off_model', 'shot': 2,
                                                            'detail': 'Kai has no beard in shot 2'}],
        'fix': 'Give Kai his thick beard in shot 2.'}
CHILD = {'verdict': 'redo', 'severity': 'hard', 'problems': [{'class': 'child_like', 'shot': 1,
                                                             'detail': 'a child in the crowd'}], 'fix': 'No crowd.'}
BROKEN = {'verdict': 'redo', 'severity': 'soft', 'problems': [{'class': 'broken', 'shot': 1,
                                                              'detail': 'melted face'}], 'fix': ''}


class Judge:
    """FakeLlm handler: per part and per check step, a verdict from `rules[index](step, n)` (n = how many times that
    part was in a call of that step), OK by default."""

    def __init__(self, rules=None):
        self.rules = rules or {}
        self.counts = defaultdict(int)

    def __call__(self, step, index, request):
        parts = []
        for number in map(int, re.findall(r'^Part (\d+):', request['user'], re.M)):
            n = self.counts[(step, number)]
            self.counts[(step, number)] += 1
            rule = self.rules.get(number)
            parts.append({'index': number, **(rule(step, n) if rule else OK)})
        return {'parts': parts}


class CodeCheckTests(RenderCase):
    def check(self, render, keep, shots, cut_list, **kwargs):
        video = synthetic_video(self.root / 'v.mp4', kwargs.pop('frames', render), 256, 256, cut_list,
                                frozen=kwargs.pop('frozen', False))
        return qa.code_checks(video, render, keep, shots, False, 256, 256, False)

    def test_a_good_take_has_no_problem(self):
        checks, problems, join = self.check(107, 92, 3, [36, 71])
        self.assertEqual(problems, [])
        self.assertEqual((checks['cuts'], checks['n'], checks['frames_ok'], checks['black']), ([36, 71], 107, True, False))
        self.assertEqual((join['a'], join['b']), (0, 107))

    def test_frozen_wrong_length_and_missing_shots(self):
        self.assertIn('The picture does not move.', [p['detail'] for p in self.check(73, 69, 1, [], frozen=True)[1]])
        _, problems, _ = self.check(107, 92, 3, [36, 71], frames=90)
        self.assertEqual(problems[0], {'class': 'broken', 'shot': None, 'detail': 'The video has 90 frames, 107 were asked.'})
        _, problems, _ = self.check(158, 138, 4, [79])
        self.assertEqual([p['class'] for p in problems], ['missing_planned_shot'])

    def test_the_planned_tail_end_is_no_problem_and_an_end_retimed_out_of_the_band_is(self):
        _, problems, join = self.check(90, 71, 2, [45])           # the last shot runs into the tail, as planned
        self.assertEqual((problems, join['clean'], join['b'], join['rate']), ([], False, 71, 1.0))
        _, problems, join = self.check(90, 71, 3, [30, 60])       # an 11-frame sliver: the end moves to 60
        self.assertEqual((join['b'], [p['class'] for p in problems]), (60, ['no_clean_end']))


class VisionTests(RenderCase):
    def run_checks(self, p, judge):
        llm = FakeLlm(handler=judge)
        ctx = Ctx(llm=llm, jobs=self.jobs, stems=None, log=self.events.append, clock=lambda: self.jobs.now)
        render.STEP.run(p, ctx)
        qa_step.STEP.run(p, ctx)
        return llm

    def test_sheet_first_then_the_reference_picture_and_groups_of_six(self):
        p = self.project([{'keep': 52, 'shots': 2}] * 7 + [{'keep': 52, 'engine': 't2v'}])
        llm = self.run_checks(p, Judge())
        first = llm.calls('qa')
        self.assertEqual(len(first), 2)
        self.assertEqual(len(llm.calls('hard_check')), 2)
        self.assertEqual(first[0]['attachments'][:2], ['part 0 sheet', 'reference for part 0'])
        self.assertEqual(first[0]['role'], 'check')
        everything = first[0]['attachments'] + first[1]['attachments']
        self.assertIn('part 7 sheet', everything)
        self.assertNotIn('reference for part 7', everything)        # text to video: no reference picture
        self.assertTrue(all(t['qa']['verdict'] == 'ok' and t['chosen'] for i in range(8) for t in self.history(p, i)))
        self.assertTrue((p.root / 'renders' / 'sheets' / 'p00_t1.jpg').is_file())
        self.assertIn('Lip sync: nobody; every mouth stays closed.', first[0]['user'])
        self.assertIn('labels drawn on the sheet itself', first[0]['system'])     # never a text_or_stamps hit

    def test_a_hard_problem_found_by_the_second_check_counts_and_is_never_used(self):
        p = self.project([{'keep': 52}])
        self.run_checks(p, Judge({0: lambda step, n: CHILD if step == 'hard_check' else OK}))
        [take] = self.history(p, 0)
        self.assertEqual((take['qa']['verdict'], take['qa']['severity'], take['chosen']), ('redo', 'hard', False))
        with self.assertRaisesRegex(ValueError, 'cannot be used'):
            qa.accept(p, 0, 1)
        with self.assertRaises(ValueError):
            qa.choose(p, 0, 1)

    def test_soft_redo_stands_only_when_the_strict_look_agrees(self):
        p = self.project([{'keep': 52}, {'keep': 52}])
        llm = self.run_checks(p, Judge({0: lambda step, n: SOFT, 1: lambda step, n: OK if step == 'qa_second' else SOFT}))
        self.assertEqual(len(llm.calls('qa_second')), 1)
        kept, dropped = self.history(p, 0)[0]['qa'], self.history(p, 1)[0]['qa']
        self.assertEqual((kept['verdict'], kept['problems'][0]['class']), ('redo', 'off_model'))
        self.assertEqual((dropped['verdict'], dropped['second_check']['verdict']), ('ok', 'ok'))

    def test_best_take(self):
        def take(n, problems, verdict='redo', **kw):
            return {'take': n, 'status': 'succeeded', 'qa': {'verdict': verdict, 'problems': problems}, **kw}
        soft = [{'class': 'off_style'}]
        hard = [{'class': 'graphic'}]
        history = [take(1, soft * 2), take(2, soft), take(3, hard), take(4, soft * 2, accepted_by_user=True)]
        self.assertEqual(qa.best_take(history, {}, None), 4)
        self.assertEqual(qa.best_take(history[:3], {}, None), 2)
        self.assertEqual(qa.best_take(history[:3], {}, 3), 2)                # a pin never picks a hard problem
        self.assertEqual(qa.best_take(history[:3], {'chosen_by_user': 1}, None), 1)
        self.assertIsNone(qa.best_take([take(1, hard)], {}, None))


class RedoTests(RenderCase):
    def setUp(self):
        super().setUp()
        self.rewrites = []

    def fix(self, p, ctx, indexes, issues):
        """The signature of the planning package's fix.rewrite."""
        self.assertEqual(indexes, sorted(issues))
        self.rewrites.append(issues)
        for index in indexes:
            set_prompt(p, index, f'STYLE. Shot 1: fixed {len(self.rewrites)}. Cut to shot 2: Kai with his beard.')
        return indexes

    def run_all(self, p, judge):
        ctx = Ctx(llm=FakeLlm(handler=judge), jobs=self.jobs, stems=None, log=self.events.append,
                  clock=lambda: self.jobs.now)
        with patch.object(redo, 'rewrite', self.fix):
            for step in (render.STEP, qa_step.STEP, redo.STEP):
                step.run(p, ctx)
        return ctx

    def test_budget_per_wave_per_part_and_max_waves(self):
        p = self.project([{'keep': 52}] * 4)        # ceil(0.35 * 4) = 2 redos per wave, 3 waves, 2 per part
        self.run_all(p, Judge({i: (lambda step, n: SOFT) for i in range(4)}))
        self.assertEqual([len(self.history(p, i)) for i in range(4)], [3, 3, 1, 1])
        self.assertEqual(files.state(p)['waves'], 3)
        self.assertEqual(len(self.rewrites), 2)
        self.assertIn('shot 2: Kai has no beard in shot 2', self.rewrites[0][0])
        self.assertIn('Give Kai his thick beard in shot 2.', self.rewrites[0][0])
        self.assertEqual(status.part_states(p), {i: 'needs_you' for i in range(4)})
        self.assertTrue(all(any(t['chosen'] for t in self.history(p, i)) for i in range(4)))   # best take kept
        self.assertEqual([t['seed'] for t in self.history(p, 0)], [20261207, 20261208, 20261209])

    def test_a_redo_that_passes_is_chosen_and_broken_only_changes_the_seed(self):
        p = self.project([{'keep': 52}, {'keep': 52}])
        self.run_all(p, Judge({0: lambda step, n: SOFT if n == 0 else OK, 1: lambda step, n: BROKEN if n == 0 else OK}))
        self.assertEqual(self.rewrites, [{0: ['shot 2: Kai has no beard in shot 2', 'Give Kai his thick beard in shot 2.']}])
        for index in (0, 1):
            first, second = self.history(p, index)
            self.assertEqual((first['chosen'], second['chosen'], second['reason']), (False, True, 'qa'))
        self.assertEqual(self.history(p, 1)[1]['payload']['prompt'], self.history(p, 1)[0]['payload']['prompt'])
        self.assertEqual(status.part_states(p), {0: 'passed', 1: 'passed'})

    def test_only_hard_problems_get_one_safe_filler(self):
        p = self.project([{'keep': 52}, {'keep': 52}])
        ctx = self.run_all(p, Judge({0: lambda step, n: CHILD if n < 3 else OK}))
        history = self.history(p, 0)
        self.assertEqual(len(history), 4)                            # 3 takes from QA, then the filler
        filler = history[-1]
        self.assertEqual((filler['kind'], filler['reason'], filler['chosen']), ('video', 'filler', True))
        self.assertIn('no people', filler['payload']['prompt'])
        self.assertEqual(files.state(p)['parts']['0']['filler_take'], 4)
        self.assertEqual(status.part_states(p)[0], 'filler')
        for step in ('qa', 'hard_check'):                            # the filler is looked at too, as a filler
            last = ctx.llm.calls(step)[-1]
            self.assertIn('Part 0: 2.2 s, 1 shot. A wide shot of', last['user'])
            self.assertNotIn('reference for part 0', last['attachments'])

    def test_a_filler_with_a_hard_problem_waits_for_ido(self):
        p = self.project([{'keep': 52}])
        self.run_all(p, Judge({0: lambda step, n: CHILD}))
        history = self.history(p, 0)
        self.assertEqual((len(history), history[-1]['reason']), (4, 'filler'))
        self.assertFalse(any(t['chosen'] for t in history))
        self.assertEqual(files.state(p)['parts']['0']['needs_you'], redo.EXHAUSTED)
        self.assertEqual(status.part_states(p)[0], 'needs_you')

    def test_a_failed_filler_is_rendered_again_as_a_filler(self):
        p = self.project([{'keep': 52}])
        ctx = self.ctx()
        self.jobs.inject = ['failed', 'failed']                     # the filler and its retry fail
        submit.submit_take(p, ctx, 0, 'filler')
        wait.wait_all(p, ctx)
        first, second = self.history(p, 0)
        self.assertEqual((first['status'], second['status'], second['reason']), ('failed', 'succeeded', 'filler'))
        self.assertIn('no people', second['payload']['prompt'])
        self.assertEqual(files.state(p)['parts']['0']['filler_take'], 2)

    def test_a_take_broken_by_code_is_still_looked_at(self):
        p = self.project([{'keep': 52}])
        self.jobs.inject = ['frozen']
        llm = FakeLlm(handler=Judge())
        ctx = Ctx(llm=llm, jobs=self.jobs, stems=None, log=self.events.append, clock=lambda: self.jobs.now)
        render.STEP.run(p, ctx)
        qa_step.STEP.run(p, ctx)
        self.assertEqual(len(llm.calls('hard_check')), 1)
        [take] = self.history(p, 0)
        self.assertEqual(take['qa']['problems'][0]['detail'], 'The picture does not move.')

    def test_a_take_pinned_in_the_edits_goes_into_the_film(self):
        p = self.project([{'keep': 52}])
        self.run_all(p, Judge({0: lambda step, n: SOFT if n == 0 else OK}))
        self.assertEqual(status.chosen_takes(p)[0]['take'], 2)
        write_json(p.root / 'plan' / 'edits.json', {'parts': {'0': {'pinned_take': 1}}})
        self.assertEqual(status.chosen_takes(p)[0]['take'], 1)
        write_json(p.root / 'plan' / 'edits.json', {'parts': {'0': {'pinned_take': 7}}})
        self.assertEqual(status.chosen_takes(p)[0]['take'], 2)      # no such take: the chosen one stays

    def test_choosing_a_take_that_does_not_exist(self):
        p = self.project([{'keep': 52}])
        with self.assertRaises(KeyError):
            qa.choose(p, 0, 9)

    def test_use_anyway_accepts_a_soft_take(self):
        p = self.project([{'keep': 52}])
        self.run_all(p, Judge({0: lambda step, n: SOFT}))
        self.assertEqual(status.part_states(p)[0], 'needs_you')
        qa.accept(p, 0, 1)
        take = self.history(p, 0)[0]
        self.assertEqual((take['accepted_by_user'], take['chosen']), (True, True))
        self.assertEqual(status.part_states(p)[0], 'passed')
        self.assertEqual(redo.candidates(p), [])

    def test_a_part_ido_cancelled_is_skipped_by_every_redo(self):
        p = self.project([{'keep': 52}, {'keep': 52}])
        ctx = Ctx(llm=FakeLlm(handler=Judge({0: lambda step, n: SOFT})), jobs=self.jobs, stems=None,
                  clock=lambda: self.jobs.now)
        submit.submit_wave(p, ctx)
        self.jobs.cancel_by_user(self.history(p, 1)[0]['job_id'])
        with patch.object(redo, 'rewrite', self.fix):
            for step in (render.STEP, qa_step.STEP, redo.STEP):
                step.run(p, ctx)
        self.assertEqual(len(self.history(p, 1)), 1)
        self.assertEqual(status.part_states(p)[1], 'cancelled')


if __name__ == '__main__':
    unittest.main()
