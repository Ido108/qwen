"""What each edit invalidates (design 3.5), on a finished stand-in project: what re-runs, what is marked, and that no
finished take is lost."""
import unittest
from backend.director import runner
from backend.director.project import Project
from tests.test_director_routes import RouteCase


class EditTableTests(RouteCase):
    def setUp(self):
        super().setUp()
        self.project_id = self.create()
        self.run_to(self.project_id, 'done')
        self.url = f'/api/director/projects/{self.project_id}'
        self.takes = self.take_ids()
        self.attempts = self.step_attempts()

    def take_ids(self):
        return {k: [t['job_id'] for t in v] for k, v in Project.open(self.project_id).takes().items()}

    def step_attempts(self):
        return {n: s.attempts for n, s in Project.open(self.project_id).manifest().steps.items()}

    def settle(self):
        """Builds again (the page's button after a change) and waits."""
        runner.start(self.project_id)
        runner.wait(self.project_id)

    def assert_takes_kept(self):
        now = self.take_ids()
        for key, jobs in self.takes.items():
            self.assertEqual(now[key][:len(jobs)], jobs, key)

    def parts(self):
        return self.view(self.project_id)['parts']

    def test_speaker_rename_recomputes_nothing(self):
        self.client.put(f'{self.url}/speakers', json={'renames': {'S1': 'Doron'}})
        self.settle()
        self.assertFalse(any(p['needs_rewrite'] or p['outdated'] for p in self.parts()))
        changed = {n for n, a in self.step_attempts().items() if a != self.attempts.get(n)}
        self.assertLessEqual(changed, {'qa', 'assemble'})      # stand-in qa settles once after the first pass
        self.assert_takes_kept()

    def test_line_reassigned_marks_only_the_parts_holding_it(self):
        lines = self.view(self.project_id)['analysis']['lines']
        last = lines[-1]
        self.client.put(f'{self.url}/speakers', json={'line_speaker': [{'line': last['id'], 'speaker': 'S1'}]})
        marked = [p['index'] for p in self.parts() if p['needs_rewrite']]
        holding = [p['index'] for p in self.parts() if p['start'] < last['end'] and p['end'] > last['start']]
        self.assertEqual(marked, holding)
        self.assert_takes_kept()

    def test_section_border_changed_after_rendering_marks_the_parts_at_the_border(self):
        structure = self.view(self.project_id)['analysis']['structure']
        moved = [{**structure[0], 'end': 6.0}, {**structure[1], 'start': 6.0}]
        self.client.put(f'{self.url}/sections', json={'sections': moved})
        marked = [p['index'] for p in self.parts() if p['needs_rewrite']]
        self.assertTrue(marked)
        self.assertTrue(all(p['start'] <= 6.05 and p['end'] >= 3.95 for p in self.parts() if p['index'] in marked))
        self.assert_takes_kept()

    def test_cast_look_changed_marks_the_parts_of_that_character_outdated_until_a_new_take(self):
        self.client.put(f'{self.url}/cast', json={'characters': [{'id': 'C1', 'identity_marks': ['thick beard']}]})
        self.assertTrue(all(p['outdated'] for p in self.parts()))
        self.client.post(f'{self.url}/parts/0/rerender', json={})
        runner.wait(self.project_id)
        parts = self.parts()
        self.assertFalse(parts[0]['outdated'])
        self.assertTrue(parts[1]['outdated'])
        self.assert_takes_kept()

    def test_part_border_moved_rewrites_the_two_parts_and_keeps_every_take(self):
        before = self.parts()
        self.client.post(f'{self.url}/parts/1/border', json={'end': before[1]['end'] + 0.5})
        runner.wait(self.project_id)
        project = Project.open(self.project_id)
        script = project.read('plan/script.json')['parts']
        self.assertIn('border', script[1]['writer_prompt'])
        self.assertIn('border', script[2]['writer_prompt'])
        self.assertNotIn('border', script[0]['writer_prompt'])
        self.assertEqual(project.chat(), [])                    # a border move is not a chat note
        self.assertEqual(self.step_attempts()['write'], self.attempts['write'])
        self.assert_takes_kept()

    def test_writer_prompt_edited_changes_only_that_part(self):
        self.client.put(f'{self.url}/parts/2', json={'writer_prompt': 'Shot 1: {C1} runs.'})
        self.settle()
        script = Project.open(self.project_id).read('plan/script.json')['parts']
        self.assertEqual(script[2]['final_prompt'], 'Shot 1: the man runs.')
        self.assertEqual(self.step_attempts()['write'], self.attempts['write'])
        self.assertEqual(self.take_ids(), self.takes)            # a finished take stays; a new one only on Render again
        self.assert_takes_kept()

    def test_note_with_parts_rewrites_those_parts(self):
        self.client.post(f'{self.url}/messages', json={'text': 'Under the rain.', 'parts': [1]})
        runner.wait(self.project_id)
        script = Project.open(self.project_id).read('plan/script.json')['parts']
        self.assertEqual(['Under the rain.' in s['writer_prompt'] for s in script], [False, True, False])
        self.assertEqual(self.step_attempts()['write'], self.attempts['write'])
        self.assert_takes_kept()

    def test_brief_changed_after_the_plan_shows_plan_out_of_date_without_rewriting(self):
        self.client.patch(self.url, json={'brief': 'a quiet morning'})
        self.settle()
        steps = {s['name']: s['state'] for s in self.view(self.project_id)['steps']}
        self.assertEqual(steps['write'], 'pending')
        self.assertEqual(self.step_attempts()['write'], self.attempts['write'])
        self.assert_takes_kept()

    def test_locked_parts_survive_write_the_plan_again(self):
        self.client.put(f'{self.url}/parts/0', json={'locked': True})
        old = Project.open(self.project_id).read('plan/script.json')['parts'][0]['writer_prompt']
        Project.open(self.project_id).update('plan/script.json', lambda s: s)
        self.client.post(f'{self.url}/plan/rewrite', json={'keep_locked': True})
        runner.wait(self.project_id)
        self.assertEqual(Project.open(self.project_id).read('plan/script.json')['parts'][0]['writer_prompt'], old)
        self.assertEqual(self.step_attempts()['write'], self.attempts['write'] + 1)
        self.assert_takes_kept()


if __name__ == '__main__':
    unittest.main()
