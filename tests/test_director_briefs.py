import json
import unittest
from backend.director.plan import briefs
from backend.director.plan.playbooks import FORMATS, SECTIONS, load


def data(user):
    return json.loads(user.split('DATA:\n', 1)[1])


class PlaybookTests(unittest.TestCase):
    def test_every_format_loads_with_every_section(self):
        for name in FORMATS:
            pb = load(name)
            for section in SECTIONS:
                self.assertTrue(pb.sections.get(section), (name, section))
            self.assertEqual(pb.versions, {'general': 1, name: 3 if name == 'music_clip' else 1})
            self.assertIn(pb.config['grid']['mode'], ('music', 'speech'))
            self.assertLess(pb.config['words']['min'], pb.config['words']['max'])

    def test_a_format_section_replaces_the_general_one_and_config_merges(self):
        general, music = load('general'), load('music_clip')
        self.assertNotEqual(general.sections['What this format is'], music.sections['What this format is'])
        self.assertEqual(general.sections['Hard limits'], music.sections['Hard limits'])
        self.assertEqual(music.config['grid']['mode'], 'music')
        self.assertEqual(music.config['grid']['line_gap'], general.config['grid']['line_gap'])
        self.assertEqual(music.config['grid']['min_part'], 5.0)

    def test_shots_by_length(self):
        music = load('music_clip')
        self.assertEqual([music.shots_for(s) for s in (2.6, 4.0, 5.7, 120)], [(1, 2), (1, 2), (2, 2), (3, 4)])

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            load('opera')

    def test_no_dashes_in_the_playbooks(self):
        for name in ('general', *FORMATS):
            text = (load(name) and __import__('backend.director.plan.playbooks', fromlist=['FOLDER']).FOLDER /
                    f'{name}.md').read_text(encoding='utf-8')
            self.assertNotRegex(text, '[\u2013\u2014]', name)


class BriefTests(unittest.TestCase):
    PB = load('music_clip')

    def test_every_brief_has_its_sections_json_only_and_a_data_block(self):
        calls = [briefs.classify(self.PB, {'a': 1}), briefs.structure(self.PB, {'a': 1}),
                 briefs.cast(self.PB, {'a': 1}), briefs.script_write(load('dialogue_scene'), {'a': 1}),
                 briefs.voice_cast(self.PB, {'a': 1}), briefs.design_pick(self.PB, {'a': 1}),
                 briefs.coverage_music(self.PB, {'a': 1}, []), briefs.coverage_speech(self.PB, {'a': 1}, []),
                 briefs.story(self.PB, {'a': 1}, []), briefs.write(self.PB, 'implied', {'a': 1}, []),
                 briefs.check(self.PB, 'implied', {'a': 1}, [], []), briefs.critic(self.PB, 'implied', {'a': 1}, []),
                 briefs.fix(self.PB, 'implied', {'a': 1}, [])]
        for system, user in calls:
            self.assertIn('## Role', system)
            self.assertTrue(system.endswith(briefs.JSON_ONLY))
            self.assertEqual(data(user)['a'], 1)
            self.assertNotRegex(system + user, '[\u2013\u2014]')

    def test_the_writer_gets_every_write_section_and_the_level(self):
        for level in ('clean', 'implied', 'bold'):
            system, _ = briefs.write(self.PB, level, {}, [])
            for section in briefs.WRITE_SECTIONS:
                self.assertIn(f'## {section}\n', system)
            self.assertIn(briefs.LEVEL_TEXT[level], system)
        self.assertIn('every lip-sync shot', briefs.write(self.PB, 'clean', {}, [])[0])

    def test_notes_issues_and_the_draft_go_into_data(self):
        _, user = briefs.write(self.PB, 'clean', {'parts': []}, ['more rain'])
        self.assertEqual(data(user)['notes_from_the_user'], ['more rain'])
        self.assertNotIn('notes_from_the_user', data(briefs.write(self.PB, 'clean', {}, [])[1]))
        _, user = briefs.structure(self.PB, {}, ['sections overlap'])
        self.assertEqual(data(user)['your_last_answer_had_these_problems'], ['sections overlap'])
        _, user = briefs.check(self.PB, 'clean', {}, [{'index': 0}], [])
        self.assertEqual(data(user)['draft'], [{'index': 0}])

    def test_the_critic_names_the_playbook_limits(self):
        system, _ = briefs.critic(self.PB, 'clean', {}, [])
        self.assertIn('at most 8 crowd parts, 6 sky shots, 5 silhouettes, a place at most 3 times', system)

    def test_structure_labels_follow_the_format(self):
        self.assertIn('chorus', briefs.structure(self.PB, {})[0])
        self.assertIn('labels act', briefs.structure(load('story_ad'), {})[0])
        self.assertIn('labels segment', briefs.structure(load('podcast_interview'), {})[0])

    def test_hebrew_stays_hebrew_in_data(self):
        _, user = briefs.story(self.PB, {'brief': 'קליפ שמח'}, [])
        self.assertIn('קליפ שמח', user)


if __name__ == '__main__':
    unittest.main()
