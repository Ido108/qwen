import unittest
from backend.director.plan import policy


class PolicyTests(unittest.TestCase):
    def test_hard_rules_block_at_every_level(self):
        for level in policy.LEVELS:
            self.assertTrue(policy.problems('two kids play in the park', level))
            self.assertTrue(policy.problems('a teenager dances', level))
            self.assertTrue(policy.problems('a close up of the crotch', level))
            self.assertTrue(policy.problems('gore everywhere', level))
            self.assertTrue(policy.problems('a forced kiss', level))

    def test_word_borders_keep_other_words_out(self):
        self.assertEqual(policy.problems('her boyfriend and his girlfriend share a kiss', 'clean'), [])
        self.assertEqual(policy.problems('a cumbersome box on the dumbbell rack', 'clean'), [])

    def test_blood_only_when_action_is_allowed(self):
        self.assertTrue(policy.problems('blood on the floor', 'bold'))
        self.assertEqual(policy.problems('blood on the floor', 'bold', action_allowed=True), [])

    def test_levels(self):
        self.assertTrue(policy.problems('he walks out shirtless', 'clean'))
        self.assertEqual(policy.problems('he walks out shirtless', 'implied'), [])
        self.assertTrue(policy.problems('they lie naked', 'implied'))
        self.assertEqual(policy.problems('they lie naked', 'bold'), [])

    def test_a_real_person_never_gets_level_content(self):
        self.assertTrue(policy.problems('he walks out shirtless', 'bold', real_person=True))
        self.assertEqual(policy.problems('he walks out in a suit', 'bold', real_person=True), [])

    def test_the_brief_lowers_never_raises(self):
        self.assertEqual(policy.effective_level('bold', 'a family-friendly clip'), 'clean')
        self.assertEqual(policy.effective_level('implied', 'קליפ לכל המשפחה'), 'clean')
        self.assertEqual(policy.effective_level('clean', 'make it explicit and erotic'), 'clean')
        self.assertTrue(policy.brief_asks_more('make it explicit', 'implied'))
        self.assertTrue(policy.brief_asks_more('a little flirty innuendo', 'clean'))
        self.assertFalse(policy.brief_asks_more('a little flirty innuendo', 'implied'))
        self.assertFalse(policy.brief_asks_more('make it explicit', 'bold'))

    def test_risk_words_are_logged_not_blocking(self):
        self.assertEqual(policy.risk_words('a tiny dog drinks beer by the bed'), ['bed', 'beer', 'tiny'])
        self.assertEqual(policy.problems('a tiny dog drinks beer by the bed', 'clean'), [])


if __name__ == '__main__':
    unittest.main()
