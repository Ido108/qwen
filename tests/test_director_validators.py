import unittest
from backend.director.plan import validators as v
from backend.director.plan.stepkit import REALISTIC
from backend.director.plan.timing import shot_table
from backend.director.schemas import Cast, Character, GridPart, ScriptPart

CAST = Cast(characters=[
    Character(id='C1', name='Kai', kind='user_character', gender='male', identity_marks=['a thick dark beard'],
              reference={'image_ids': ['img1']}),
    Character(id='C2', name='Dana', kind='user_character', gender='female', reference={'image_ids': ['img2']}),
    Character(id='C3', name='Rex', kind='invented', gender='male')])
GOOD = ('Shot 1: {C1} walks into a small neon bar at night and waves to the crowd, his mouth closed, warm light on '
        'the wooden counter. Cut to shot 2, close up: {C1} sings into an old silver microphone, eyes shut, the crowd '
        'cheering behind him in soft focus. Cut to shot 3: {C2} raises a glass of water and laughs with friends at a '
        'round table, her mouth closed, colored lights sweeping the room. ' + REALISTIC)


def grid_part(kind='sung'):
    return GridPart(index=4, start=10.0, end=15.75, first_frame=240, keep=138, render=158, kind=kind)


def ctx(**extra):
    gp = extra.pop('grid_part', grid_part())
    return v.PlanCtx(grid_part=gp, timing=shot_table(gp, extra.pop('shots', 3)), cast=CAST,
                     words=extra.pop('words', (40, 190)), ending=REALISTIC, **extra)


def part(prompt=GOOD, **extra):
    return ScriptPart(**{'index': 4, 'cast': ['C1', 'C2'], 'lipsync': 'C1', 'shots': 3, 'lipsync_shot': 2,
                         'writer_prompt': prompt, **extra})


def rules(prompt=GOOD, context=None, **extra):
    return sorted({i.rule for i in v.validate_part(part(prompt, **extra), context or ctx())})


class RuleTests(unittest.TestCase):
    def test_a_good_part_passes(self):
        self.assertEqual(v.validate_part(part(), ctx()), [])

    def test_rule_1_index_and_lip_sync_on_a_silent_part(self):
        self.assertEqual(rules(index=5), [1])
        self.assertIn(1, rules(context=ctx(grid_part=grid_part('instrumental'))))
        script = v.validate_script([part(), part()], [grid_part(), grid_part().model_copy(update={'index': 5})])
        self.assertEqual([i.detail for i in script], ['part 5 is missing', 'part 4 is written twice'])

    def test_rule_2_markers(self):
        self.assertEqual(rules('Opening. ' + GOOD), [2])
        self.assertEqual(rules(GOOD.replace('Cut to shot 3', 'Cut to shot 4')), [2])
        self.assertIn(2, rules(context=ctx(shots=2)))
        self.assertEqual(v.split_shots('Shot 1: a. Cut to shot 2, wide, 2 seconds: b.'),
                         [(1, 'a. '), (2, 'b.')])

    def test_rule_3_word_count(self):
        self.assertEqual(rules(context=ctx(words=(10, 30))), [3])

    def test_rule_4_ending(self):
        self.assertEqual(rules(GOOD.replace(REALISTIC, 'The end.')), [4])

    def test_rule_5_tokens_and_cast(self):
        self.assertEqual(rules(GOOD.replace('{C2}', '{C3}')), [5])                 # C3 is not in the part's cast
        self.assertEqual(rules(GOOD.replace('Shot 1: {C1}', 'Shot 1: Kai')), [5])  # first mention must be the token
        self.assertEqual(rules(cast=['C1', 'C2', 'C9']), [5])
        # an unreferenced character may be named without a token
        self.assertEqual(rules(GOOD.replace('{C2}', 'Rex'), cast=['C1', 'C3']), [])

    def test_rule_6_lip_sync_words_and_closed_mouths(self):
        self.assertEqual(rules(GOOD.replace('her mouth closed', 'smiling')), [6])
        self.assertEqual(rules(GOOD.replace('laughs with', 'talks with')), [6])          # second lip-sync shot
        self.assertEqual(rules(lipsync=None, lipsync_shot=None), [6])                     # sings without lip sync
        self.assertEqual(rules(lipsync_shot=3), [6])
        no_people = ('Shot 1: rain runs down a dark window, neon signs blur outside. ' + REALISTIC)
        self.assertEqual(v.validate_part(part(no_people, cast=[], lipsync=None, lipsync_shot=None, shots=1),
                                         ctx(shots=1, words=(5, 190))), [])

    def test_rule_7_dashes_raw_images_and_the_trap(self):
        self.assertEqual(rules(GOOD.replace('night and', 'night \u2014 and')), [7])
        self.assertEqual(rules(GOOD.replace('night and', 'night \u2013 and')), [7])
        self.assertEqual(rules(GOOD.replace('{C2} raises', 'the woman of @Image2 raises')), [7])
        for text in ('the hat from @Image1', 'a man of @Image2', 'standing in @Image3', 'the hat of the man of @Image1'):
            self.assertTrue(v.TRAP.search(text), text)
        for text in ('Kai (@Image1)', 'Kai (number 1 in the lineup)', 'the image of a man'):
            self.assertFalse(v.TRAP.search(text), text)

    def test_rule_8_policy(self):
        self.assertEqual(rules(GOOD.replace('friends', 'two kids')), [8])
        self.assertEqual(rules(GOOD.replace('a glass of water', 'a bloody knife')), [8])
        self.assertEqual(rules(GOOD.replace('a glass of water', 'a bloody knife'), ctx(action_allowed=True)), [])
        self.assertEqual(rules(GOOD.replace('walks into', 'walks shirtless into'), ctx(level='clean')), [8])
        self.assertEqual(rules(GOOD.replace('walks into', 'walks shirtless into'), ctx(level='implied')), [])
        real = Cast(characters=[CAST.characters[0].model_copy(update={'kind': 'real_person'}), CAST.characters[1]])
        context = ctx(level='bold')
        context.cast = real
        self.assertEqual(rules(GOOD.replace('walks into', 'walks shirtless into'), context), [8])
        # a real person the prompt names counts too, even when the part's cast leaves him out
        context = ctx(level='bold')
        context.cast = real
        issues = v.validate_part(part(GOOD.replace('round table', 'round table, Kai shirtless'), cast=['C2']), context)
        self.assertIn('a real person never appears in this content: shirtless', [i.detail for i in issues])
        context = ctx()
        v.validate_part(part(GOOD.replace('water', 'wine')), context)
        self.assertEqual(context.risks, ['small', 'wine'])

    def test_rule_9_brand_and_show_names(self):
        self.assertEqual(rules(GOOD.replace('water', 'Coca-Cola')), [9])
        self.assertEqual(rules(GOOD.replace('neon bar', 'Moonlight bar'), ctx(banned=('Moonlight',))), [9])
        mario = Cast(characters=[CAST.characters[0].model_copy(update={'name': 'Mario'}), CAST.characters[1]])
        context = ctx()
        context.cast = mario
        self.assertEqual(rules(context=context), [])           # a cast name is not a brand

    def test_rule_10_text_risks_are_rewritten(self):
        self.assertEqual(v.fix_text_risks('he holds two beer cans and bottles'),
                         'he holds two plain unlabeled beer cans and plain unlabeled bottles')
        self.assertEqual(v.fix_text_risks('plain unlabeled bottles'), 'plain unlabeled bottles')
        self.assertEqual(v.fix_text_risks('football players with numbers run'), 'adult athlete in a plain jersey run')

    def test_rule_11_no_five_word_quotes(self):
        quotes = v.five_grams(['I walk into the neon bar tonight'])
        self.assertEqual(rules(context=ctx(quotes=quotes)), [])
        quoted = GOOD.replace('waves to the crowd', 'says I walk into the neon bar')
        self.assertIn(11, rules(quoted.replace('says', 'mimes'), ctx(quotes=quotes)))
        self.assertNotIn(11, rules(quoted.replace('says', 'mimes'), ctx(quotes=quotes, may_quote=True)))
        four = GOOD.replace('waves to the crowd', 'mimes walk into the neon')
        self.assertNotIn(11, rules(four, ctx(quotes=quotes)))

    def test_cast_in(self):
        self.assertEqual(v.cast_in('{C1} and Dana dance', CAST), ['C1', 'C2'])


if __name__ == '__main__':
    unittest.main()
