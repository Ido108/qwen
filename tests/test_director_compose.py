import os
import re
import unittest
from pathlib import Path

os.environ.setdefault('QWEN_DATA_DIR', str(Path(__file__).resolve().parents[3] / '.engine-tests' / 'director-wp3' /
                                            'data'))
from backend.director.plan import composer
from backend.director.plan.composer import STAMP_SUFFIX, compose, prompt_hash, refset, replace_tokens
from backend.director.plan.stepkit import REALISTIC
from backend.director.schemas import Cast, Character, ScriptPart
from backend.ltx_settings import ref2va_prompt
from backend.prompt_mentions import ImageLabels, image_mentions

KAI = Character(id='C1', name='Kai', kind='user_character', gender='male', identity_marks=['a thick dark brown beard'],
                wardrobe='an orange hoodie', reference={'image_ids': ['img-kai']})
DANA = Character(id='C2', name='Dana', kind='real_person', gender='female', identity_marks=['short red hair'],
                 reference={'person_id': 'p-dana'})
REX = Character(id='C3', name='Rex', kind='invented', gender='male', age='about forty', look='tall and bald',
                wardrobe='a grey suit')
CAST = Cast(characters=[KAI, DANA, REX])
WRITER = ('Shot 1: {C1} leans on the bar from the left and grins at {C2}, his mouth closed. Cut to shot 2, close up: '
          '{C2} sings the chorus into a microphone in front of the band while {C1} claps. Cut to shot 3: {C3} walks in '
          'from the rain with an umbrella of the hotel, his mouth closed. ' + REALISTIC)


def part(prompt=WRITER, **extra):
    return ScriptPart(index=0, cast=['C1', 'C2', 'C3'], writer_prompt=prompt, **extra)


def words(text):
    return re.sub(r'[^\w\s]', ' ', text.casefold()).split()


def subsequence(small, big):
    it = iter(big)
    return all(word in it for word in small)


def server(final, labels, count):
    """What the app server does with a ref2va request: image_mentions with the cleaned labels, then ref2va_prompt."""
    clean = ImageLabels(image_labels=labels).image_labels
    prompt = image_mentions(final, count, 'plain', clean)
    built = ref2va_prompt({'prompt': prompt, 'reference_images': ['x'] * count})
    return next(line for line in built.splitlines() if line.startswith('['))


class TokenTests(unittest.TestCase):
    def test_lineup_tokens(self):
        refs = refset('leads_lineup', [KAI, DANA])
        body = replace_tokens(WRITER, CAST, refs)
        self.assertIn('Kai (number 1 in @Image1, the man with a thick dark brown beard in an orange hoodie) leans', body)
        self.assertIn('grins at Dana (number 2 in @Image1, the woman with short red hair)', body)
        self.assertIn('close up: Dana sings', body)              # later mentions are the name only
        self.assertIn('Rex (about forty, tall and bald, a grey suit) walks', body)    # no picture: words
        self.assertNotIn('{', body)
        self.assertNotRegex(body, r'from @Image')

    def test_separate_tokens(self):
        refs = refset('separate', [KAI, DANA])
        body = replace_tokens(WRITER, CAST, refs)
        self.assertIn('Kai (@Image1) leans', body)
        self.assertIn('Dana (@Image2)', body)
        self.assertEqual(refs.labels, ('man', 'woman'))

    def test_an_unknown_token_is_an_error(self):
        with self.assertRaises(ValueError):
            replace_tokens('Shot 1: {C9} waves.', CAST, refset('leads_lineup', [KAI]))


class ComposeTests(unittest.TestCase):
    def test_lineup_prefix_and_suffix(self):
        final, labels = compose(part(), CAST, {}, refset('leads_lineup', [KAI, DANA]))
        self.assertEqual(labels, ['characters'])
        self.assertTrue(final.startswith('Every shot and every character, including the side characters and the crowd, '
                                         'is in exactly the same style as the reference picture (@Image1). In every shot '
                                         'Kai keeps the thick dark brown beard; Dana keeps the short red hair. '))
        self.assertIn('Everyone is a grown adult', final)
        self.assertTrue(final.endswith(REALISTIC + ' ' + STAMP_SUFFIX))
        given, _ = compose(part(), CAST, {'prefix': 'House style. '}, refset('leads_lineup', [KAI, DANA]))
        self.assertTrue(given.startswith('House style. Shot 1: Kai (number 1'))

    def test_separate_has_no_suffix_and_one_label_per_picture(self):
        final, labels = compose(part(), CAST, {}, refset('separate', [KAI, DANA]))
        self.assertEqual(labels, ['man', 'woman'])
        self.assertNotIn(STAMP_SUFFIX, final)
        self.assertTrue(final.endswith(REALISTIC))

    def test_t2v_has_no_pictures(self):
        final, labels = compose(part(engine='t2v'), CAST, {}, refset('leads_lineup', [KAI, DANA]))
        self.assertEqual(labels, [])
        self.assertTrue(final.startswith('In every shot Kai keeps'))
        no_refs, labels = compose(part(), CAST, {}, refset('leads_lineup', []))
        self.assertEqual(labels, [])
        self.assertNotIn('@Image', no_refs.replace('(@Image', ''))

    def test_a_part_with_its_own_picture_of_a_character(self):
        from backend.director.plan.parts import with_pictures
        from backend.director.schemas import PartPicture
        cast = Cast.model_validate({'characters': [
            {'id': 'C1', 'name': 'Kai', 'kind': 'invented', 'gender': 'male', 'identity_marks': ['a dark beard'],
             'wardrobe': 'A red jacket.', 'reference': {'image_ids': ['a.png'], 'stamp': 1}},
            {'id': 'C2', 'name': 'Tal', 'kind': 'invented', 'gender': 'male', 'reference': {'image_ids': ['b.png'], 'stamp': 2}}]})
        seen = with_pictures(cast, {'C1': PartPicture(image_id='z.png', identity_marks=['grey zombie skin', 'a dark beard'])})
        kai, tal = seen.characters
        self.assertEqual((kai.reference.image_ids, kai.reference.stamp, kai.wardrobe), (['z.png'], 1, 'A red jacket.'))
        self.assertIn('grey zombie skin', composer.short_description(kai))
        self.assertEqual(tal, cast.characters[1])
        self.assertNotEqual(refset('leads_lineup', seen.characters).hash, refset('leads_lineup', cast.characters).hash)
        self.assertIs(with_pictures(cast, {}), cast)

    def test_a_name_or_genre_that_means_singing_leaves_the_prompt(self):
        cast = Cast.model_validate({'characters': [{'id': 'C1', 'name': 'Lead Singer', 'kind': 'invented',
                                                    'gender': 'male'}]})
        self.assertEqual(composer.unsung('The slim Lead Singer turns. 1983 horror-musical film still.', cast),
                         'The slim Lead Man turns. 1983 horror film still.')
        self.assertEqual(composer.unsung('The bearded singer waves to two singers.', cast),
                         'The bearded man waves to two men.')

    def test_the_mouth_sentence_says_when_nobody_sings(self):
        # the guide carries the whole song: without it the lips follow the beat in a part with no words
        self.assertEqual(composer.mouth_sentence(0, False), composer.QUIET)
        self.assertEqual(composer.mouth_sentence(2, True), composer.BETWEEN)
        self.assertEqual(composer.mouth_sentence(1, False), composer.OFF_SCREEN)
        # a few short shouts over a long beat: name the moments and drop "clear lip movements"
        from types import SimpleNamespace as L
        shouts = [L(at=0.29, dur=0.16), L(at=0.45, dur=0.02), L(at=1.61, dur=0.36), L(at=7.95, dur=0.16)]
        self.assertEqual(composer.few_words(shouts, 8.1, 0.7), [0.29, 1.61, 7.95])
        self.assertEqual(composer.few_words(shouts, 8.1, 5.0), [])                  # a part mostly sung
        self.assertIn('0.3, 1.6 and 8.0 seconds', composer.mouth_sentence(4, True, [0.29, 1.61, 7.95]))
        # a part sung most of the time: the stretches of words are named, so the pauses stay silent
        lines = [L(at=0.2, dur=2.0), L(at=2.5, dur=1.0), L(at=5.0, dur=2.4)]
        self.assertEqual(composer.word_spans(lines), [(0.2, 3.5), (5.0, 7.4)])
        self.assertIn('at about 0.2 to 3.5 and 5.0 to 7.4 seconds',
                      composer.mouth_sentence(3, True, [], composer.word_spans(lines)))
        for sentence in (composer.QUIET, composer.OFF_SCREEN, composer.BETWEEN, composer.TIMED, composer.SPARSE):
            self.assertNotRegex(sentence, r'(?i)(sing\w*|lips?|music|beat)')
        self.assertEqual(composer.sparse_singing('Kai sings with clear lip movements, medium close-up'),
                         'Kai sings only the few short words, medium close-up')
        # each shot says what is heard in its own seconds: words, one held note, a few words, nothing
        sing = 'Kai sings with clear lip movements, close-up.'
        four = f'Shot 1: {sing} Cut to shot 2: {sing} Cut to shot 3: {sing} Cut to shot 4: {sing}'
        told = composer.shot_mouths(four, [(0, 3), (3, 6), (6, 9), (9, 12)], [(0.2, 2.8), (3.1, 6.0), (6.2, 7.0)],
                                    [(3.4, 6.0)])
        self.assertEqual(told, f'Shot 1: {sing} Cut to shot 2: Kai {composer.SING_HELD}, close-up. Cut to shot 3: Kai '
                               f'{composer.SING_PARTLY}, close-up. Cut to shot 4: Kai {composer.SILENT}, close-up.')
        self.assertEqual(composer.shot_mouths(four, [(0, 6), (6, 12)], [(0.2, 2.8)], []), four)   # another shot count
        self.assertIn(composer.SING_AND_HOLD, composer.shot_mouths(f'Shot 1: {sing}', [(0, 6)], [(0.2, 5.8)], [(4, 5.8)]))
        # where the voice is heard decides, not the word ends: a word that goes on with no new word is a held note
        from types import SimpleNamespace as W
        said = [W(type='word', start=10.2), W(type='word', start=10.8), W(type='word', start=14.5)]
        self.assertEqual(composer.heard_voice(said, [(10.1, 13.6), (14.4, 15.0), (30, 31)], 10.0, 6.0),
                         ([(0.1, 3.6), (4.4, 5.0)], [(0.8, 3.6)]))
        timeline = composer.voice_timeline([(0.1, 3.6), (4.4, 5.0)], [(0.8, 3.6)], 6.0)
        self.assertIn('only at about 0.1 to 3.6, 4.4 to 5.0 seconds', timeline)
        self.assertIn('at about 0.8 seconds one word is held long', timeline)
        self.assertIn('from about 3.6 to 4.4 seconds nothing is heard', timeline)
        self.assertIn('after about 5.0 seconds the mouth stays closed', timeline)
        self.assertEqual(composer.voice_timeline([(0.0, 6.0)], [], 6.0), '')
        self.assertEqual(composer.voice_timeline([], [], 6.0), '')
        self.assertNotRegex(composer.SILENT, r'(?i)(sing\w*|lips?|music|beat)')
        prompt = f'Shot 1: A street, mouth closed. {REALISTIC}'
        self.assertEqual(composer.with_mouth(prompt, REALISTIC, composer.QUIET),
                         f'Shot 1: A street, mouth closed. {composer.QUIET} {REALISTIC}')
        self.assertEqual(composer.with_mouth('Shot 1: A street.', REALISTIC, composer.QUIET),
                         f'Shot 1: A street. {composer.QUIET}')

    def test_hash_is_stable_and_changes_with_each_input(self):
        refs = refset('leads_lineup', [KAI, DANA])
        final, _ = compose(part(), CAST, {}, refs)
        base = prompt_hash(final, 'ref2va', 1344, 768, refs, 'mix')
        self.assertEqual(base, prompt_hash(*compose(part(), CAST, {}, refset('leads_lineup', [KAI, DANA]))[:1],
                                           'ref2va', 1344, 768, refs, 'mix'))
        self.assertTrue(base.startswith('sha256:'))
        others = {prompt_hash(final + '.', 'ref2va', 1344, 768, refs, 'mix'),
                  prompt_hash(final, 't2v', 1344, 768, refs, 'mix'),
                  prompt_hash(final, 'ref2va', 768, 1344, refs, 'mix'),
                  prompt_hash(final, 'ref2va', 1344, 768, refset('leads_lineup', [DANA, KAI]), 'mix'),
                  prompt_hash(final, 'ref2va', 1344, 768, refs, 'silence')}
        self.assertEqual(len(others | {base}), 6)

    def test_refset_files_follow_the_content(self):
        a = refset('leads_lineup', [KAI, DANA])
        self.assertRegex(a.files[0], r'^refs/lineup_[0-9a-f]{12}\.png$')
        self.assertEqual(a, refset('leads_lineup', [KAI, DANA]))
        self.assertNotEqual(a.hash, refset('leads_lineup', [KAI, DANA], heights={'C1': 1200}).hash)
        self.assertNotEqual(a.hash, refset('part_cast_lineup', [KAI, DANA]).hash)
        faces = refset('separate', [KAI, DANA])
        self.assertEqual(len(faces.files), 2)
        self.assertTrue(all(re.match(r'^refs/face_[0-9a-f]{12}\.png$', f) for f in faces.files))


class RoundTripTests(unittest.TestCase):
    """The final prompt goes through the real server code; every writer word must reach the model."""

    def check(self, mode, count):
        refs = refset(mode, [KAI, DANA])
        final, labels = compose(part(), CAST, {}, refs)
        summary = server(final, labels, count)
        writer = words(re.sub(r'\{C\d\}', ' ', WRITER))
        self.assertTrue(subsequence(writer, words(summary)), summary)
        self.assertNotRegex(summary, r'@Image|Image \d')
        return summary

    def test_lineup(self):
        summary = self.check('leads_lineup', 1)
        self.assertIn('Kai (number 1 in <Subject 1>, the man with a thick dark brown beard', summary)
        self.assertIn('Dana (number 2 in <Subject 1>, the woman with short red hair)', summary)
        self.assertIn('the same style as the reference picture (<Subject 1>)', summary)

    def test_separate(self):
        summary = self.check('separate', 2)
        self.assertIn('Kai (<Subject 1>) leans', summary)
        self.assertIn('Dana (<Subject 2>)', summary)

    def test_without_the_parenthesis_the_backend_eats_words(self):
        # the reason for the parenthesis: a bare "@Image1" after the writer's words loses them
        summary = server('Shot 1: the dog next to @Image1 barks.', ['man'], 1)
        self.assertNotIn('dog', summary)


if __name__ == '__main__':
    unittest.main()
