"""The planning steps end to end on CPU: classify to compose for every format, with FakeLlm writing valid parts from
the DATA it is sent, FakeJobApi for the character designs, and no network."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRATCH = Path(__file__).resolve().parents[3] / '.engine-tests' / 'director-wp3'
os.environ.setdefault('QWEN_DATA_DIR', str(SCRATCH / 'data'))

from backend.director.plan import store
from backend.director.plan.stepkit import CARTOON, REALISTIC
from backend.director.schemas import Beats, Grid, Input, Script, SongLine, Speakers, Timing, Words
from backend.director.steps import (cast, classify, compose, coverage, design, fix, grid, script_write, story,
                                    structure, timing, validate, voice_cast, write)
from backend.director.steps.base import Ctx, input_hash
from backend.llm.api import LlmError
from tests.director_fakes import FIXTURES, FakeJobApi, FakeLlm
from tests.test_director_grid import two_speakers

ORDER = (classify, structure, cast, script_write, voice_cast, design, grid, coverage, timing, story, write, validate,
         fix, compose)
PNG = b'\x89PNG\r\n\x1a\n' + b'0' * 64


def data_of(request):
    return json.loads(request['user'].split('DATA:\n', 1)[1])


def prompt_for(part: dict, data: dict, broken: bool = False) -> str:
    """A prompt that meets every code rule for this part, built only from what the writer is sent."""
    on_screen = [c['id'] for c in data['cast'] if c['on_screen']]
    visible = []
    for shot in (part.get('coverage') or {}).get('shots') or []:
        for cid in shot['description'].get('visible', []):
            if cid not in visible:
                visible.append(cid)
    chars = visible or on_screen
    lip = part.get('lipsync') or {}
    verb = 'sings' if data['format'] == 'music_clip' else 'speaks'
    place = (part.get('story') or {}).get('setting') or 'a quiet room'
    shots = []
    for k in range(1, part['shots'] + 1):
        marker = 'Shot 1: ' if k == 1 else f'Cut to shot {k}: '
        if lip and k in lip['shots']:
            shots.append(f'{marker}{{{lip["character"]}}} {verb} warmly toward the camera in {place}, soft light.')
        else:
            # songs: one character per part, so parts differ in cast; speech: the visible people in turn
            who = chars[(part['index'] if data['format'] == 'music_clip' else k - 1) % len(chars)]
            shots.append(f'{marker}{{{who}}} waits near a wooden table in {place}, mouth closed, soft light.')
    low, high = data['words_per_part']
    ending = '' if broken else ' ' + data['ending_sentence']
    while len((' '.join(shots) + ending).split()) < low:
        shots[0] += ' The camera glides past green plants.'
    text = ' '.join(shots) + ending
    assert len(text.split()) <= high, part['index']
    return text


def written(part: dict, data: dict, broken: bool = False) -> dict:
    return {'index': part['index'], 'shots': part['shots'], 'setting': (part.get('story') or {}).get('setting', ''),
            'idea': (part.get('story') or {}).get('idea', 'a moment'), 'line_plan': [],
            'lipsync': (part.get('lipsync') or {}).get('character'), 'prompt': prompt_for(part, data, broken)}


class Writer:
    """FakeLlm handler: answers every planning call of one scenario. `broken` parts are written without the ending by
    the writer and its checker, so the fix step has work."""

    def __init__(self, fmt: str, cast_answer: dict | None = None, broken: tuple[int, ...] = ()):
        self.fmt, self.cast_answer, self.broken = fmt, cast_answer, set(broken)

    def __call__(self, step, index, request):
        data = data_of(request)
        if step == 'classify':
            return {'format': self.fmt, 'confidence': 0.9, 'why': 'a song with a beat', 'language': 'en'}
        if step == 'structure':
            duration = data['duration']
            if self.fmt == 'music_clip':
                return {'sections': [{'label': 'intro', 'start': 0, 'end': 20.7},
                                     {'label': 'verse', 'start': 20.7, 'end': duration}],
                        'story_beats': [{'at': 30, 'beat': 'the party starts'}], 'hooks': []}
            label = 'act' if self.fmt == 'story_ad' else 'segment'
            return {'sections': [{'label': label, 'start': 0, 'end': duration}]}
        if step == 'cast':
            return self.cast_answer
        if step == 'coverage' and 'cut_candidates' in data:
            return self.coverage(data)
        if step == 'coverage':
            return {'parts': [{'index': p['index'], 'shots': p['shots_range'][0], 'setting': f'place {p["index"]}',
                               'line_plan': []} for p in data['parts']]}
        if step == 'story':
            return {'arc': 'a night that grows', 'peaks': [0],
                    'parts': [{'index': p['index'], 'idea': 'a moment of the piece', 'setting': f'place {p["index"]}'}
                              for p in data['parts']]}
        if step in ('write', 'write_check'):
            return {'parts': [written(p, data, p['index'] in self.broken) for p in data['parts']]}
        if step == 'critic':
            return {'parts': []}
        if step == 'fix':
            return {'parts': [written(p, data) for p in data['parts']]}
        if step == 'design':
            return {'picks': [{'character': c['id'], 'choice': 2, 'why': 'on style'} for c in data['characters']]}
        if step == 'script_write':
            return {'turns': [{'speaker': 'C1' if n % 2 == 0 else 'C2',
                               'text': f'line number {n} of the talk between the two of them'} for n in range(8)],
                    'characters': [
                        {'id': 'C1', 'name': 'Noa', 'kind': 'invented', 'gender': 'female', 'age': 'about thirty'},
                        {'id': 'C2', 'name': 'Amit', 'kind': 'invented', 'gender': 'male', 'age': 'about forty'}]}
        if step == 'voice_cast':
            return {'voices': [{'character': c['id'], 'voice_name': 'Rachel', 'why': 'warm'}
                               for c in data['characters']]}
        raise AssertionError(f'no answer for {step}')

    @staticmethod
    def coverage(data):
        chars = data['speaker_characters']
        on_screen = [c['id'] for c in data['cast'] if c['on_screen']]
        setups = [{'code': 'A', 'shot': 'wide', 'visible': on_screen}]
        setups += [{'code': f'C{c[1:]}', 'shot': 'close', 'visible': [c]} for c in on_screen]
        shots, candidates = [{'setup': 'A', 'start': 0}], data['cut_candidates']
        for n, line in enumerate(data['lines'][1:], 1):
            before = [c for c in candidates if c <= line['on'] + 1e-6]
            char = chars.get(line['speaker'])
            code = 'A' if n % 4 == 0 or char not in on_screen else f'C{char[1:]}'
            if before and before[-1] > shots[-1]['start'] and code != shots[-1]['setup']:
                shots.append({'setup': code, 'start': before[-1]})
        return {'blocking': ['both at the table'], 'setups': setups, 'shots': shots}


class DesignJobs(FakeJobApi):
    """Image jobs leave a picture where design.image_path looks for it."""

    def tick(self):
        super().tick()
        for job in self.jobs.values():
            if job['status'] == 'succeeded':
                self.video_path(job).write_bytes(PNG)


class PlanStepsTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='plan-', dir=SCRATCH))
        self.p = SimpleNamespace(root=self.root)
        self.events = []
        (self.root / 'jobs').mkdir()
        self.jobs = DesignJobs(self.root / 'jobs')

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def project(self, fmt, audio=True, references=(), brief='', **options):
        store.save(self.p, 'input.json', Input(
            id='d20261206-120000-abcdef', created_at=0.0, title='test', brief=brief,
            audio={'upload_id': 'u1'} if audio else None, references=list(references), format=fmt,
            options=options))

    def speech_analysis(self):
        words, speakers = two_speakers()
        store.save(self.p, 'analysis/words.json', words)
        store.save(self.p, 'analysis/speakers.json', speakers)

    def ctx(self, llm, **extra):
        ctx = Ctx(llm=llm, jobs=self.jobs, log=self.events.append, **extra)
        ctx.sleep = lambda seconds: self.jobs.tick()
        return ctx

    def run_plan(self, handler):
        llm = FakeLlm(handler=handler)
        ctx = self.ctx(llm, clock=lambda: 1.0)
        ran = []
        for module in ORDER:
            step = module.STEP
            if not step.applies(self.p):
                continue
            self.assertTrue(input_hash(step, self.p).startswith('sha256:'))
            outputs = step.run(self.p, ctx)
            for path in outputs.values():
                self.assertTrue(Path(path).is_file(), (step.name, path))
            ran.append(step.name)
        return ran, llm

    def assert_valid_script(self):
        script = store.load(self.p, 'plan/script.json', Script)
        grid_parts = store.load(self.p, 'plan/grid.json', Grid).parts
        self.assertEqual([p.index for p in script.parts], [p.index for p in grid_parts])
        timing_parts = {t.index: t for t in store.load(self.p, 'plan/timing.json', Timing).parts}
        for part in script.parts:
            self.assertTrue(part.validation.ok, (part.index, part.validation.issues, part.writer_prompt))
            self.assertFalse(part.needs_rewrite)
            self.assertTrue(part.final_prompt)
            self.assertNotIn('{C', part.final_prompt)
            self.assertNotRegex(part.final_prompt, r'(from|of) @Image')
            self.assertTrue(part.final_prompt_hash.startswith('sha256:'))
            self.assertEqual(part.shots, timing_parts[part.index].shots)
            self.assertNotRegex(part.final_prompt, '[\u2013\u2014]')
        return script

    def speech_cast(self, first_kind='user_character', on_screen=True):
        return {'characters': [
            {'id': 'C1', 'name': 'Noa', 'kind': first_kind, 'gender': 'female', 'on_screen': on_screen,
             'reference': {'image_ids': ['img1']} if on_screen else {}, 'voice': {'speaker': 'S1'}},
            {'id': 'C2', 'name': 'Amit', 'kind': 'user_character', 'gender': 'male',
             'reference': {'image_ids': ['img2']}, 'voice': {'speaker': 'S2'}}],
            'speaker_map': {'S1': 'C1', 'S2': 'C2'}}

    def test_music_clip_from_the_clip3_timeline(self):
        data = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))
        store.save(self.p, 'analysis/words.json', Words.model_validate({'duration': data['duration'],
                                                                       'words': data['words']}))
        b = data['beats']
        store.save(self.p, 'analysis/beats.json', Beats(bpm=b['bpm'], phase=b['phase'], seconds=b['seconds'],
                                                        beat=60 / b['bpm'], bar=240 / b['bpm']))
        song_lines = [SongLine(start=round(data['grid'][v['index']]['first_frame'] / 24 + l['at'], 3),
                               end=round(data['grid'][v['index']]['first_frame'] / 24 + l['at'] + l['dur'], 3),
                               voice=l['voice'], n_words=l['n_words']) for v in data['voices'] for l in v['lines']]
        store.save(self.p, 'analysis/speakers.json', Speakers(song_lines=song_lines))
        self.project('auto', references=[{'image_id': 'img1', 'name': 'Kai'}])
        cast_answer = {'characters': [
            {'id': 'C1', 'name': 'Kai', 'kind': 'user_character', 'gender': 'male',
             'identity_marks': ['a thick dark brown beard'], 'reference': {'image_ids': ['img1', 'not-given']}},
            {'id': 'C2', 'name': 'Tal', 'kind': 'invented', 'gender': 'female', 'look': 'curly black hair'}],
            'speaker_map': {'choir': 'group', 'S9': 'C1'}}
        ran, llm = self.run_plan(Writer('music_clip', cast_answer, broken=(3, 20)))
        self.assertEqual(ran, ['classify', 'structure', 'cast', 'grid', 'coverage', 'timing', 'story', 'write',
                               'validate', 'fix', 'compose'])
        saved_cast = json.loads((self.root / 'plan/cast.json').read_text(encoding='utf-8'))
        self.assertEqual(saved_cast['characters'][0]['reference']['image_ids'], ['img1'])
        self.assertEqual(saved_cast['characters'][0]['reference']['stamp'], 1)
        self.assertEqual(saved_cast['speaker_map'], {'choir': 'group'})
        grid_parts = store.load(self.p, 'plan/grid.json', Grid).parts
        self.assertEqual(sum(p.keep for p in grid_parts), 5453)
        self.assertTrue(any(p.cut_reason == 'section' for p in grid_parts))
        self.assertEqual(len(llm.calls('write')), 3)                 # 29 longer parts in groups of 13
        self.assertEqual(len(llm.calls('write_check')), 3)
        self.assertEqual(len(llm.calls('critic')), 1)
        validation = json.loads((self.root / 'plan/validation.json').read_text(encoding='utf-8'))
        self.assertEqual(sorted(i for i, v in validation['parts'].items() if not v['ok']), ['20', '3'])
        fix_items = [p for call in llm.calls('fix') for p in data_of(call)['parts']]
        self.assertEqual(sorted(p['index'] for p in fix_items), [3, 20])
        self.assertIn('the prompt does not end with the fixed ending sentence', fix_items[0]['problems'])
        script = self.assert_valid_script()
        self.assertTrue(all(p.lipsync is None for p in script.parts))
        self.assertTrue(all(p.audio_source == 'music' for p in script.parts))      # voices lowered, mouths closed
        self.assertEqual(script.style.ending, REALISTIC)
        with_kai = [p for p in script.parts if 'C1' in p.cast]
        self.assertTrue(with_kai)
        for part in with_kai:
            self.assertEqual(part.engine, 'ref2va')
            self.assertEqual(part.reference.mode, 'leads_lineup')
            self.assertEqual(part.reference.image_labels, ['characters'])
            self.assertIn('Kai (number 1 in @Image1, the man with a thick dark brown beard)', part.final_prompt)
        tal_only = [p for p in script.parts if p.cast == ['C2']]
        self.assertTrue(tal_only)
        self.assertTrue(all(p.engine == 't2v' and p.reference is None for p in tal_only))
        self.assertTrue(any(e['type'] == 'llm' for e in self.events))

    def test_keyframe_parts_are_one_shot_each(self):
        data = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))
        store.save(self.p, 'analysis/words.json', Words.model_validate({'duration': data['duration'],
                                                                       'words': data['words']}))
        b = data['beats']
        store.save(self.p, 'analysis/beats.json', Beats(bpm=b['bpm'], phase=b['phase'], seconds=b['seconds'],
                                                        beat=60 / b['bpm'], bar=240 / b['bpm']))
        song_lines = [SongLine(start=round(data['grid'][v['index']]['first_frame'] / 24 + l['at'], 3),
                               end=round(data['grid'][v['index']]['first_frame'] / 24 + l['at'] + l['dur'], 3),
                               voice=l['voice'], n_words=l['n_words']) for v in data['voices'] for l in v['lines']]
        store.save(self.p, 'analysis/speakers.json', Speakers(song_lines=song_lines))
        self.project('auto', references=[{'image_id': 'img1', 'name': 'Kai'}], technique='keyframe')
        cast_answer = {'characters': [{'id': 'C1', 'name': 'Kai', 'kind': 'user_character', 'gender': 'male',
                                       'reference': {'image_ids': ['img1']}}], 'speaker_map': {}}
        self.run_plan(Writer('music_clip', cast_answer))
        timing_parts = store.load(self.p, 'plan/timing.json').get('parts')
        self.assertTrue(timing_parts)
        self.assertEqual({p['shots'] for p in timing_parts}, {1})

    def test_podcast_interview_with_lip_sync_and_a_real_person(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1', 'name': 'Noa'},
                                                      {'image_id': 'img2', 'name': 'Amit', 'person_id': 'p-amit'}])
        ran, llm = self.run_plan(Writer('podcast_interview', self.speech_cast(), broken=(1,)))
        self.assertEqual(ran, ['classify', 'structure', 'cast', 'grid', 'timing', 'story', 'write', 'validate', 'fix',
                               'compose'])
        self.assertEqual(llm.calls('classify'), [])                  # the user chose the format
        coverage_file = json.loads((self.root / 'plan/coverage.json').read_text(encoding='utf-8'))
        self.assertEqual([s['code'] for s in coverage_file['setups']], ['A', 'C1', 'C2'])
        self.assertFalse(any(e['type'] == 'fallback' for e in self.events))
        script = self.assert_valid_script()
        lip = [p for p in script.parts if p.lipsync]
        self.assertTrue(lip)
        for part in lip:
            self.assertEqual(part.audio_source, f'speaker:S{part.lipsync[1:]}')
        amit = [p for p in script.parts if 'C2' in p.cast]
        self.assertTrue(amit and all(p.reference.mode == 'separate' for p in amit))
        noa = [p for p in script.parts if p.cast == ['C1']]
        self.assertTrue(noa and all(p.reference.mode == 'part_cast_lineup' for p in noa))
        self.assertTrue(all(p.audio_source == 'silence' for p in script.parts if not p.lipsync))
        saved_cast = json.loads((self.root / 'plan/cast.json').read_text(encoding='utf-8'))
        self.assertEqual(saved_cast['characters'][1]['kind'], 'real_person')

    def test_dialogue_scene_falls_back_when_the_coverage_answer_is_bad(self):
        self.speech_analysis()
        self.project('dialogue_scene', references=[{'image_id': 'img1'}, {'image_id': 'img2'}])
        writer = Writer('dialogue_scene', self.speech_cast())

        def handler(step, index, request):
            if step == 'coverage':
                return {'setups': [{'code': 'A', 'visible': ['C1', 'C2']}], 'shots': [{'setup': 'A', 'start': 0}]}
            return writer(step, index, request)

        ran, llm = self.run_plan(handler)
        self.assertEqual(len(llm.calls('coverage')), 3)
        self.assertTrue(any(e['type'] == 'fallback' and e['step'] == 'coverage' for e in self.events))
        self.assert_valid_script()

    def test_cartoon_scene_designs_its_characters(self):
        self.speech_analysis()
        self.project('cartoon_scene')
        cast_answer = {'characters': [
            {'id': 'C1', 'name': 'Bolt', 'kind': 'invented', 'gender': 'male', 'look': 'a round blue robot'},
            {'id': 'C2', 'name': 'Pip', 'kind': 'invented', 'gender': 'female', 'look': 'a tall green bird'}],
            'speaker_map': {'S1': 'C1', 'S2': 'C2'}}
        ran, llm = self.run_plan(Writer('cartoon_scene', cast_answer))
        self.assertIn('design', ran)
        self.assertEqual(len([j for j in self.jobs.jobs.values() if j['kind'] == 'image']), 8)
        self.assertEqual(len(llm.calls('design')), 2)
        self.assertEqual(len(llm.calls('design')[0]['attachments']), 4)
        designs = json.loads((self.root / 'plan/designs.json').read_text(encoding='utf-8'))
        picked = designs['characters']['C1']['picked']['job_id']
        self.assertEqual(picked, designs['characters']['C1']['jobs'][1])     # the second design
        script = self.assert_valid_script()
        self.assertEqual(script.style.ending, CARTOON)
        self.assertTrue(all(p.engine == 'ref2va' for p in script.parts if p.cast))
        self.assertEqual(store.cast_of(self.p).characters[0].reference.image_ids, [f'design:{picked}'])

    def test_story_ad_with_an_off_screen_narrator(self):
        self.speech_analysis()
        self.project('story_ad', references=[{'image_id': 'img2'}], brief='an ad for a bakery')
        self.run_plan(Writer('story_ad', self.speech_cast('narrator', on_screen=False)))
        script = self.assert_valid_script()
        self.assertTrue(all('C1' not in p.cast for p in script.parts))
        self.assertTrue(all(p.lipsync != 'C1' for p in script.parts))
        timing_parts = store.load(self.p, 'plan/timing.json', Timing).parts
        self.assertTrue(all(3 <= t.shots_requested <= 5 for t in timing_parts))

    def test_no_audio_dialogue_with_the_video_model_voices(self):
        self.project('dialogue_scene', audio=False, brief='two friends plan a trip', voice_mode='model')
        ran, llm = self.run_plan(Writer('dialogue_scene'))
        self.assertEqual(ran, ['classify', 'structure', 'script_write', 'voice_cast', 'grid', 'timing', 'story',
                               'write', 'validate', 'fix', 'compose'])
        self.assertEqual(llm.calls('voice_cast'), [])                # the video model speaks: no ElevenLabs voices
        saved_cast = json.loads((self.root / 'plan/cast.json').read_text(encoding='utf-8'))
        self.assertEqual(saved_cast['speaker_map'], {'S1': 'C1', 'S2': 'C2'})
        script = self.assert_valid_script()
        self.assertTrue(all(p.audio_source == 'silence' for p in script.parts))
        self.assertTrue(all(p.engine == 't2v' for p in script.parts))
        grid_parts = store.load(self.p, 'plan/grid.json', Grid).parts
        expected = sum(round(len(f'line number {n} of the talk between the two of them') / 15 + 0.6, 3)
                       for n in range(8))
        self.assertAlmostEqual(grid_parts[-1].end, expected, delta=0.01)

    def test_voice_cast_picks_people_then_named_then_llm_voices(self):
        self.project('dialogue_scene', audio=False)
        store.save(self.p, 'plan/script_text.json', {
            'turns': [{'speaker': 'C1', 'text': 'hi'}, {'speaker': 'C2', 'text': 'hey'}, {'speaker': 'C3', 'text': 'yo'}],
            'characters': [{'id': 'C1', 'name': 'Dana', 'kind': 'user_character', 'gender': 'female'},
                           {'id': 'C2', 'name': 'Kai', 'kind': 'invented', 'gender': 'male'},
                           {'id': 'C3', 'name': 'Rex', 'kind': 'invented', 'gender': 'male'},
                           {'id': 'C4', 'name': 'Mute', 'kind': 'invented', 'gender': 'male'}]})
        llm = FakeLlm(handler=lambda step, index, request: {'voices': [
            {'character': 'C3', 'voice_name': 'Nobody', 'why': 'deep'}]})
        voices = [{'voice_id': 'v-kai', 'name': 'Kai'}, {'voice_id': 'v-adam', 'name': 'Adam'}]
        with mock.patch.object(voice_cast, 'list_voices', return_value=voices), \
                mock.patch.object(voice_cast, 'people_voices', return_value={'dana': {'voice_id': 'v-dana'}}):
            voice_cast.STEP.run(self.p, self.ctx(llm))
        saved = {c['id']: c for c in json.loads((self.root / 'plan/cast.json').read_text(encoding='utf-8'))['characters']}
        self.assertEqual([saved[c]['voice']['tts']['voice_id'] for c in ('C1', 'C2', 'C3')],
                         ['v-dana', 'v-kai', 'v-adam'])
        self.assertIsNone(saved['C4']['voice']['speaker'])
        self.assertEqual(saved['C3']['voice']['speaker'], 'S3')
        self.assertEqual([c['id'] for c in data_of(llm.calls('voice_cast')[0])['characters']], ['C3'])

    def test_a_content_refusal_is_retried_one_level_lower(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1'}, {'image_id': 'img2'}],
                     content_level='bold')
        writer = Writer('podcast_interview', self.speech_cast())

        def handler(step, index, request):
            if step == 'story' and index == 0:
                return LlmError('CONTENT_REFUSED', provider='fake')
            return writer(step, index, request)

        ran, llm = self.run_plan(handler)
        self.assertEqual([data_of(call)['content_level'] for call in llm.calls('story')], ['bold', 'implied'])
        self.assert_valid_script()

    def test_a_missing_connection_stops_the_step(self):
        self.speech_analysis()
        self.project('podcast_interview')
        llm = FakeLlm(handler=Writer('podcast_interview', self.speech_cast()),
                      connected={'plan': False, 'write': True, 'check': True})
        ctx = self.ctx(llm)
        classify.STEP.run(self.p, ctx)
        with self.assertRaises(LlmError) as raised:
            structure.STEP.run(self.p, ctx)
        self.assertEqual(raised.exception.code, 'NOT_CONNECTED')

    def test_part_edits_change_only_their_part_at_compose(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1'}, {'image_id': 'img2'}])
        self.run_plan(Writer('podcast_interview', self.speech_cast()))
        before = store.load(self.p, 'plan/script.json', Script)
        steps = (story, write, validate, fix, compose)
        hashes = {m.STEP.name: input_hash(m.STEP, self.p) for m in steps}
        edited = before.parts[0].writer_prompt.replace('soft light', 'hard light', 1)
        store.save(self.p, 'plan/edits.json', {'parts': {'0': {'writer_prompt': edited}}})
        after = {m.STEP.name: input_hash(m.STEP, self.p) for m in steps}
        self.assertEqual({k for k in hashes if hashes[k] != after[k]}, {'compose'})
        ctx = self.ctx(FakeLlm())
        compose.STEP.run(self.p, ctx)
        now = store.load(self.p, 'plan/script.json', Script)
        self.assertEqual(now.parts[0].writer_prompt, edited)
        self.assertTrue(now.parts[0].validation.ok)
        self.assertNotEqual(now.parts[0].final_prompt_hash, before.parts[0].final_prompt_hash)
        self.assertEqual([p.final_prompt_hash for p in now.parts[1:]], [p.final_prompt_hash for p in before.parts[1:]])
        bad = edited.replace('mouth closed', 'grinning')
        store.save(self.p, 'plan/edits.json', {'parts': {'0': {'writer_prompt': bad}}})
        compose.STEP.run(self.p, ctx)
        now = store.load(self.p, 'plan/script.json', Script)
        self.assertFalse(now.parts[0].validation.ok)
        self.assertTrue(now.parts[0].needs_rewrite)

    def test_rewrite_keeps_the_other_parts(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1'}, {'image_id': 'img2'}])
        writer = Writer('podcast_interview', self.speech_cast())
        self.run_plan(writer)
        before = store.load(self.p, 'plan/script.json', Script)
        llm = FakeLlm(handler=writer)
        passed = fix.rewrite(self.p, self.ctx(llm, clock=lambda: 5.0), [2], {2: ['the face looks too young']})
        self.assertEqual(passed, [2])
        self.assertEqual(data_of(llm.calls('fix')[0])['parts'][0]['problems'], ['the face looks too young'])
        rewrites = json.loads((self.root / 'plan/rewrites.json').read_text(encoding='utf-8'))
        self.assertEqual(list(rewrites), ['2'])
        self.assertEqual(rewrites['2']['at'], 5.0)
        now = store.load(self.p, 'plan/script.json', Script)
        self.assertEqual([p.final_prompt_hash for p in now.parts], [p.final_prompt_hash for p in before.parts])

    def test_a_rewrite_without_an_answer_is_not_a_pass(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1'}, {'image_id': 'img2'}])
        writer = Writer('podcast_interview', self.speech_cast())
        self.run_plan(writer)
        llm = FakeLlm(handler=lambda step, index, request: {'parts': []})
        self.assertEqual(fix.rewrite(self.p, self.ctx(llm, clock=lambda: 5.0), [2], {2: ['too dark']}), [])
        self.assertEqual(len(llm.calls('fix')), 2)
        self.assertFalse((self.root / 'plan/rewrites.json').exists())

    def test_writing_again_replaces_an_older_rewrite(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1'}, {'image_id': 'img2'}])
        writer = Writer('podcast_interview', self.speech_cast())
        self.run_plan(writer)

        def harder(step, index, request):
            answer = writer(step, index, request)
            for part in answer['parts']:
                part['prompt'] = part['prompt'].replace('soft light', 'hard light')
            return answer

        self.assertEqual(fix.rewrite(self.p, self.ctx(FakeLlm(handler=harder), clock=lambda: 5.0), [2], {}), [2])
        self.assertIn('hard light', store.load(self.p, 'plan/script.json', Script).parts[2].writer_prompt)
        ctx = self.ctx(FakeLlm(handler=writer), clock=lambda: 6.0)
        for module in (write, validate, fix, compose):
            module.STEP.run(self.p, ctx)
        self.assertNotIn('hard light', store.load(self.p, 'plan/script.json', Script).parts[2].writer_prompt)
        self.assertEqual(json.loads((self.root / 'plan/rewrites.json').read_text(encoding='utf-8')), {})

    def test_compose_checks_the_cast_descriptions_too(self):
        self.speech_analysis()
        self.project('podcast_interview', references=[{'image_id': 'img1'}, {'image_id': 'img2'}])
        self.run_plan(Writer('podcast_interview', self.speech_cast()))
        store.save(self.p, 'plan/edits.json', {'cast': {'C1': {'wardrobe': 'a schoolgirl uniform'}}})
        compose.STEP.run(self.p, self.ctx(FakeLlm()))
        script = store.load(self.p, 'plan/script.json', Script)
        noa = [p for p in script.parts if 'C1' in p.cast]
        self.assertTrue(noa)
        for part in noa:
            self.assertFalse(part.validation.ok)
            self.assertEqual(part.validation.issues[0].rule, 8)
            self.assertEqual(part.final_prompt, '')
        self.assertTrue(all(p.validation.ok and p.final_prompt for p in script.parts if 'C1' not in p.cast))

    def test_the_brief_asks_the_singer_to_sing(self):
        from backend.director.steps.timing import plan_lipsync
        from backend.director.schemas import Cast, GridLine, GridPart
        self.project('music_clip', brief='Kai sings to the camera in the chorus')
        store.save(self.p, 'analysis/classify.json', {'format': 'music_clip', 'confidence': 1.0})
        cast_file = Cast.model_validate({'characters': [{'id': 'C1', 'name': 'Kai', 'kind': 'invented'}],
                                         'speaker_map': {'S1': 'C1'}})
        parts = [GridPart(index=i, start=4.0 * i, end=4.0 * i + 4, first_frame=96 * i, keep=96, render=107,
                          kind='sung', lines=[GridLine(at=0.2, dur=3.0, speaker='S1', voice='lead')])
                 for i in range(3)]
        plan = plan_lipsync(self.p, Grid(parts=parts), cast_file)
        self.assertEqual(sum(1 for v in plan.values() if v), 3)              # 'full': every sung part
        self.project('music_clip', brief='Kai sings to the camera in the chorus', lipsync_amount='some')
        plan = plan_lipsync(self.p, Grid(parts=parts), cast_file)
        self.assertEqual(sum(1 for v in plan.values() if v), 1)              # 'some': a third of the sung parts
        self.project('music_clip', brief='a party at the beach', lipsync='none')
        self.assertFalse(any(plan_lipsync(self.p, Grid(parts=parts), cast_file).values()))
        for brief in ('an abstract clip of light and water', 'Kai lives the story, no lip sync',
                      'קליפ אבסטרקטי בלי שירה'):
            self.project('music_clip', brief=brief)                          # the brief asks for no singing
            self.assertFalse(any(plan_lipsync(self.p, Grid(parts=parts), cast_file).values()), brief)
        self.project('music_clip', brief='a party at the beach')
        self.assertEqual(sum(1 for v in plan_lipsync(self.p, Grid(parts=parts), cast_file).values() if v), 3)



class AudioSourceTests(unittest.TestCase):
    def test_every_situation(self):
        from backend.director.plan.parts import audio_source
        self.assertEqual(audio_source(('C1', 'S1'), music=True), 'speaker:S1')        # a lead or duet singer
        self.assertEqual(audio_source(None, music=True), 'music')                     # sung without lip sync, instrumental
        self.assertEqual(audio_source(('C2', 'S2'), music=False), 'speaker:S2')       # speech or a TTS line
        self.assertEqual(audio_source(None, music=False), 'silence')                  # listener, two-shot, insert
        self.assertEqual(audio_source(('C1', 'S1'), music=False, no_audio_model=True), 'silence')   # no guide is sent


if __name__ == '__main__':
    unittest.main()


class CastFinishTests(unittest.TestCase):
    def test_a_character_with_a_given_picture_is_on_screen(self):
        from backend.director.schemas import Character, Refs
        narrator = Character(id='C1', name='The narrator', kind='invented', on_screen=False,
                             reference={'image_ids': ['n.png']})
        voice = Character(id='C2', name='Voice over', kind='invented', on_screen=False)
        result = cast.finish([narrator, voice], {}, set(), Refs(), [SimpleNamespace(image_id='n.png', person_id=None)])
        self.assertEqual([c.on_screen for c in result.characters], [True, False])
        self.assertEqual(result.characters[0].reference.stamp, 1)
