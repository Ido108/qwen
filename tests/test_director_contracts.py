import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
import numpy as np
from backend.director import schemas
from backend.director.steps.base import Ctx, canonical_json, input_hash, sha256_file
from backend.llm.api import LlmError, TextRequest, call_json, call_text_model
from tests.director_fakes import FIXTURES, FakeJobApi, FakeLlm

_spec = importlib.util.spec_from_file_location('synth_audio', FIXTURES / 'synth_audio.py')
synth_audio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth_audio)


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


def key_problems(dumped, original, path='$'):
    """Keys that differ between a model dump and the fixture, recursively."""
    if isinstance(dumped, dict) and isinstance(original, dict):
        problems = [f'{path}: {k} only in the model' for k in dumped.keys() - original.keys()]
        problems += [f'{path}: {k} only in the fixture' for k in original.keys() - dumped.keys()]
        for k in dumped.keys() & original.keys():
            problems += key_problems(dumped[k], original[k], f'{path}.{k}')
        return problems
    if isinstance(dumped, list) and isinstance(original, list):
        return [p for i, (a, b) in enumerate(zip(dumped, original)) for p in key_problems(a, b, f'{path}[{i}]')]
    return []


class ProjectViewFixtureTests(unittest.TestCase):
    def test_fixture_is_a_valid_project_view_with_exactly_the_model_keys(self):
        # tests/director.test.mjs checks the same fixture against the TypeScript copies, so Python and TS agree
        data = load('project_view.json')
        view = schemas.ProjectView.model_validate(data)
        self.assertEqual(key_problems(view.model_dump(by_alias=True), data), [])
        self.assertEqual(view.parts[1].takes[0].qa.problems[0].class_, 'off_model')
        self.assertEqual(view.parts[0].timing[1].from_, 4.375)

    def test_fixture_matches_the_json_schema_of_the_model_too(self):
        self.assertEqual(schemas.validate(load('project_view.json'), schemas.ProjectView.model_json_schema()), [])


class Clip3TimingFixtureTests(unittest.TestCase):
    def setUp(self):
        self.data = load('clip3_timing.json')

    def test_words_are_placeholders_with_real_times(self):
        words = schemas.Words.model_validate({'duration': self.data['duration'], 'words': self.data['words']})
        self.assertEqual(len(words.words), 309)
        for word in words.words:
            if word.type == 'word':
                self.assertIsNone(re.search(r'[^\Wx]', word.text), word.text)
            self.assertLessEqual(word.start, word.end)
        self.assertEqual([w.i for w in words.words], list(range(309)))

    def test_grid_holds_the_h3_invariants(self):
        grid = self.data['grid']
        self.assertEqual(len(grid), 56)
        for part, following in zip(grid, grid[1:]):
            self.assertEqual(following['first_frame'], part['first_frame'] + part['keep'])
        for part in grid:
            self.assertEqual(part['render'] % 17, 5)
            self.assertGreaterEqual(part['render'] - part['keep'], 4)
            self.assertLessEqual(part['render'], 362)
            self.assertEqual(part['render'], 5 + 17 * -(-max(0, part['keep'] + 4 - 5) // 17))
        self.assertEqual(sum(p['keep'] for p in grid), round(self.data['duration'] * 24))
        self.assertEqual(sum(p['render'] for p in grid), 6213)

    def test_voices_and_joins_line_up_with_the_grid(self):
        self.assertEqual([v['index'] for v in self.data['voices']], list(range(56)))
        lines = [line for v in self.data['voices'] for line in v['lines']]
        self.assertEqual((len(lines), sum(l['voice'] == 'lead' for l in lines)), (90, 48))
        for index, join in self.data['joins'].items():
            self.assertEqual(join['keep'], self.data['grid'][int(index)]['keep'])
            schemas.Join.model_validate({'take': 1, 'path': '', **join})


class ValidatorTests(unittest.TestCase):
    def test_every_llm_answer_has_a_schema(self):
        for name in schemas.LLM_ANSWERS:
            self.assertEqual(schemas.llm_schema(name)['type'], 'object', name)

    def test_valid_answers_pass_and_agree_with_pydantic(self):
        answers = {
            'classify': {'format': 'music_clip', 'confidence': 0.93, 'why': 'sung lines over a steady beat', 'language': 'en'},
            'structure': {'sections': [{'label': 'intro', 'start': 0, 'end': 20.7}, {'label': 'verse', 'start': 20.7, 'end': 50.7}]},
            'qa': {'parts': [{'index': 3, 'verdict': 'redo', 'severity': 'hard',
                              'problems': [{'class': 'text_or_stamps', 'shot': 2, 'detail': 'a red stamp'}], 'fix': 'Remove it.'}]},
            'write': {'parts': [{'index': 0, 'shots': 2, 'setting': 'rooftop', 'idea': 'arrival',
                                 'prompt': 'Shot 1: A rooftop. Cut to shot 2: {C1} waves, mouth closed.'}]},
            'coverage_speech': {'setups': [{'code': 'A'}, {'code': 'C1', 'visible': ['C1']}],
                                'shots': [{'setup': 'A', 'start': 0}, {'setup': 'C1', 'start': 4.2, 'speaker_visible': 'C1'}]},
        }
        for name, answer in answers.items():
            self.assertEqual(schemas.validate(answer, schemas.llm_schema(name)), [], name)
            schemas.LLM_ANSWERS[name].model_validate(answer)

    def test_errors_name_the_path_and_the_rule(self):
        schema = schemas.llm_schema('qa')
        errors = schemas.validate({'parts': [{'index': '3', 'verdict': 'maybe', 'problems': [{'class': 'x'}]}, 5]}, schema)
        self.assertIn('$.parts[0].index: expected integer, got str', errors)
        self.assertTrue(any(e.startswith("$.parts[0].verdict: must be one of 'ok'") for e in errors))
        self.assertTrue(any(e.startswith('$.parts[0].problems[0].class: must be one of') for e in errors))
        self.assertIn('$.parts[1]: expected object, got int', errors)
        self.assertEqual(schemas.validate({}, schema), ["$: missing required key 'parts'"])
        classify = schemas.llm_schema('classify')
        self.assertEqual(schemas.validate({'format': 'music_clip', 'confidence': 1.5, 'why': ''}, classify),
                         ['$.confidence: must be <= 1'])
        self.assertEqual(schemas.validate({'format': 'music_clip', 'confidence': True, 'why': ''}, classify),
                         ['$.confidence: expected number, got bool'])
        cast = schemas.llm_schema('cast')
        bad = {'characters': [{'id': 'K1', 'name': 'Kai', 'kind': 'invented'}], 'speaker_map': {'S1': 3}}
        self.assertEqual(schemas.validate(bad, cast), ['$.characters[0].id: must match ^C\\d+$',
                                                        '$.speaker_map.S1: expected string, got int'])


class ContractDefaultsTests(unittest.TestCase):
    def test_lead_decisions_are_the_defaults(self):
        self.assertEqual(schemas.Options().stop_after, 'never')
        self.assertEqual(schemas.DirectorSettings().elevenlabs_source, 'own')
        self.assertEqual(schemas.Options().content_level, 'implied')

    def test_aliases_round_trip(self):
        run = schemas.RunBody.model_validate({'from': 'grid', 'until': 'compose'})
        self.assertEqual(run.model_dump(by_alias=True, exclude_none=True), {'from': 'grid', 'until': 'compose'})
        with self.assertRaises(ValueError):
            schemas.RunBody.model_validate({'from': 'nothing'})
        part = schemas.PartBody.model_validate({'lipsync': None})
        self.assertEqual(part.model_fields_set, {'lipsync'})
        self.assertEqual(schemas.Manifest(id='d20261206-153012-ab12cd').model_dump(by_alias=True)['schema'], 1)

    def test_seed_base_and_step_names(self):
        base = schemas.default_seed_base('d20261206-153012-ab12cd')
        self.assertTrue(20260000 <= base < 20360000)
        self.assertEqual(base, schemas.default_seed_base('d20261206-153012-ab12cd'))
        self.assertEqual(schemas.STEP_NAMES[0], 'ingest')
        self.assertEqual(schemas.STEP_NAMES[-1], 'deliver')
        self.assertEqual(len(set(schemas.STEP_NAMES)), len(schemas.STEP_NAMES))


class StepContractTests(unittest.TestCase):
    def test_input_hash_depends_on_inputs_and_code_version_only(self):
        class Step:
            name, needs, code_version = 'grid', ('structure',), 3
            def __init__(self, inputs): self._inputs = inputs
            def inputs(self, p): return self._inputs
        a = input_hash(Step({'b': 1, 'a': [1.5, 'x']}), None)
        self.assertTrue(a.startswith('sha256:'))
        self.assertEqual(a, input_hash(Step({'a': [1.5, 'x'], 'b': 1}), None))
        self.assertNotEqual(a, input_hash(Step({'a': [1.5, 'x'], 'b': 2}), None))
        changed = Step({'b': 1, 'a': [1.5, 'x']})
        changed.code_version = 4
        self.assertNotEqual(a, input_hash(changed, None))
        self.assertEqual(canonical_json({'b': 'ש', 'a': 1}), '{"a":1,"b":"ש"}')

    def test_file_hash_and_ctx_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'x.bin'
            path.write_bytes(b'abc')
            self.assertEqual(sha256_file(path), 'sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
        ctx = Ctx(llm=FakeLlm(), jobs=FakeJobApi(Path('.')))
        self.assertFalse(ctx.cancelled())
        self.assertIsNone(ctx.log({'type': 'x'}))


class LlmApiStubTests(unittest.TestCase):
    def test_calls_say_not_connected_while_nothing_is_connected(self):
        # An empty connections folder, no key in the environment and no network: a sign-in saved in the app's real data
        # folder must never turn this test into a real model call.
        import httpx
        from unittest.mock import patch
        from backend import secure_store
        from backend.llm import transport
        offline = httpx.MockTransport(lambda request: self.fail(f'network call to {request.url}'))
        keys = ('GEMINI_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'XAI_API_KEY', 'KIMI_API_KEY')
        with tempfile.TemporaryDirectory() as folder, patch.object(secure_store, 'AUTH_DIR', Path(folder)),                 patch.object(transport, 'TRANSPORT', offline), patch.dict('os.environ', {k: '' for k in keys}):
            for call in (lambda: call_text_model(TextRequest('s', 'u')), lambda: call_json(TextRequest('s', 'u'), {})):
                with self.assertRaises(LlmError) as caught:
                    call()
                self.assertEqual(caught.exception.code, 'NOT_CONNECTED')
        with self.assertRaises(ValueError):
            LlmError('SOMETHING_ELSE')


class FakesTests(unittest.TestCase):
    def test_fake_llm_answers_records_and_checks_the_schema(self):
        good = {'format': 'story_ad', 'confidence': 0.8, 'why': 'a product and a slogan'}
        llm = FakeLlm(answers={('classify', 0): good, ('classify', 1): {'format': 'nope'},
                               'structure': LlmError('CONTENT_REFUSED', provider='fake')})
        answer, result = llm.call_json('plan', 'classify', 'sys', 'user', schemas.llm_schema('classify'))
        self.assertEqual((answer, result.provider), (good, 'fake'))
        with self.assertRaises(AssertionError):
            llm.call_json('plan', 'classify', 'sys', 'user', schemas.llm_schema('classify'))
        with self.assertRaises(LlmError):
            llm.call_json('plan', 'structure', 'sys', 'user', schemas.llm_schema('structure'))
        self.assertEqual([r['index'] for r in llm.calls('classify')], [0, 1])
        offline = FakeLlm(answers={'classify': good}, connected={'plan': False})
        with self.assertRaises(LlmError) as caught:
            offline.call_json('plan', 'classify', 's', 'u', schemas.llm_schema('classify'))
        self.assertEqual(caught.exception.code, 'NOT_CONNECTED')

    def test_fake_job_api_checks_payloads_and_moves_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            api = FakeJobApi(Path(folder))
            picture = Path(folder) / 'lineup.png'
            picture.write_bytes(b'png')
            upload = api.upload_image(picture)
            self.assertTrue(upload['url'].startswith('/api/uploads/'))
            payload = {'model_id': 'h3-ref-singularity-v2-int8', 'prompt': 'Shot 1: a rooftop.',
                       'reference_images': [upload['id']], 'frames': 158, 'width': 1344, 'height': 768}
            job_id = api.submit_reference(payload)
            with self.assertRaises(ValueError):
                api.submit_reference({**payload, 'frames': 150})
            self.assertEqual(api.queue()['pending'][0]['position'], 1)
            api.tick()
            self.assertEqual(api.job(job_id)['status'], 'running')
            api.tick()
            self.assertEqual(api.job(job_id)['status'], 'succeeded')
            self.assertEqual([j['id'] for j in api.history('multi-reference')], [job_id])
            other = api.submit_video({'model_id': 'h3-int8', 'prompt': 'A city.', 'frames': 73})
            api.cancel_by_user(other)
            self.assertEqual(api.job(other)['status'], 'cancelled')
            self.assertEqual(api.cancelled, [])


class SyntheticAudioTests(unittest.TestCase):
    def test_lengths_and_gaps(self):
        self.assertEqual(len(synth_audio.click_track(125.145, 10.0)), 220500)
        speech = synth_audio.speech_bursts(synth_audio.SPEECH, 15.0)
        self.assertEqual(float(np.abs(speech[int(3.3 * 16000):int(3.5 * 16000)]).max()), 0.0)
        sung = synth_audio.sung_words([(1.0, 1.4), (2.0, 2.3)], 3.0)
        self.assertEqual(float(np.abs(sung[int(1.5 * 22050):int(1.9 * 22050)]).max()), 0.0)
        self.assertGreater(float(np.abs(sung[int(1.1 * 22050):int(1.3 * 22050)]).max()), 0.5)
        drums = synth_audio.drum_track(120, 2.0, phase=0.25)
        self.assertEqual(float(np.abs(drums[:int(0.24 * 22050)]).max()), 0.0)

    def test_main_writes_every_file_with_its_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            truth = synth_audio.main(Path(folder))
            self.assertEqual(sorted(truth['clicks']), sorted(f'click_{b}.wav' for b in synth_audio.BPMS))
            for name in [*truth['clicks'], 'speech.wav', 'truth.json']:
                self.assertTrue((Path(folder) / name).is_file(), name)


if __name__ == '__main__':
    unittest.main()


class OptionsSizeTests(unittest.TestCase):
    def test_a_size_no_engine_renders_is_refused_when_the_project_is_made(self):
        from pydantic import ValidationError
        self.assertEqual((schemas.Options().width, schemas.Options().height), (1344, 768))
        schemas.Options(width=448, height=256)
        for size in ({'width': 224}, {'height': 200}, {'width': 1000}, {'height': 1536}):
            with self.assertRaises(ValidationError):
                schemas.Options(**size)


class CharacterStyleWordsTests(unittest.TestCase):
    def test_a_blocked_word_in_the_style_is_refused_at_creation(self):
        from pydantic import ValidationError
        from backend.director.schemas import Options
        with self.assertRaises(ValidationError) as caught:
            Options(character_style='flat cartoon, grown-ups only, no babies')
        self.assertIn('babies', str(caught.exception))
        with self.assertRaises(ValidationError) as caught:
            Options(character_style='modern Disney fairy-tale 3D animation')
        self.assertIn('disney', str(caught.exception))
        self.assertEqual(Options(character_style='anime, soft colors').character_style, 'anime, soft colors')


class JobApiRetryTests(unittest.TestCase):
    def test_a_dropped_read_is_asked_again_and_a_post_is_not(self):
        import httpx
        from unittest import mock
        from backend.director.job_api import LoopbackJobApi
        calls = []

        def handler(request):
            calls.append(request.method)
            if len(calls) == 1 or request.method == 'POST':
                raise httpx.ReadError('reset')
            return httpx.Response(200, json={'id': 'j'})
        api = LoopbackJobApi('http://x', 't', client=httpx.Client(base_url='http://x', transport=httpx.MockTransport(handler)))
        with mock.patch('backend.director.job_api.time.sleep'):
            self.assertEqual(api.job('j'), {'id': 'j'})
            self.assertEqual(calls, ['GET', 'GET'])
            with self.assertRaises(httpx.ReadError):
                api._call('POST', '/api/x')
        self.assertEqual(calls, ['GET', 'GET', 'POST'])
