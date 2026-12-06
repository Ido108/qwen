"""RealLlmClient: the Director's four roles over backend.llm.api and the content-refusal chain (design 7.5, 17)."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import os
from unittest.mock import patch
from backend.director.llm_client import ROLES, RealLlmClient
from backend.llm import settings, token_store
from backend.llm.api import Attachment, LlmError, TextResult
from tests.test_llm_support import LlmTestCase

KEY_ENV = ('GEMINI_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'XAI_API_KEY', 'KIMI_API_KEY')
SCHEMA = {'type': 'object', 'required': ['ok'], 'properties': {'ok': {'type': 'boolean'}}}
AUDIO = (Attachment('audio', 'audio/wav', b'RIFF', 'mix.wav'),)


def result(provider='gemini', model='gemini-3.8-flash') -> TextResult:
    return TextResult(text='{"ok": true}', provider=provider, model=model, auth_mode='oauth', wire_model=model)


class Recorder:
    """Stands in for backend.llm.api.call_json: answers in order (an LlmError is raised) and keeps every request."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request, schema, repairs):
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return {'ok': True}, answer


class DirectorClientTests(LlmTestCase):
    def setUp(self):
        super().setUp()
        cleared = patch.dict(os.environ, {})
        cleared.start()
        self.addCleanup(cleared.stop)
        for name in KEY_ENV:
            os.environ.pop(name, None)

    def test_connected_per_role(self):
        client = RealLlmClient(Recorder(result()))
        self.assertEqual(client.connected(), {role: False for role in ROLES})
        self.save_token('gemini', geminiProjectId='p')
        self.assertEqual(client.connected(), {role: True for role in ROLES})
        settings.save({'provider': 'openai'})
        self.assertEqual(client.connected(), {'analyze_audio': True, 'plan': False, 'write': False, 'check': False})
        self.save_token('gemini', reconnectRequired=True)
        token_store.save_key('openai', 'sk-key')
        settings.save({'provider': 'openai', 'authModes': {'openai': 'apiKey'}})
        self.assertEqual(client.connected(), {'analyze_audio': False, 'plan': True, 'write': True, 'check': True})

    def test_analyze_audio_takes_the_first_connected_gemini_surface_with_hydrogen(self):
        calls = Recorder(result())
        client = RealLlmClient(calls)
        with self.assertRaises(LlmError) as caught:
            client.call_json('analyze_audio', 'voice_traits', 's', 'u', SCHEMA, AUDIO)
        self.assertEqual((caught.exception.code, caught.exception.provider), ('NOT_CONNECTED', 'gemini'))
        token_store.save_key('gemini', 'AIzaSy-key')
        self.save_token('gemini', geminiProjectId='p')
        client.call_json('analyze_audio', 'voice_traits', 's', 'u', SCHEMA, AUDIO)
        self.save_token('antigravityImage', projectId='ag', projectsPool=['ag'])
        client.call_json('analyze_audio', 'voice_traits', 's', 'u', SCHEMA, AUDIO)
        self.assertEqual([(r.provider, r.auth_mode, r.model) for r in calls.requests],
                         [('gemini', 'oauth', 'gemini-4-hydrogen'), ('gemini', 'antigravity', 'gemini-4-hydrogen')])
        self.assertEqual((calls.requests[0].attachments, calls.requests[0].purpose), (AUDIO, 'director-voice_traits'))

    def test_plan_write_and_check_use_the_saved_selection(self):
        calls = Recorder(result())
        client = RealLlmClient(calls)
        for role in ('plan', 'write', 'check'):
            answer, _ = client.call_json(role, 'cast', 'sys', 'user', SCHEMA)
            self.assertEqual(answer, {'ok': True})
        self.assertEqual({(r.provider, r.auth_mode, r.model, r.system, r.user) for r in calls.requests},
                         {(None, None, None, 'sys', 'user')})

    def test_the_hard_check_goes_to_another_connected_model_of_the_chain(self):
        calls = Recorder(result())
        client = RealLlmClient(calls)
        self.save_token('gemini', geminiProjectId='p')
        client.call_json('check', 'hard_check', 's', 'u', SCHEMA)        # nothing else connected: a fresh request
        self.save_token('xai')
        client.call_json('check', 'hard_check', 's', 'u', SCHEMA)
        client.call_json('check', 'qa', 's', 'u', SCHEMA)
        self.assertEqual([(r.provider, r.model, r.auth_mode) for r in calls.requests],
                         [(None, None, None), ('xai', 'grok-4.7', 'oauth'), (None, None, None)])

    def test_other_errors_pass_through(self):
        client = RealLlmClient(Recorder(LlmError('OAUTH_RECONNECT_REQUIRED', 'Reconnect', 'gemini')))
        with self.assertRaises(LlmError) as caught:
            client.call_json('write', 'write', 's', 'u', SCHEMA)
        self.assertEqual(caught.exception.code, 'OAUTH_RECONNECT_REQUIRED')

    def test_a_refusal_is_retried_lower_then_on_the_connected_role_chain(self):
        refused = LlmError('CONTENT_REFUSED', 'no', 'gemini')
        self.save_token('gemini', geminiProjectId='p')
        self.save_token('xai')
        token_store.save_key('openai', 'sk-key')
        calls = Recorder(refused, refused, result('xai', 'grok-4.7'))
        answer, used = RealLlmClient(calls).call_json('write', 'write', 's', 'the part', SCHEMA)
        self.assertEqual((answer, used.model), ({'ok': True}, 'grok-4.7'))
        first, lowered, grok = calls.requests
        self.assertEqual(first.user, 'the part')
        self.assertTrue(lowered.user.startswith('the part\n\nYour last answer was declined for its content.'))
        self.assertIn('content level lower', lowered.user)
        # gemini-3.8-flash on gemini was the first model; gpt-6.2-astra has only a paid key, which is off by default.
        self.assertEqual((grok.provider, grok.model, grok.auth_mode, grok.user), ('xai', 'grok-4.7', 'oauth', lowered.user))

    def test_a_paid_key_joins_the_chain_only_with_allow_api_key_fallback(self):
        refused = LlmError('CONTENT_REFUSED', 'no', 'gemini')
        token_store.save_key('openai', 'sk-key')
        settings.save({'allowApiKeyFallback': True})
        calls = Recorder(refused, refused, result('openai', 'gpt-6.2-astra'))
        RealLlmClient(calls).call_json('check', 'qa', 's', 'u', SCHEMA)
        self.assertEqual((calls.requests[2].provider, calls.requests[2].auth_mode, calls.requests[2].model), ('openai', 'apiKey', 'gpt-6.2-astra'))

    def test_refused_everywhere_fails_with_the_declined_text(self):
        refused = LlmError('CONTENT_REFUSED', 'no', 'gemini')
        self.save_token('gemini', geminiProjectId='p')
        self.save_token('openai', openAiAccountId='acct')
        calls = Recorder(refused)
        with self.assertRaises(LlmError) as caught:
            RealLlmClient(calls).call_json('write', 'write', 's', 'u', SCHEMA)
        self.assertEqual((caught.exception.code, str(caught.exception)),
                         ('CONTENT_REFUSED', 'The language model declined this part. Edit the brief or the part.'))
        self.assertEqual([(r.provider, r.model) for r in calls.requests],
                         [(None, None), (None, None), ('openai', 'gpt-6.2-astra')])
