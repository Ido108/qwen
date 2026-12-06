"""Wire formats per surface, streams, 401 retries and fallbacks (weboss_llm.md 9, design 7.5). All traffic is fake."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import json
import unittest
import httpx
from backend.llm import config, token_store
from backend.llm.api import Attachment, LlmError, TextRequest, call_text_model
from backend.llm.providers import anthropic, antigravity, chat, codex, gemini, xai
from backend.llm.providers.common import JSON_INSTRUCTION, Call
from backend.llm import sse
from tests.test_llm_support import LlmTestCase, gemini_sse, jwt, sse as sse_answer

PNG = Attachment('image', 'image/png', b'\x89PNG-bytes', 'frame.png')
WAV = Attachment('audio', 'audio/wav', b'RIFF-bytes', 'song.wav')
CCA = 'cloudcode-pa.googleapis.com/v1internal:streamGenerateContent'
AG_STREAM = 'v1internal:streamGenerateContent?alt=sse'


def call(provider, model, auth_mode, **extra) -> Call:
    return Call(provider=provider, model=model, auth_mode=auth_mode, system='SYS', user='USER', **extra)


class SseTests(unittest.TestCase):
    def test_data_lines_and_events(self):
        body = 'data: {"a": 1}\n\n: keepalive\n\ndata: not json\n\ndata: [DONE]\n\ndata: {"b": 2}\n'
        response = httpx.Response(200, content=body.encode())
        self.assertEqual(list(sse.data_lines(response)), [{'a': 1}, {'b': 2}])
        body = 'event: x\ndata: {"type": "one",\ndata:  "n": 1}\n\ndata: {"type": "two"}\n\n'
        self.assertEqual(list(sse.events(httpx.Response(200, content=body.encode()))), [{'type': 'one', 'n': 1}, {'type': 'two'}])


class GeminiTests(LlmTestCase):
    def test_cli_request_shape_and_stream(self):
        self.save_token('gemini', geminiProjectId='proj')
        self.wire.on('POST', CCA, gemini_sse('{"ok": true}', wrap=True))
        result = gemini.call_cca(call('gemini', 'gemini-3.8-flash', 'oauth', attachments=(PNG,), params={'thinkingConfig': {'thinkingLevel': 'high'}}))
        self.assertEqual((result.text, result.model, result.usage['finishReason']), ('{"ok": true}', 'gemini-3.8-flash', 'STOP'))
        request = self.wire.sent(CCA)[0]
        self.assertEqual((request.headers['authorization'], request.headers['accept']), ('Bearer gemini-access', 'text/event-stream'))
        body = self.wire.json(request)
        self.assertEqual((body['project'], body['model'], body['userAgent'], body['requestId']),
                         ('proj', 'gemini-3.8-flash', 'dream-browser-server', f'req-{self.now[0]}'))
        self.assertEqual(body['request']['contents'][0]['parts'], [{'inlineData': {'mimeType': 'image/png', 'data': 'iVBORy1ieXRlcw=='}}, {'text': 'USER'}])
        self.assertEqual(body['request']['systemInstruction'], {'parts': [{'text': 'SYS'}]})
        self.assertEqual(body['request']['generationConfig'], {'temperature': 0.2, 'maxOutputTokens': 16384,
                                                               'thinkingConfig': {'thinkingLevel': 'high'}, 'responseMimeType': 'application/json'})

    def test_cli_401_forces_one_refresh_and_retries(self):
        self.save_token('gemini', geminiProjectId='proj')
        self.wire.on('POST', CCA, httpx.Response(401, text='expired'), gemini_sse('fine'))
        self.wire.on('POST', 'oauth2.googleapis.com/token', httpx.Response(200, json={'access_token': 'g-new', 'expires_in': 3600}))
        self.assertEqual(gemini.call_cca(call('gemini', 'gemini-3.8-flash', 'oauth')).text, 'fine')
        self.assertEqual([r.headers['authorization'] for r in self.wire.sent(CCA)], ['Bearer gemini-access', 'Bearer g-new'])

    def test_cli_second_401_marks_reconnect_and_stops_the_chain(self):
        self.save_token('gemini', geminiProjectId='proj')
        self.wire.on('POST', CCA, httpx.Response(401, text='expired'))
        self.wire.on('POST', 'oauth2.googleapis.com/token', httpx.Response(200, json={'access_token': 'g-new', 'expires_in': 3600}))
        with self.assertRaises(LlmError) as caught:
            gemini.call_cca(call('gemini', 'gemini-3.8-flash', 'oauth'))
        self.assertEqual(caught.exception.code, 'OAUTH_RECONNECT_REQUIRED')
        self.assertEqual(len(self.wire.sent(CCA)), 2)
        self.assertTrue(token_store.get_token('gemini')['reconnectRequired'])

    def test_cli_chain_falls_back_and_stops_on_a_refusal(self):
        self.save_token('gemini', geminiProjectId='proj')
        self.wire.on('POST', CCA, httpx.Response(500, text='boom'), gemini_sse('second'))
        result = gemini.call_cca(call('gemini', 'gemini-3.8-flash', 'oauth'))
        self.assertEqual((result.text, result.model), ('second', 'gemini-3-flash-preview'))
        self.assertEqual([a['ok'] for a in result.attempts], [False, True])
        self.wire.routes.clear()
        self.wire.on('POST', CCA, gemini_sse('', finish='SAFETY'))
        with self.assertRaises(LlmError) as caught:
            gemini.call_cca(call('gemini', 'gemini-3.8-flash', 'oauth'))
        self.assertEqual(caught.exception.code, 'CONTENT_REFUSED')
        self.assertEqual(len(self.wire.sent(CCA)), 3)

    def test_no_license_stops_the_chain_and_is_remembered(self):
        self.save_token('gemini', geminiProjectId='proj')
        self.wire.on('POST', CCA, httpx.Response(403, text='You do not have a valid license of this product.'))
        for _ in range(2):
            with self.assertRaises(LlmError):
                gemini.call_cca(call('gemini', 'gemini-4-hydrogen', 'oauth'))
        self.assertEqual(len(self.wire.sent(CCA)), 1)

    def test_api_key_stream_with_audio(self):
        token_store.save_key('gemini', 'AIza-test')
        self.wire.on('POST', 'generativelanguage.googleapis.com', gemini_sse('heard'))
        result = gemini.call_apikey(call('gemini', 'gemini-4-hydrogen', 'apiKey', attachments=(WAV,)))
        request = self.wire.requests[0]
        self.assertEqual(request.url.path, '/v1beta/models/gemini-4-hydrogen:streamGenerateContent')
        self.assertEqual(dict(request.url.params), {'alt': 'sse', 'key': 'AIza-test'})
        self.assertEqual(self.wire.json(request)['contents'][0]['parts'][0], {'inlineData': {'mimeType': 'audio/wav', 'data': 'UklGRi1ieXRlcw=='}})
        self.assertEqual(result.text, 'heard')


class AntigravityTests(LlmTestCase):
    def setUp(self):
        super().setUp()
        self.save_token('antigravityImage', projectId='p1', projectsPool=['p1'])
        self.wire.on('POST', 'fetchAvailableModels', httpx.Response(404, text='none'))

    def test_endpoint_loop_and_headers(self):
        self.wire.on('POST', 'daily-cloudcode-pa.googleapis.com/' + AG_STREAM, httpx.Response(503, text='busy'))
        self.wire.on('POST', 'sandbox.googleapis.com/' + AG_STREAM, httpx.Response(404, text='missing'))
        self.wire.on('POST', 'https://cloudcode-pa.googleapis.com/' + AG_STREAM, gemini_sse('done', wrap=True))
        result = antigravity.call_gemini(call('gemini', 'gemini-3.8-flash', 'antigravity'))
        self.assertEqual((result.text, result.wire_model), ('done', 'gemini-3.8-flash-medium'))
        hosts = [r.url.host for r in self.wire.sent(AG_STREAM)]
        self.assertEqual(hosts, ['daily-cloudcode-pa.googleapis.com', 'daily-cloudcode-pa.sandbox.googleapis.com', 'cloudcode-pa.googleapis.com'])
        request = self.wire.sent(AG_STREAM)[-1]
        self.assertEqual(request.headers['user-agent'], config.ANTIGRAVITY_TEXT_USER_AGENT)
        self.assertEqual(request.headers['client-metadata'], config.ANTIGRAVITY_TEXT_CLIENT_METADATA)
        body = self.wire.json(request)
        self.assertEqual((body['project'], body['model'], body['userAgent'], body['requestType']), ('p1', 'gemini-3.8-flash-medium', 'antigravity', 'agent'))
        self.assertTrue(body['requestId'].startswith('agent/'))
        self.assertEqual(body['request']['labels']['used_claude'], 'false')

    def test_wire_fallback_after_a_rejected_wire(self):
        def by_wire(request):
            wire = json.loads(request.content)['model']
            return httpx.Response(400, text='bad wire') if wire == 'gemini-3.8-flash-medium' else gemini_sse(f'from {wire}')

        self.wire.on('POST', AG_STREAM, by_wire)
        result = antigravity.call_gemini(call('gemini', 'gemini-3.8-flash', 'antigravity'))
        self.assertEqual((result.text, result.wire_model), ('from gemini-3.8-flash-tiered', 'gemini-3.8-flash-tiered'))

    def test_401_refreshes_once_and_rediscovers_projects(self):
        self.wire.on('POST', AG_STREAM, httpx.Response(401, text='expired'), gemini_sse('ok'))
        self.wire.on('POST', 'oauth2.googleapis.com/token', httpx.Response(200, json={'access_token': 'ag-new', 'expires_in': 3600}))
        self.wire.on('GET', 'cloudresourcemanager', httpx.Response(200, json={'projects': []}))
        self.wire.on('POST', 'loadCodeAssist', httpx.Response(200, json={'cloudaicompanionProject': 'p1'}))
        self.assertEqual(antigravity.call_gemini(call('gemini', 'gemini-3.8-flash', 'antigravity')).text, 'ok')
        self.assertEqual([r.headers['authorization'] for r in self.wire.sent(AG_STREAM)], ['Bearer antigravityImage-access', 'Bearer ag-new'])

    def test_claude_falls_back_to_gemini_flash_on_the_same_account(self):
        def by_wire(request):
            wire = json.loads(request.content)['model']
            return httpx.Response(500, text='{"error":{"message":"overloaded"}}') if wire.startswith('claude') else gemini_sse('{"a":1}')

        self.wire.on('POST', AG_STREAM, by_wire)
        result = antigravity.call_claude(call('anthropic', 'claude-opus-5-5', 'antigravity', reasoning='high'))
        self.assertEqual((result.text, result.provider, result.wire_model), ('{"a":1}', 'gemini', 'gemini-3.8-flash-medium'))
        self.assertEqual(result.fallback, {'sourceModel': 'claude-opus-5-5', 'targetModel': 'gemini-3.8-flash', 'reason': 'provider_error'})
        wires = [json.loads(r.content)['model'] for r in self.wire.sent(AG_STREAM)]
        self.assertIn('claude-opus-5-5-high', wires)
        claude_body = json.loads(self.wire.sent(AG_STREAM)[0].content)
        self.assertTrue(claude_body['request']['systemInstruction']['parts'][0]['text'].endswith(JSON_INSTRUCTION))
        fallback_body = json.loads(self.wire.sent(AG_STREAM)[-1].content)
        self.assertEqual(fallback_body['request']['generationConfig']['responseMimeType'], 'application/json')

    def test_claude_quota_pauses_claude_for_the_project(self):
        def by_wire(request):
            wire = json.loads(request.content)['model']
            return httpx.Response(429, text='{"error":{"message":"quota exhausted. Resets in 2h"}}') if wire.startswith('claude') else gemini_sse('x')

        self.wire.on('POST', AG_STREAM, by_wire)
        self.assertEqual(antigravity.call_claude(call('anthropic', 'claude-sonnet-5-5', 'antigravity')).fallback['reason'], 'quota')
        before = len(self.wire.requests)
        antigravity.call_claude(call('anthropic', 'claude-sonnet-5-5', 'antigravity'))
        self.assertFalse(any(json.loads(r.content).get('model', '').startswith('claude') for r in self.wire.requests[before:]))


class CodexTests(LlmTestCase):
    def setUp(self):
        super().setUp()
        self.access = jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'acct-7'}})
        self.save_token('openai', accessToken=self.access, openAiAccountId='acct-7')

    def test_request_shape_and_stream(self):
        self.wire.on('POST', 'chatgpt.com/backend-api/codex/responses', sse_answer(
            {'type': 'response.output_text.delta', 'delta': '{"a"'}, {'type': 'response.output_text.delta', 'delta': ': 1}'},
            {'type': 'response.completed', 'response': {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': '{"a": 1}'}]}],
                                                        'usage': {'total_tokens': 9}}}))
        result = codex.generate(call('openai', 'gpt-5.6-terra', 'oauth', attachments=(PNG,), session_id='director plan',
                                     params={'reasoningEffort': 'high'}))
        self.assertEqual((result.text, result.usage), ('{"a": 1}', {'total_tokens': 9}))
        request = self.wire.requests[0]
        for name, value in {'chatgpt-account-id': 'acct-7', 'openai-beta': 'responses=experimental', 'originator': 'pi',
                            'accept': 'text/event-stream', 'session_id': 'director_plan', 'authorization': f'Bearer {self.access}'}.items():
            self.assertEqual(request.headers[name], value, name)
        self.assertRegex(request.headers['user-agent'], r'^pi \(win32 v\d+\.\d+\.\d+; \w+\)$')
        body = self.wire.json(request)
        self.assertEqual((body['store'], body['stream'], body['instructions'], body['reasoning'], body['text']),
                         (False, True, 'SYS' + JSON_INSTRUCTION, {'effort': 'high'}, {'verbosity': 'medium'}))
        self.assertNotIn('temperature', body)
        self.assertNotIn('max_output_tokens', body)
        self.assertEqual(body['input'][0]['content'][0], {'type': 'input_image', 'detail': 'auto', 'image_url': 'data:image/png;base64,iVBORy1ieXRlcw=='})

    def test_401_refreshes_then_marks_reconnect(self):
        fresh = jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'acct-8'}})
        self.wire.on('POST', 'codex/responses', httpx.Response(401, text='no'))
        self.wire.on('POST', 'auth.openai.com/oauth/token', httpx.Response(200, json={'access_token': fresh, 'expires_in': 3600}))
        with self.assertRaises(LlmError) as caught:
            codex.generate(call('openai', 'gpt-5.6-terra', 'oauth'))
        self.assertEqual(caught.exception.code, 'OAUTH_RECONNECT_REQUIRED')
        self.assertEqual([r.headers['chatgpt-account-id'] for r in self.wire.sent('codex/responses')], ['acct-7', 'acct-8'])
        self.assertTrue(token_store.get_token('openai')['reconnectRequired'])

    def test_usage_limit(self):
        resets = (self.now[0] + 600_000) / 1000
        self.wire.on('POST', 'codex/responses', httpx.Response(429, text=json.dumps(
            {'error': {'type': 'usage_limit_reached', 'plan_type': 'Plus', 'resets_at': resets}})))
        with self.assertRaises(LlmError) as caught:
            codex.generate(call('openai', 'gpt-5.6-terra', 'oauth'))
        self.assertEqual((caught.exception.code, str(caught.exception)), ('USAGE_LIMIT', 'ChatGPT usage limit (plus plan). Try again in ~10 min.'))


class AnthropicTests(LlmTestCase):
    def test_oauth_second_401_marks_reconnect(self):
        self.save_token('anthropic')
        self.wire.on('POST', 'api.anthropic.com/v1/messages', httpx.Response(401, text='expired'))
        self.wire.on('POST', 'console.anthropic.com/v1/oauth/token', httpx.Response(200, json={'access_token': 'a-new', 'expires_in': 3600}))
        with self.assertRaises(LlmError) as caught:
            anthropic.generate(call('anthropic', 'claude-fable-5-2', 'oauth'))
        self.assertEqual(caught.exception.code, 'OAUTH_RECONNECT_REQUIRED')
        self.assertEqual(len(self.wire.sent('v1/messages')), 2)
        self.assertTrue(token_store.get_token('anthropic')['reconnectRequired'])

    def test_oauth_headers_body_and_401_retry(self):
        self.save_token('anthropic')
        self.wire.on('POST', 'api.anthropic.com/v1/messages', httpx.Response(401, text='expired'), sse_answer(
            {'type': 'message_start', 'message': {'usage': {'input_tokens': 3}}},
            {'type': 'content_block_delta', 'delta': {'type': 'thinking_delta', 'thinking': 'hmm'}},
            {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': '{"x": 2}'}},
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 4}}))
        self.wire.on('POST', 'console.anthropic.com/v1/oauth/token', httpx.Response(200, json={'access_token': 'a-new', 'expires_in': 3600}))
        result = anthropic.generate(call('anthropic', 'claude-fable-5-2', 'oauth', attachments=(PNG,),
                                         params={'thinkingType': 'adaptive', 'thinkingEffort': 'high'}))
        self.assertEqual((result.text, result.usage['output_tokens'], result.usage['stop_reason']), ('{"x": 2}', 4, 'end_turn'))
        first, second = self.wire.sent('v1/messages')
        self.assertEqual((first.headers['authorization'], second.headers['authorization']), ('Bearer anthropic-access', 'Bearer a-new'))
        for name, value in {'anthropic-version': '2023-06-01', 'anthropic-beta': 'claude-code-20250219,oauth-2025-04-20', 'x-app': 'cli'}.items():
            self.assertEqual(second.headers[name], value)
        self.assertNotIn('x-api-key', second.headers)
        body = self.wire.json(second)
        self.assertEqual((body['system'], body['thinking'], body['output_config'], 'temperature' in body),
                         ('SYS' + JSON_INSTRUCTION, {'type': 'adaptive'}, {'effort': 'high'}, False))
        self.assertEqual(body['messages'][0]['content'][0], {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'iVBORy1ieXRlcw=='}})

    def test_api_key_headers_and_refusal(self):
        token_store.save_key('anthropic', 'sk-ant-api03-k')
        self.wire.on('POST', 'v1/messages', sse_answer({'type': 'message_delta', 'delta': {'stop_reason': 'refusal'}}))
        with self.assertRaises(LlmError) as caught:
            anthropic.generate(call('anthropic', 'claude-sonnet-4-5-20250929', 'apiKey', json_mode=False))
        self.assertEqual(caught.exception.code, 'CONTENT_REFUSED')
        request = self.wire.requests[0]
        self.assertEqual((request.headers['x-api-key'], 'authorization' in request.headers), ('sk-ant-api03-k', False))
        self.assertEqual(self.wire.json(request)['system'], 'SYS')
        token_store.save_key('anthropic', 'sk-ant-oat01-k')
        with self.assertRaises(LlmError):
            anthropic.generate(call('anthropic', 'claude-sonnet-4-5-20250929', 'apiKey'))
        self.assertEqual(self.wire.requests[-1].headers['authorization'], 'Bearer sk-ant-oat01-k')


class XaiTests(LlmTestCase):
    def test_build_proxy_headers_and_426_version_learning(self):
        self.save_token('xai')
        self.wire.on('POST', 'cli-chat-proxy.grok.com', httpx.Response(426, text='Please update: requires version v1.2.0 or later'),
                     sse_answer({'choices': [{'delta': {'content': '{"g"'}}]}, {'choices': [{'delta': {'content': [{'type': 'text', 'text': ': 1}'}]}, 'finish_reason': 'stop'}]},
                                {'choices': [], 'usage': {'total_tokens': 5}}))
        result = xai.generate(call('xai', 'grok-4.7', 'oauth', params={'reasoningEffort': 'high'}))
        self.assertEqual((result.text, result.usage['total_tokens'], result.usage['finish_reason']), ('{"g": 1}', 5, 'stop'))
        first, second = self.wire.sent('cli-chat-proxy')
        for name, value in {'x-xai-token-auth': 'xai-grok-cli', 'x-grok-model-override': 'grok-4.7', 'x-grok-client-identifier': 'weboss',
                            'authorization': 'Bearer xai-access'}.items():
            self.assertEqual(second.headers[name], value, name)
        self.assertEqual((first.headers['x-grok-client-version'], second.headers['x-grok-client-version'], xai.client_version), ('1.0.13', '1.2.0', '1.2.0'))
        body = self.wire.json(second)
        self.assertEqual((body['stream'], body['stream_options'], body['response_format'], body['max_completion_tokens'], body['reasoning_effort']),
                         (True, {'include_usage': True}, {'type': 'json_object'}, 16384, 'high'))

    def test_api_key_goes_to_api_x_ai_without_proxy_headers(self):
        token_store.save_key('xai', 'xai-key')
        self.wire.on('POST', 'api.x.ai/v1/chat/completions', sse_answer({'choices': [{'delta': {'content': 'hi'}}]}))
        self.assertEqual(xai.generate(call('xai', 'grok-4.6', 'apiKey', json_mode=False)).text, 'hi')
        request = self.wire.requests[0]
        self.assertNotIn('x-grok-client-identifier', request.headers)
        self.assertNotIn('response_format', self.wire.json(request))
        with self.assertRaises(LlmError) as caught:
            xai.generate(call('xai', 'grok-4.7-build-fast', 'apiKey'))
        self.assertEqual(str(caught.exception), 'Grok 4.7 Fast requires the Grok Build OAuth connection')

    def test_oauth_401_twice_marks_reconnect(self):
        self.save_token('xai')
        self.wire.on('GET', 'openid-configuration', httpx.Response(200, json={'token_endpoint': 'https://auth.x.ai/t'}))
        self.wire.on('POST', 'auth.x.ai/t', httpx.Response(200, json={'access_token': 'x2', 'expires_in': 3600}))
        self.wire.on('POST', 'cli-chat-proxy', httpx.Response(401, text='no'))
        with self.assertRaises(LlmError) as caught:
            xai.generate(call('xai', 'grok-4.7', 'oauth'))
        self.assertEqual(caught.exception.code, 'OAUTH_RECONNECT_REQUIRED')
        self.assertEqual(len(self.wire.sent('cli-chat-proxy')), 2)


class ChatKeyTests(LlmTestCase):
    def test_openai_key_and_kimi(self):
        token_store.save_key('openai', 'sk-test')
        token_store.save_key('kimi', 'sk-kimi')
        self.wire.on('POST', 'api.openai.com/v1/chat/completions', sse_answer({'choices': [{'delta': {'content': '{}'}}]}))
        self.wire.on('POST', 'api.moonshot.ai/v1/chat/completions', httpx.Response(200, json={'choices': [{'message': {'content': 'kimi says'}}]}))
        self.assertEqual(chat.generate_openai(call('openai', 'gpt-4.1', 'apiKey', attachments=(PNG,))).text, '{}')
        body = self.wire.json(self.wire.requests[0])
        self.assertEqual((body['temperature'], body['response_format'], body['messages'][1]['content'][0]['image_url']['detail']),
                         (0.2, {'type': 'json_object'}, 'high'))
        chat.generate_openai(call('openai', 'gpt-6.2-astra', 'apiKey', params={'reasoningEffort': 'medium'}))
        self.assertNotIn('temperature', self.wire.json(self.wire.requests[1]))
        self.assertEqual(chat.generate_kimi(call('kimi', 'kimi-k2.5', 'apiKey')).text, 'kimi says')
        self.assertEqual(self.wire.json(self.wire.requests[2]), {'model': 'kimi-k2.5', 'messages': [
            {'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': 'USER'}], 'max_tokens': 16384, 'temperature': 0.2})


class AttachmentTests(LlmTestCase):
    def test_audio_only_on_gemini_and_the_size_cap(self):
        self.save_token('openai', accessToken=jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'a'}}))
        with self.assertRaises(LlmError) as caught:
            call_text_model(TextRequest('s', 'u', attachments=(WAV,), provider='openai', auth_mode='oauth'))
        self.assertEqual(caught.exception.code, 'UNSUPPORTED_ATTACHMENT')
        big = Attachment('image', 'image/png', b'x' * (config.INLINE_MEDIA_LIMIT + 1))
        with self.assertRaises(LlmError) as caught:
            call_text_model(TextRequest('s', 'u', attachments=(big,), provider='gemini', auth_mode='oauth'))
        self.assertEqual(caught.exception.code, 'UNSUPPORTED_ATTACHMENT')
        with self.assertRaises(LlmError) as caught:
            codex.generate(call('openai', 'gpt-5.6-terra', 'oauth', attachments=(WAV,)))
        self.assertEqual(caught.exception.code, 'UNSUPPORTED_ATTACHMENT')
        self.assertEqual(self.wire.requests, [])


if __name__ == '__main__':
    unittest.main()
