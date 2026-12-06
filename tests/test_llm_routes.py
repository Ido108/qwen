"""Every /api/oauth/* and /api/llm/* route through the app (paths and JSON shapes of weboss_llm.md 4, design 7.4)."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import os
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from backend.llm import flows, routes, token_store
from backend.llm.api import LlmError, TextResult
from tests.test_llm_support import LlmTestCase

XAI_DISCOVERY = {'issuer': 'https://auth.x.ai', 'device_authorization_endpoint': 'https://auth.x.ai/oauth2/device/code',
                 'token_endpoint': 'https://auth.x.ai/oauth2/token'}
KEY_ENV = ('GEMINI_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'XAI_API_KEY', 'KIMI_API_KEY')
STATUS_FIELDS = {'connected', 'usable', 'expired', 'expiresAt', 'hasRefreshToken', 'reconnectRequired', 'lastValidationError', 'authMode'}


class RouteTestCase(LlmTestCase):
    @classmethod
    def setUpClass(cls):
        from backend.server import app
        cls.client = TestClient(app)
        cls.headers = {'X-Studio-Token': cls.client.get('/api/config').json()['token']}

    def setUp(self):
        super().setUp()
        cleared = patch.dict(os.environ, {})
        cleared.start()
        self.addCleanup(cleared.stop)
        for name in KEY_ENV:
            os.environ.pop(name, None)

    def get(self, path: str):
        return self.client.get(path)

    def post(self, path: str, body: dict | None = None):
        return self.client.post(path, json=body if body is not None else {}, headers=self.headers)

    def put(self, path: str, body: dict):
        return self.client.put(path, json=body, headers=self.headers)

    def assertError(self, response, status: int, text: str):  # noqa: N802
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json(), {'error': text, 'detail': text})


class PkceRouteTests(RouteTestCase):
    def test_start_poll_and_paste(self):
        started = self.post('/api/oauth/start', {'provider': 'openai'}).json()
        self.assertEqual(set(started), {'authUrl', 'state'})
        self.assertTrue(started['authUrl'].startswith('https://auth.openai.com/oauth/authorize?response_type=code&'))
        self.assertEqual(self.get(f'/api/oauth/poll/{started["state"]}').json(), {'status': 'pending'})
        self.assertEqual(self.get('/api/oauth/poll/nope').json(), {'status': 'not_found'})
        self.assertError(self.post('/api/oauth/start', {'provider': 'xai'}), 400, 'Use the xAI device connection flow.')
        self.assertError(self.post('/api/oauth/start', {'provider': 'kimi'}), 500, 'Unsupported provider kimi')
        self.assertError(self.post('/api/oauth/exchange', {'provider': 'gemini', 'callbackInput': 'code'}), 400,
                         'No pending OAuth flow. Start again.')
        self.wire.on('POST', 'auth.openai.com/oauth/token', httpx.Response(401, text='bad code'))
        self.assertError(self.post('/api/oauth/exchange', {'provider': 'openai', 'callbackInput': f'x?code=c&state={started["state"]}'}),
                         400, 'Token exchange failed 401: bad code')

    def test_setup_token_paste_and_disconnect(self):
        answer = self.post('/api/oauth/exchange', {'provider': 'anthropic', 'callbackInput': '  sk-ant-oat01-abc  '})
        self.assertEqual(answer.json(), {'success': True, 'provider': 'anthropic', 'mode': 'token'})
        status = self.get('/api/oauth/status').json()
        self.assertTrue(status['anthropic']['connected'])
        self.assertFalse(status['anthropic']['hasRefreshToken'])
        state = self.post('/api/oauth/start', {'provider': 'anthropic'}).json()['state']
        self.assertEqual(self.post('/api/oauth/disconnect', {'provider': 'anthropic'}).json(), {'success': True})
        self.assertIsNone(token_store.get_token('anthropic'))
        self.assertEqual(self.get(f'/api/oauth/poll/{state}').json(), {'status': 'not_found'})

    def test_refresh(self):
        self.assertEqual(self.post('/api/oauth/refresh', {'provider': 'openai'}).status_code, 500)
        self.save_token('openai', expiresAt=self.now[0] + 60_000)
        self.wire.on('POST', 'auth.openai.com/oauth/token', httpx.Response(200, json={'access_token': 'new', 'expires_in': 3600}))
        self.assertEqual(self.post('/api/oauth/refresh', {'provider': 'openai'}).json(), {'success': True})
        self.assertEqual(token_store.get_token('openai')['accessToken'], 'new')


class StatusAndExportTests(RouteTestCase):
    def test_status_shapes(self):
        self.save_token('gemini', geminiProjectId='p-1')
        self.save_token('xai', accountId='acc', accountEmail='a@b.c')
        for path in ('/api/oauth/status', '/api/oauth-status'):
            status = self.get(path).json()
            self.assertEqual(set(status), {'antigravity', 'openai', 'anthropic', 'gemini', 'xai'})
            self.assertEqual(set(status['openai']), STATUS_FIELDS)
            self.assertEqual(set(status['gemini']), STATUS_FIELDS | {'geminiProjectId'})
            self.assertEqual(set(status['xai']), STATUS_FIELDS | {'accountId', 'accountEmail'})
            self.assertEqual((status['gemini']['connected'], status['gemini']['authMode'], status['gemini']['geminiProjectId']),
                             (True, 'oauth', 'p-1'))
            self.assertEqual((status['openai']['connected'], status['openai']['authMode']), (False, 'apikey'))
        xai = self.get('/api/oauth/xai/status').json()
        self.assertEqual((xai['connected'], xai['accountEmail']), (True, 'a@b.c'))

    def test_export_masks_and_import_never_writes_a_mask(self):
        self.save_token('openai', openAiAccountId='acct')
        exported = self.get('/api/oauth/export').json()
        self.assertEqual(exported['tokens']['openai']['accessToken'], 'set')
        self.assertEqual(exported['tokens']['openai']['refreshToken'], 'set')
        self.assertEqual(exported['tokens']['openai']['openAiAccountId'], 'acct')
        self.assertNotIn('openai-access', str(exported))
        self.assertEqual(self.post('/api/oauth/import', exported).json(), {'success': True})
        self.assertEqual(token_store.get_token('openai')['accessToken'], 'openai-access')
        newer = {'accessToken': 'imported', 'refreshToken': 'set', 'expiresAt': self.now[0] + 7_200_000}
        self.post('/api/oauth/import', {'tokens': {'openai': newer, 'gemini': {'accessToken': 'set'}, 'bogus': {'accessToken': 'x'}}})
        record = token_store.get_token('openai')
        self.assertEqual((record['accessToken'], record['refreshToken']), ('imported', 'openai-refresh'))
        self.assertIsNone(token_store.get_token('gemini'))
        self.assertNotIn('bogus', token_store.read_tokens())


class XaiRouteTests(RouteTestCase):
    def test_device_start_poll_refresh_and_disconnect(self):
        self.wire.on('GET', 'openid-configuration', httpx.Response(200, json=XAI_DISCOVERY))
        self.wire.on('POST', 'device/code', httpx.Response(200, json={
            'device_code': 'dc', 'user_code': 'ABCD-EFGH', 'verification_uri': 'https://accounts.x.ai/device',
            'verification_uri_complete': 'https://accounts.x.ai/device?code=ABCD-EFGH', 'expires_in': 600, 'interval': 1}))
        started = self.post('/api/oauth/xai/device/start').json()
        self.assertEqual(set(started), {'ok', 'state', 'userCode', 'verificationUri', 'verificationUriComplete', 'expiresInMs', 'intervalMs'})
        self.assertEqual((started['userCode'], started['intervalMs'], started['expiresInMs']), ('ABCD-EFGH', 1500, 600_000))
        self.wire.on('POST', 'oauth2/token', httpx.Response(400, json={'error': 'authorization_pending'}),
                     httpx.Response(200, json={'access_token': 'xa', 'refresh_token': 'xr', 'expires_in': 3600}))
        poll = f'/api/oauth/xai/device/poll/{started["state"]}'
        self.assertEqual(self.get(poll).json(), {'ok': True, 'status': 'pending', 'retryAfterMs': 1500})
        self.assertEqual(self.get(poll).json()['status'], 'pending')
        self.advance(1500)
        done = self.get(poll).json()
        self.assertEqual((done['status'], done['success']), ('completed', True))
        self.assertEqual(self.get(poll).json(), {'ok': True, 'status': 'not_found'})
        self.assertEqual(self.post('/api/oauth/xai/refresh').json(), {'success': True})
        self.assertEqual(self.post('/api/oauth/xai/disconnect').json(), {'success': True})
        self.assertIsNone(token_store.get_token('xai'))
        self.assertEqual(self.post('/api/oauth/xai/refresh').status_code, 400)

    def test_device_poll_exception_answers_failed_with_a_200(self):
        # The app's api helper throws on a 500 and the page would poll on until its timeout.
        flows.pending_xai_device_flows['s1'] = {'deviceCode': 'dc', 'tokenEndpoint': 'https://auth.x.ai/oauth2/token',
                                                'createdAt': self.now[0], 'expiresAt': self.now[0] + 600_000,
                                                'intervalMs': 1500, 'nextPollAt': 0}
        def refused(request):
            raise httpx.ConnectError('refused', request=request)
        self.wire.on('POST', 'oauth2/token', refused)
        response = self.get('/api/oauth/xai/device/poll/s1')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'ok': False, 'status': 'failed', 'success': False, 'error': 'refused'})

    def test_device_start_failure_is_a_400(self):
        self.wire.on('GET', 'openid-configuration', httpx.Response(200, json=XAI_DISCOVERY))
        self.wire.on('POST', 'device/code', httpx.Response(503, text='down'))
        self.assertError(self.post('/api/oauth/xai/device/start'), 400, 'xAI device start failed 503: down')


class AntigravityRouteTests(RouteTestCase):
    def test_start_poll_exchange_status_refresh_disconnect(self):
        self.assertEqual(self.get('/api/oauth/antigravity/status').json(), {'connected': False, 'source': 'none'})
        started = self.post('/api/oauth/antigravity/start').json()
        self.assertEqual(set(started), {'authUrl', 'state'})
        self.assertEqual(self.get(f'/api/oauth/antigravity/poll/{started["state"]}').json(), {'status': 'pending'})
        self.assertError(self.post('/api/oauth/antigravity/exchange', {'callbackInput': ''}), 400, 'callbackInput is required')
        self.assertError(self.post('/api/oauth/antigravity/exchange', {'callbackInput': 'http://localhost:1455/auth/callback?code=c&state=other'}), 400,
                         'OAuth flow expired or not found. Start connection again.')
        self.wire.on('POST', 'oauth2.googleapis.com/token', httpx.Response(200, json={'access_token': 'ya', 'refresh_token': 'yr', 'expires_in': 3600}))
        self.wire.on('POST', 'loadCodeAssist', httpx.Response(200, json={'cloudaicompanionProject': 'ag-1'}))
        answer = self.post('/api/oauth/antigravity/exchange', {'callbackInput': f'http://localhost:1455/auth/callback?code=c&state={started["state"]}'})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(set(answer.json()), {'success', 'projectId', 'expiresAt'})
        self.assertEqual(self.get(f'/api/oauth/antigravity/poll/{started["state"]}').json()['status'], 'completed')
        status = self.get('/api/oauth/antigravity/status').json()
        self.assertEqual((status['connected'], status['source'], status['refreshable']), (True, 'browser', True))
        self.assertEqual(set(self.post('/api/oauth/antigravity/refresh').json()), {'success', 'projectId', 'expiresAt'})
        self.assertEqual(self.post('/api/oauth/antigravity/disconnect').json(), {'success': True})
        self.assertEqual(self.get('/api/oauth/antigravity/status').json()['connected'], False)
        self.assertEqual(flows.pending_antigravity_flows, {})


class LlmSettingsRouteTests(RouteTestCase):
    def test_settings_defaults_save_and_keys(self):
        saved = self.get('/api/llm/settings').json()
        self.assertEqual({k: saved[k] for k in ('provider', 'model', 'allowApiKeyFallback')},
                         {'provider': 'gemini', 'model': 'gemini-3.8-flash', 'allowApiKeyFallback': False})
        self.assertEqual(saved['authModes'], {'gemini': 'oauth', 'openai': 'oauth', 'anthropic': 'oauth', 'xai': 'apiKey', 'kimi': 'apiKey'})
        self.assertEqual(saved['keys'], {'gemini': False, 'openai': False, 'anthropic': False, 'xai': False, 'kimi': False})
        changed = self.put('/api/llm/settings', {**saved, 'provider': 'openai', 'model': 'gpt-6.2-sol', 'keys': {'openai': True}}).json()
        self.assertEqual((changed['provider'], changed['model'], changed['lastTextModels']['openai:oauth']), ('openai', 'gpt-6.2-sol', 'gpt-6.2-sol'))
        self.assertEqual(changed['keys']['openai'], False)
        self.assertError(self.put('/api/llm/keys', {'provider': 'nope', 'key': 'x'}), 400, 'Unknown provider nope')
        keyed = self.put('/api/llm/keys', {'provider': 'openai', 'key': 'sk-abcsk-abc'}).json()
        self.assertTrue(keyed['keys']['openai'])
        self.assertEqual(token_store.read_keys()['openai'], 'sk-abc')
        self.assertNotIn('sk-abc', str(self.get('/api/llm/settings').json()))
        self.assertFalse(self.put('/api/llm/keys', {'provider': 'openai', 'key': ''}).json()['keys']['openai'])

    def test_models(self):
        rows = self.get('/api/llm/models?provider=anthropic&authMode=antigravity').json()
        self.assertEqual([r['id'] for r in rows], ['claude-opus-5-5', 'claude-sonnet-5-5'])
        self.assertEqual(set(rows[0]), {'id', 'name', 'reasoningLevels', 'defaultReasoning', 'maxOutputTokens'})
        self.assertEqual(rows[0]['maxOutputTokens'], 128000)
        self.assertIn('gemini-3.8-flash', [r['id'] for r in self.get('/api/llm/models?provider=gemini&authMode=oauth').json()])
        self.assertError(self.get('/api/llm/models?provider=nope&authMode=oauth'), 400, 'Unknown provider nope')

    def test_test_call(self):
        result = TextResult(text=' OK \n', provider='gemini', model='gemini-3.8-flash', auth_mode='oauth', wire_model='gemini-3.8-flash')
        with patch.object(routes, 'call_text_model', return_value=result) as called:
            answer = self.post('/api/llm/test', {'provider': 'gemini', 'authMode': 'oauth'}).json()
        self.assertEqual({k: answer[k] for k in ('ok', 'text', 'model', 'wireModel')},
                         {'ok': True, 'text': 'OK', 'model': 'gemini-3.8-flash', 'wireModel': 'gemini-3.8-flash'})
        self.assertIsInstance(answer['ms'], int)
        request = called.call_args.args[0]
        self.assertEqual((request.provider, request.auth_mode, request.model, request.json_mode), ('gemini', 'oauth', None, False))
        failure = LlmError('NOT_CONNECTED', 'Connect Gemini in Settings and try again.', 'gemini')
        with patch.object(routes, 'call_text_model', side_effect=failure):
            self.assertError(self.post('/api/llm/test', {}), 400, 'Connect Gemini in Settings and try again.')

    def test_no_route_ever_answers_a_raw_token(self):
        self.save_token('openai', openAiAccountId='acct')
        self.save_token('antigravityImage', projectId='ag', projectsPool=['ag'])
        token_store.save_key('gemini', 'AIzaSy-secret')
        for path in ('/api/oauth/status', '/api/oauth/export', '/api/oauth/antigravity/status', '/api/oauth/xai/status', '/api/llm/settings'):
            text = self.get(path).text
            for secret in ('openai-access', 'openai-refresh', 'antigravityImage-access', 'antigravityImage-refresh', 'AIzaSy-secret'):
                self.assertNotIn(secret, text, path)
