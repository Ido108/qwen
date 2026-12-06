"""PKCE, Antigravity and xAI device sign-in flows (weboss_llm.md 4, design 7.4)."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import base64
import hashlib
import re
import unittest
from urllib.parse import parse_qsl, urlparse
import httpx
from backend.llm import config, flows, identity, token_store
from backend.llm.errors import OAuthError
from tests.test_llm_support import LlmTestCase, jwt

GOOGLE_TOKEN = 'https://oauth2.googleapis.com/token'
OPENAI_TOKEN = 'https://auth.openai.com/oauth/token'


def query_keys(url: str) -> list[str]:
    return [k for k, _ in parse_qsl(urlparse(url).query)]


class PkceShapeTests(LlmTestCase):
    def test_verifier_challenge_and_state_shapes(self):
        verifier, challenge = identity.generate_pkce()
        self.assertRegex(verifier, r'^[A-Za-z0-9_-]{43}$')
        expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip('=')
        self.assertEqual(challenge, expected)
        self.assertRegex(identity.new_state(16), r'^[0-9a-f]{32}$')
        self.assertRegex(identity.new_state(18), r'^[0-9a-f]{36}$')

    def test_authorize_parameters_in_weboss_order(self):
        base = ['response_type', 'client_id', 'redirect_uri', 'scope', 'code_challenge', 'code_challenge_method', 'state']
        expected = {'openai': base + ['id_token_add_organizations', 'codex_cli_simplified_flow', 'originator'],
                    'gemini': base + ['access_type', 'prompt'], 'anthropic': base + ['code']}
        for provider, keys in expected.items():
            started = flows.oauth_start(provider)
            self.assertEqual(set(started), {'authUrl', 'state'})
            self.assertEqual(query_keys(started['authUrl']), keys, provider)
            params = dict(parse_qsl(urlparse(started['authUrl']).query))
            self.assertEqual((params['state'], params['code_challenge_method'], params['response_type']), (started['state'], 'S256', 'code'))
        self.assertEqual(dict(parse_qsl(urlparse(flows.oauth_start('openai')['authUrl']).query))['originator'], 'moise')
        antigravity = flows.antigravity_start()
        self.assertEqual(query_keys(antigravity['authUrl']), base + ['access_type', 'prompt'])
        self.assertIn(antigravity['state'], flows.pending_antigravity_flows)

    def test_start_errors(self):
        with self.assertRaises(OAuthError) as caught:
            flows.oauth_start('xai')
        self.assertEqual((str(caught.exception), caught.exception.status), ('Use the xAI device connection flow.', 400))
        with self.assertRaises(OAuthError) as caught:
            flows.oauth_start('kimi')
        self.assertEqual((str(caught.exception), caught.exception.status), ('Unsupported provider kimi', 500))


class PasteTests(LlmTestCase):
    def test_parse_callback_inputs(self):
        url = 'http://localhost:1455/auth/callback?code=abc&state=xyz'
        self.assertEqual(identity.parse_oauth_callback(url, 'openai'), {'code': 'abc', 'state': 'xyz', 'error': '', 'errorDescription': ''})
        self.assertEqual(identity.parse_oauth_callback('c0de#st4te', 'anthropic')['state'], 'st4te')
        self.assertEqual(identity.parse_oauth_callback('c0de#st4te', 'openai'), {'code': 'c0de#st4te', 'state': '', 'error': '', 'errorDescription': ''})
        denied = identity.parse_oauth_callback('https://x/cb?error=access_denied&error_description=No', 'gemini')
        self.assertEqual((denied['error'], denied['errorDescription']), ('access_denied', 'No'))

    def test_setup_token_is_saved_for_24_hours_without_a_call(self):
        answer = flows.oauth_exchange('anthropic', 'sk-ant-oat01-abc')
        self.assertEqual(answer, {'success': True, 'provider': 'anthropic', 'mode': 'token'})
        self.assertEqual(token_store.get_token('anthropic'),
                         {'accessToken': 'sk-ant-oat01-abc', 'refreshToken': None, 'expiresAt': self.now[0] + 86_400_000})
        self.assertEqual(self.wire.requests, [])

    def test_error_texts(self):
        def failure(provider, value):
            with self.assertRaises(OAuthError) as caught:
                flows.oauth_exchange(provider, value)
            return str(caught.exception)

        self.assertEqual(failure('openai', 'abc'), 'No pending OAuth flow. Start again.')
        self.assertEqual(failure('anthropic', 'sk-ant-api03-key'), 'No pending OAuth flow. Start again.')
        state = flows.oauth_start('openai')['state']
        self.assertEqual(failure('openai', 'http://localhost:1455/auth/callback?error=access_denied'), 'access_denied:')
        self.assertEqual(failure('openai', 'http://localhost:1455/auth/callback?state=' + state), 'Could not extract authorization code from input')
        self.assertEqual(failure('openai', 'http://localhost:1455/auth/callback?code=c&state=other'), 'State mismatch')
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(400, text='{"error":"invalid_grant"}'))
        self.assertEqual(failure('openai', f'http://localhost:1455/auth/callback?code=c&state={state}'),
                         'Token exchange failed 400: {"error":"invalid_grant"}')

    def test_paste_exchange_saves_the_tokens_and_completes_the_flow(self):
        access = jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'acct-1'}})
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(200, json={'access_token': access, 'refresh_token': 'r1', 'expires_in': 7200}))
        state = flows.oauth_start('openai')['state']
        flows.oauth_start('gemini')
        answer = flows.oauth_exchange('openai', f'http://localhost:1455/auth/callback?code=the-code&state={state}')
        self.assertEqual(answer, {'success': True, 'provider': 'openai'})
        sent = self.wire.form(self.wire.sent(OPENAI_TOKEN)[0])
        self.assertEqual({k: sent[k] for k in ('grant_type', 'code', 'redirect_uri')},
                         {'grant_type': 'authorization_code', 'code': 'the-code', 'redirect_uri': 'http://localhost:1455/auth/callback'})
        self.assertEqual(sent['code_verifier'], flows.pending_oauth_flows[state]['verifier'])
        record = token_store.get_token('openai')
        self.assertEqual((record['refreshToken'], record['openAiAccountId'], record['expiresAt'], record['connectedAt']),
                         ('r1', 'acct-1', self.now[0] + 7_200_000, self.now[0]))
        self.assertEqual(flows.oauth_poll(state), {'status': 'completed', 'success': True})

    def test_bare_code_uses_the_newest_pending_flow_of_that_provider(self):
        self.wire.on('POST', 'console.anthropic.com/v1/oauth/token', httpx.Response(200, json={'access_token': 'a', 'refresh_token': 'r'}))
        flows.oauth_start('anthropic')
        self.advance(1000)
        newest = flows.oauth_start('anthropic')['state']
        flows.oauth_exchange('anthropic', 'the-code')
        sent = self.wire.json(self.wire.sent('oauth/token')[0])
        self.assertEqual((sent['state'], sent['code']), (newest, 'the-code'))


class PollAndCallbackTests(LlmTestCase):
    def test_poll_states(self):
        self.assertEqual(flows.oauth_poll('missing'), {'status': 'not_found'})
        state = flows.oauth_start('gemini')['state']
        self.assertEqual(flows.oauth_poll(state), {'status': 'pending'})
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(200, json={'access_token': 'g', 'refresh_token': 'r', 'expires_in': 3600}))
        self.wire.on('POST', 'loadCodeAssist', httpx.Response(200, json={'cloudaicompanionProject': 'proj-1'}))
        status, page = flows.handle_callback(f'code=c&state={state}')
        self.assertEqual(status, 200)
        self.assertIn('Connected Successfully', page)
        self.assertEqual(flows.oauth_poll(state), {'status': 'completed', 'success': True})
        self.assertEqual(token_store.get_token('gemini')['geminiProjectId'], 'proj-1')
        self.assertEqual(flows.handle_callback(f'code=c&state={state}')[0], 400)

    def test_callback_failures_complete_the_flow_with_the_error(self):
        state = flows.oauth_start('openai')['state']
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(500, text='boom'))
        status, page = flows.handle_callback(f'code=c&state={state}')
        self.assertEqual(status, 500)
        self.assertEqual(flows.oauth_poll(state), {'status': 'completed', 'success': False, 'error': 'Token exchange failed (500): boom'})
        other = flows.oauth_start('openai')['state']
        status, page = flows.handle_callback(f'error=<b>denied</b>&state={other}')
        self.assertEqual(status, 400)
        self.assertIn('&lt;b&gt;denied&lt;/b&gt;', page)
        self.assertEqual(flows.oauth_poll(other)['error'], '<b>denied</b>')
        self.assertIn('Missing code or state parameter', flows.handle_callback('code=c')[1])
        self.assertIn('Unknown OAuth state. Start the flow again.', flows.handle_callback('code=c&state=nope')[1])

    def test_completed_flows_leave_after_60_seconds(self):
        state = flows.oauth_start('openai')['state']
        flows.handle_callback(f'error=access_denied&state={state}')
        self.advance(59_999)
        flows.tick()
        self.assertEqual(flows.oauth_poll(state)['status'], 'completed')
        self.advance(1)
        flows.tick()
        self.assertEqual(flows.oauth_poll(state), {'status': 'not_found'})

    def test_five_minute_sweep_drops_flows_older_than_ten_minutes(self):
        self.wire.on('GET', 'openid-configuration', httpx.Response(200, json={'device_authorization_endpoint': 'https://auth.x.ai/device',
                                                                                 'token_endpoint': 'https://auth.x.ai/token'}))
        self.wire.on('POST', 'auth.x.ai/device', httpx.Response(200, json={'device_code': 'd', 'user_code': 'U', 'expires_in': 3600}))
        pkce = flows.oauth_start('openai')['state']
        anti = flows.antigravity_start()['state']
        device = flows.xai_device_start()['state']
        for minutes, present in ((5, True), (10, True), (15, False)):
            self.now[0] = 1_800_000_000_000 + minutes * 60_000
            flows.tick()
            self.assertEqual((pkce in flows.pending_oauth_flows, anti in flows.pending_antigravity_flows,
                              device in flows.pending_xai_device_flows), (present,) * 3, minutes)

    def test_disconnect_drops_that_providers_flows(self):
        openai = flows.oauth_start('openai')['state']
        gemini = flows.oauth_start('gemini')['state']
        self.save_token('openai')
        self.assertEqual(flows.oauth_disconnect('openai'), {'success': True})
        self.assertIsNone(token_store.get_token('openai'))
        self.assertEqual((openai in flows.pending_oauth_flows, gemini in flows.pending_oauth_flows), (False, True))
        flows.antigravity_start()
        self.assertEqual(flows.antigravity_disconnect(), {'success': True})
        self.assertEqual(flows.pending_antigravity_flows, {})


class AntigravityFlowTests(LlmTestCase):
    def test_paste_exchange_errors_and_success(self):
        def failure(value):
            with self.assertRaises(OAuthError) as caught:
                flows.antigravity_exchange(value)
            return str(caught.exception), caught.exception.status

        self.assertEqual(failure(''), ('callbackInput is required', 400))
        self.assertEqual(failure('just-a-code'), ('Could not parse callback URL. Paste full URL with code and state.', 400))
        self.assertEqual(failure('http://localhost:1455/auth/callback?code=c&state=nope'),
                         ('OAuth flow expired or not found. Start connection again.', 400))
        state = flows.antigravity_start()['state']
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(200, json={'access_token': 'ag', 'expires_in': 3600}))
        self.assertEqual(failure(f'http://localhost:1455/auth/callback?code=c&state={state}')[1], 500)
        self.wire.routes.clear()
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(200, json={'access_token': 'ag', 'refresh_token': 'agr', 'expires_in': 3600}))
        self.wire.on('GET', 'cloudresourcemanager', httpx.Response(200, json={'projects': [{'projectId': 'p2', 'lifecycleState': 'ACTIVE'}]}))
        self.wire.on('POST', 'loadCodeAssist', httpx.Response(200, json={'cloudaicompanionProject': {'id': 'p1'}}))
        answer = flows.antigravity_exchange(f'http://localhost:1455/auth/callback?code=c&state={state}')
        self.assertEqual(answer, {'success': True, 'projectId': 'p1', 'expiresAt': self.now[0] + 3_600_000})
        self.assertEqual(token_store.get_token('antigravityImage')['projectsPool'], ['p1', 'p2'])
        self.assertEqual(flows.antigravity_poll(state), {'status': 'completed', 'success': True, 'error': None, 'projectId': 'p1'})


class XaiDeviceTests(LlmTestCase):
    def setUp(self):
        super().setUp()
        self.wire.on('GET', 'openid-configuration', httpx.Response(200, json={'device_authorization_endpoint': 'https://auth.x.ai/device',
                                                                                 'token_endpoint': 'https://auth.x.ai/token'}))

    def test_start_shape_and_interval_floors(self):
        self.wire.on('POST', 'auth.x.ai/device', httpx.Response(200, json={
            'device_code': 'd', 'user_code': 'ABCD', 'verification_uri': 'https://x.ai/d', 'interval': 1, 'expires_in': 10}))
        started = flows.xai_device_start()
        self.assertEqual({k: v for k, v in started.items() if k != 'state'},
                         {'ok': True, 'userCode': 'ABCD', 'verificationUri': 'https://x.ai/d', 'verificationUriComplete': 'https://x.ai/d',
                          'expiresInMs': 60_000, 'intervalMs': 1500})
        self.assertEqual(self.wire.form(self.wire.sent('auth.x.ai/device')[0])['scope'], config.XAI_OAUTH['scope'])

    def test_start_failure_text(self):
        self.wire.on('POST', 'auth.x.ai/device', httpx.Response(503, text='down'))
        with self.assertRaises(OAuthError) as caught:
            flows.xai_device_start()
        self.assertEqual(str(caught.exception), 'xAI device start failed 503: down')

    def test_poll_states(self):
        self.wire.on('POST', 'auth.x.ai/device', httpx.Response(200, json={'device_code': 'd', 'user_code': 'U', 'interval': 5, 'expires_in': 900}))
        token = jwt({'sub': 'acct-9', 'email': 'a@b.c'})
        self.wire.on('POST', 'auth.x.ai/token', httpx.Response(400, json={'error': 'authorization_pending'}),
                     httpx.Response(400, json={'error': 'slow_down'}), httpx.Response(500, text='odd'),
                     httpx.Response(200, json={'access_token': token, 'refresh_token': 'xr', 'expires_in': 3600}))
        state = flows.xai_device_start()['state']
        self.assertEqual(flows.xai_device_poll(state), {'ok': True, 'status': 'pending', 'retryAfterMs': 5000})
        self.advance(1000)
        self.assertEqual(flows.xai_device_poll(state), {'ok': True, 'status': 'pending', 'retryAfterMs': 4000})
        self.assertEqual(len(self.wire.sent('auth.x.ai/token')), 1)
        self.advance(4000)
        self.assertEqual(flows.xai_device_poll(state), {'ok': True, 'status': 'pending', 'retryAfterMs': 10_000})
        self.advance(5000)   # slow_down set the next poll with the old interval; the following one waits 10 s
        self.assertEqual(flows.xai_device_poll(state),
                         {'ok': True, 'status': 'failed', 'success': False, 'error': 'xAI device poll failed 500: odd'})
        self.advance(10_000)
        done = flows.xai_device_poll(state)
        self.assertEqual((done['status'], done['success'], done['accountId'], done['accountEmail']), ('completed', True, 'acct-9', 'a@b.c'))
        self.assertEqual(done['expiresAt'], self.now[0] + 3_600_000 - 300_000)
        self.assertEqual(flows.xai_device_poll(state), {'ok': True, 'status': 'not_found'})
        sent = self.wire.form(self.wire.sent('auth.x.ai/token')[0])
        self.assertEqual((sent['grant_type'], sent['device_code']), ('urn:ietf:params:oauth:grant-type:device_code', 'd'))

    def test_denied_and_expired(self):
        self.wire.on('POST', 'auth.x.ai/device', httpx.Response(200, json={'device_code': 'd', 'expires_in': 900}))
        self.wire.on('POST', 'auth.x.ai/token', httpx.Response(400, json={'error': 'access_denied'}), httpx.Response(400, json={'error': 'expired_token'}))
        denied = flows.xai_device_start()['state']
        self.assertEqual(flows.xai_device_poll(denied), {'ok': True, 'status': 'denied', 'success': False, 'error': 'xAI connection was denied'})
        expired = flows.xai_device_start()['state']
        self.assertEqual(flows.xai_device_poll(expired)['error'], 'xAI connection code expired')
        late = flows.xai_device_start()['state']
        self.advance(900_000)
        self.assertEqual(flows.xai_device_poll(late), {'ok': True, 'status': 'expired', 'success': False, 'error': 'xAI connection code expired'})
        flows.xai_device_start()
        self.assertEqual(flows.xai_disconnect(), {'success': True})
        self.assertEqual(flows.pending_xai_device_flows, {})


if __name__ == '__main__':
    unittest.main()
