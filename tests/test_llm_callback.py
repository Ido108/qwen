"""The 1455 sign-in listener binds only while a sign-in waits (design 7.4, deviation 6, fix F3).

The listener binds a free local port here (patched over 1455), so the tests never touch the real 1455."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import os
import socket
import urllib.error
import urllib.request
from unittest.mock import patch
import httpx
from backend.llm import callback_server, flows, token_store
from tests.test_llm_support import LlmTestCase, jwt

OPENAI_TOKEN = 'https://auth.openai.com/oauth/token'


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def port_is_free(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', port))
        except OSError:
            return False
    return True


def get(port: int, path: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=10) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


class CallbackListenerTests(LlmTestCase):
    def setUp(self):
        super().setUp()
        self.port = free_port()
        for target in (patch.object(callback_server, 'PORT', self.port), patch.dict(os.environ, {'QWEN_OAUTH_CALLBACK': '1'})):
            target.start()
            self.addCleanup(target.stop)

    def test_nothing_listens_before_a_sign_in(self):
        import backend.server  # noqa: F401 - the app import must not bind the listener
        self.assertFalse(callback_server.is_running())
        self.assertTrue(port_is_free(self.port))

    def test_a_flow_binds_the_listener_and_the_page_answers(self):
        state = flows.oauth_start('openai')['state']
        self.assertTrue(callback_server.is_running())
        self.assertEqual(get(self.port, '/other')[0], 404)
        access = jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'acct-1'}})
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(200, json={'access_token': access, 'refresh_token': 'r', 'expires_in': 3600}))
        status, page = get(self.port, f'/auth/callback?code=c&state={state}')
        self.assertEqual(status, 200)
        self.assertIn('Connected Successfully', page)
        self.assertIn('setTimeout(()=>window.close(),1500)', page)
        self.assertEqual(flows.oauth_poll(state), {'status': 'completed', 'success': True})
        self.assertEqual(token_store.get_token('openai')['openAiAccountId'], 'acct-1')

    def test_an_error_page_is_escaped_and_completes_the_flow(self):
        state = flows.antigravity_start()['state']
        status, page = get(self.port, f'/auth/callback?error=%3Cb%3Eno%3C%2Fb%3E&state={state}')
        self.assertEqual(status, 400)
        self.assertIn('Authentication Failed', page)
        self.assertIn('&lt;b&gt;no&lt;/b&gt;', page)
        self.assertEqual(flows.antigravity_poll(state)['error'], '<b>no</b>')

    def test_any_failure_after_the_exchange_completes_the_flow_with_the_error(self):
        state = flows.oauth_start('openai')['state']
        access = jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'acct-1'}})
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(200, json={'access_token': access, 'refresh_token': 'r', 'expires_in': 3600}))
        with patch.object(token_store, 'set_token', side_effect=RuntimeError('DPAPI failed')):
            status, page = get(self.port, f'/auth/callback?code=c&state={state}')
        self.assertEqual(status, 500)
        self.assertIn('DPAPI failed', page)
        self.assertEqual(flows.oauth_poll(state), {'status': 'completed', 'success': False, 'error': 'DPAPI failed'})

    def test_the_listener_closes_60_seconds_after_the_last_flow_ends(self):
        flows.oauth_start('anthropic')
        flows.oauth_disconnect('anthropic')
        flows.tick()
        self.advance(59_000)
        flows.tick()
        self.assertTrue(callback_server.is_running())
        self.advance(1_000)
        flows.tick()
        self.assertFalse(callback_server.is_running())
        self.assertTrue(port_is_free(self.port))

    def test_a_pending_flow_keeps_it_bound(self):
        flows.oauth_start('gemini')
        self.advance(9 * 60_000)
        flows.tick()
        self.assertTrue(callback_server.is_running())

    def test_a_new_flow_in_the_grace_time_reuses_the_socket(self):
        flows.oauth_start('openai')
        flows.oauth_disconnect('openai')
        flows.tick()
        bound = callback_server._server
        self.advance(30_000)
        flows.antigravity_start()
        self.assertIs(callback_server._server, bound)
        self.advance(61_000)
        flows.tick()
        self.assertTrue(callback_server.is_running())
        flows.antigravity_disconnect()
        self.advance(60_000)
        flows.tick()
        self.assertFalse(callback_server.is_running())

    def test_the_ten_minute_sweep_also_releases_the_listener(self):
        flows.oauth_start('openai')
        flows.tick()
        self.advance(11 * 60_000)
        flows.tick()
        self.assertEqual(flows.pending_oauth_flows, {})
        self.advance(60_000)
        flows.tick()
        self.assertFalse(callback_server.is_running())

    def test_a_taken_port_falls_back_to_the_paste_field(self):
        with socket.socket() as holder:
            holder.bind(('127.0.0.1', self.port))
            holder.listen(1)
            with self.assertLogs('backend.llm.callback_server', 'WARNING') as logged:
                started = flows.oauth_start('openai')
            self.assertEqual(set(started), {'authUrl', 'state'})
            self.assertFalse(callback_server.is_running())
            self.assertIn('Could not start callback server on port', logged.output[0])
            self.assertEqual(flows.oauth_poll(started['state']), {'status': 'pending'})

    def test_a_port_held_with_reuse_address_is_not_shared(self):
        # Another app's Python listener (lip-reader) binds with SO_REUSEADDR; on Windows a second SO_REUSEADDR bind
        # would succeed and split the callbacks between the two apps.
        with socket.socket() as holder:
            holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            holder.bind(('127.0.0.1', self.port))
            holder.listen(1)
            with self.assertLogs('backend.llm.callback_server', 'WARNING'):
                flows.oauth_start('openai')
            self.assertFalse(callback_server.is_running())

    def test_qwen_oauth_callback_0_never_binds(self):
        with patch.dict(os.environ, {'QWEN_OAUTH_CALLBACK': '0'}):
            flows.oauth_start('openai')
            self.assertFalse(callback_server.is_running())

    def test_stop_frees_the_port(self):
        flows.oauth_start('openai')
        callback_server.stop()
        self.assertFalse(callback_server.is_running())
        self.assertTrue(port_is_free(self.port))
        callback_server.stop()
