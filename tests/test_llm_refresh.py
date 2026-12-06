"""Token refresh: the 5-minute window, one refresh at a time, dead tokens and reconnect (weboss_llm.md 6, design 7.3)."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import threading
import time
import unittest
from unittest.mock import patch
import httpx
from backend.llm import refresh, token_store
from backend.llm.errors import OAuthError, is_dead_refresh_token_response
from tests.test_llm_support import LlmTestCase, jwt

OPENAI_TOKEN = 'https://auth.openai.com/oauth/token'
GOOGLE_TOKEN = 'https://oauth2.googleapis.com/token'


class WindowTests(LlmTestCase):
    def test_a_token_refreshes_from_five_minutes_before_expiry(self):
        access = jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'acct'}})
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(200, json={'access_token': access, 'expires_in': 3600}))
        self.save_token('openai', expiresAt=self.now[0] + 300_001)
        self.assertEqual(refresh.refresh_if_needed('openai')['accessToken'], 'openai-access')
        self.assertEqual(self.wire.requests, [])
        self.advance(1)
        fresh = refresh.refresh_if_needed('openai')
        self.assertEqual((fresh['accessToken'], fresh['refreshToken'], fresh['openAiAccountId']), (access, 'openai-refresh', 'acct'))
        self.assertEqual(fresh['expiresAt'], self.now[0] + 3_600_000 - 300_000)
        sent = self.wire.form(self.wire.requests[0])
        self.assertEqual((sent['grant_type'], sent['refresh_token']), ('refresh_token', 'openai-refresh'))

    def test_antigravity_keeps_the_full_lifetime_and_rediscovers_the_pool(self):
        self.save_token('antigravityImage', expiresAt=self.now[0] + 1000, projectId='old', projectsPool=['old'])
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(200, json={'access_token': 'ag2', 'expires_in': 3600}))
        self.wire.on('GET', 'cloudresourcemanager', httpx.Response(200, json={'projects': [
            {'projectId': 'p2', 'lifecycleState': 'ACTIVE'}, {'projectId': 'p3', 'lifecycleState': 'ACTIVE'},
            {'projectId': 'gone', 'lifecycleState': 'DELETE_REQUESTED'}]}))
        self.wire.on('POST', 'loadCodeAssist', httpx.Response(200, json={'cloudaicompanionProject': 'p3'}))
        fresh = refresh.refresh_antigravity_if_needed()
        self.assertEqual((fresh['accessToken'], fresh['projectId'], fresh['projectsPool'], fresh['expiresAt']),
                         ('ag2', 'p3', ['p3', 'p2'], self.now[0] + 3_600_000))
        self.assertEqual(token_store.get_token('antigravityImage')['projectsPool'], ['p3', 'p2'])

    def test_xai_and_gemini_records(self):
        self.save_token('xai', expiresAt=self.now[0], accountId='a1', reconnectRequired=False)
        self.wire.on('GET', 'openid-configuration', httpx.Response(200, json={'token_endpoint': 'https://auth.x.ai/token2'}))
        self.wire.on('POST', 'auth.x.ai/token2', httpx.Response(200, json={'access_token': 'x2', 'expires_in': 7200}))
        fresh = refresh.refresh_if_needed('xai')
        self.assertEqual((fresh['accessToken'], fresh['refreshToken'], fresh['authFlow'], fresh['expiresAt']),
                         ('x2', 'xai-refresh', 'refresh', self.now[0] + 7_200_000 - 300_000))
        self.save_token('gemini', expiresAt=self.now[0])
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(200, json={'access_token': 'g2', 'expires_in': 3600}))
        self.wire.on('POST', 'loadCodeAssist', httpx.Response(200, json={'cloudaicompanionProject': 'gp'}))
        fresh = refresh.refresh_if_needed('gemini')
        self.assertEqual((fresh['accessToken'], fresh['geminiProjectId']), ('g2', 'gp'))
        self.assertIn('client_secret', self.wire.form(self.wire.sent(GOOGLE_TOKEN)[0]))

    def test_missing_and_setup_token_connections(self):
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_if_needed('openai')
        self.assertEqual((caught.exception.code, str(caught.exception)), ('NOT_CONNECTED', 'Connect your OpenAI account in Settings and try again.'))
        self.save_token('anthropic', refreshToken=None, expiresAt=self.now[0] + 86_400_000)
        self.assertEqual(refresh.refresh_if_needed('anthropic')['accessToken'], 'anthropic-access')
        self.advance(86_400_000)
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_if_needed('anthropic')
        self.assertEqual(caught.exception.code, 'OAUTH_RECONNECT_REQUIRED')
        self.assertFalse(token_store.get_token('anthropic').get('reconnectRequired'))
        with self.assertRaises(OAuthError):
            refresh.refresh_if_needed('anthropic', force=True)
        self.assertTrue(token_store.get_token('anthropic')['reconnectRequired'])

    def test_a_forced_refresh_adopts_a_newer_stored_token(self):
        old = self.save_token('openai')
        # Another caller saved a fresh token between this caller's read and its refresh.
        with patch.object(token_store, 'get_token', side_effect=[old, {**old, 'accessToken': 'newer'}]):
            self.assertEqual(refresh.refresh_if_needed('openai', force=True)['accessToken'], 'newer')
        self.assertEqual(self.wire.requests, [])
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(200, json={'access_token': 'forced', 'expires_in': 3600}))
        self.assertEqual(refresh.refresh_if_needed('openai', force=True)['accessToken'], 'forced')


class CoalesceTests(LlmTestCase):
    def test_two_threads_share_one_refresh_request(self):
        self.save_token('openai', expiresAt=self.now[0])
        entered, release = threading.Event(), threading.Event()

        def token_endpoint(request):
            entered.set()
            release.wait(5)
            return httpx.Response(200, json={'access_token': 'shared', 'refresh_token': 'rotated', 'expires_in': 3600})

        self.wire.on('POST', OPENAI_TOKEN, token_endpoint)
        results = []
        first = threading.Thread(target=lambda: results.append(refresh.refresh_if_needed('openai')))
        second = threading.Thread(target=lambda: results.append(refresh.refresh_if_needed('openai')))
        first.start()
        self.assertTrue(entered.wait(5))
        second.start()
        time.sleep(0.2)
        release.set()
        first.join(5)
        second.join(5)
        self.assertEqual(len(self.wire.sent(OPENAI_TOKEN)), 1)
        self.assertEqual([r['accessToken'] for r in results], ['shared', 'shared'])
        self.assertEqual(token_store.get_token('openai')['refreshToken'], 'rotated')


class FailureTests(LlmTestCase):
    def test_dead_refresh_token_regex(self):
        self.assertTrue(is_dead_refresh_token_response(400, '{"error":"invalid_grant"}'))
        self.assertTrue(is_dead_refresh_token_response(401, '{"error":{"code":"refresh_token_reused"}}'))
        self.assertTrue(is_dead_refresh_token_response(400, 'token_expired'))
        self.assertTrue(is_dead_refresh_token_response(400, 'refresh_token_invalidated'))
        self.assertFalse(is_dead_refresh_token_response(500, 'invalid_grant'))
        self.assertFalse(is_dead_refresh_token_response(400, '{"error":"invalid_request"}'))
        self.assertFalse(is_dead_refresh_token_response(400, 'xinvalid_grantx'))

    def test_a_dead_token_marks_reconnect(self):
        self.save_token('openai', expiresAt=self.now[0], connectedAt=self.now[0] - 3_600_000)
        self.wire.on('POST', OPENAI_TOKEN, httpx.Response(400, text='{"error":"invalid_grant"}'))
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_if_needed('openai')
        self.assertEqual((caught.exception.code, caught.exception.status, str(caught.exception)),
                         ('OAUTH_RECONNECT_REQUIRED', 401, 'Your OpenAI connection expired. Reconnect it in Settings and try again.'))
        record = token_store.get_token('openai')
        self.assertEqual((record['reconnectRequired'], record['endedAt']), (True, self.now[0]))
        status = refresh.build_oauth_status()['openai']
        self.assertEqual((status['connected'], status['usable'], status['reconnectRequired']), (False, False, True))
        with self.assertRaises(OAuthError):
            refresh.refresh_if_needed('openai')
        self.assertEqual(len(self.wire.requests), 1)

    def test_a_failure_that_says_nothing_about_the_account_keeps_it_connected(self):
        self.save_token('gemini', expiresAt=self.now[0])
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(503, text='busy'))
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_if_needed('gemini')
        self.assertEqual(str(caught.exception), 'gemini refresh failed 503: busy')
        self.assertFalse(token_store.get_token('gemini').get('reconnectRequired'))
        status = refresh.build_oauth_status()['gemini']
        self.assertEqual((status['connected'], status['usable'], status['reconnectRequired'], status['lastValidationError']),
                         (True, False, False, 'gemini refresh failed 503: busy'))

    def test_a_network_failure_keeps_it_connected(self):
        self.save_token('anthropic', expiresAt=self.now[0])

        def offline(request):
            raise httpx.ConnectError('no route')

        self.wire.on('POST', 'oauth/token', offline)
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_if_needed('anthropic')
        self.assertEqual(str(caught.exception), 'anthropic token endpoint did not answer: no route')
        self.assertFalse(token_store.get_token('anthropic').get('reconnectRequired'))

    def test_antigravity_dead_and_other_failures(self):
        self.save_token('antigravityImage', expiresAt=self.now[0], projectId='p')
        self.wire.on('POST', GOOGLE_TOKEN, httpx.Response(400, json={'error': 'invalid_request', 'error_description': 'Bad thing'}),
                     httpx.Response(400, text='{"error":"invalid_grant"}'))
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_antigravity_if_needed()
        self.assertEqual(str(caught.exception), 'Antigravity refresh failed (400) invalid_request: Bad thing')
        with self.assertRaises(OAuthError) as caught:
            refresh.refresh_antigravity_if_needed()
        self.assertEqual(str(caught.exception), 'Your Antigravity connection expired. Reconnect it in Settings and try again.')
        self.assertEqual(refresh.antigravity_status(), {'connected': False, 'reconnectRequired': True, 'source': 'none'})


class StatusTests(LlmTestCase):
    def test_status_shape(self):
        self.save_token('xai', accountId='a', accountEmail='e@x')
        self.save_token('gemini', geminiProjectId='gp')
        status = refresh.build_oauth_status()
        self.assertEqual(set(status), {'antigravity', 'openai', 'anthropic', 'gemini', 'xai'})
        self.assertEqual(status['openai'], {'connected': False, 'usable': False, 'expired': False, 'expiresAt': None,
                                            'hasRefreshToken': False, 'reconnectRequired': False, 'lastValidationError': None,
                                            'authMode': 'apikey'})
        self.assertEqual((status['xai']['connected'], status['xai']['accountEmail'], status['xai']['authMode']), (True, 'e@x', 'oauth'))
        self.assertEqual(status['gemini']['geminiProjectId'], 'gp')
        self.assertEqual(refresh.antigravity_status(), {'connected': False, 'source': 'none'})

    def test_export_masks_every_token(self):
        self.save_token('xai', idToken='id')
        masked = refresh.masked_tokens()['xai']
        self.assertEqual((masked['accessToken'], masked['refreshToken'], masked['idToken']), ('set', 'set', 'set'))


if __name__ == '__main__':
    unittest.main()
