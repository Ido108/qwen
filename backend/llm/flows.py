"""Pending sign-in flows: PKCE (Gemini CLI, OpenAI, Claude), Antigravity and the xAI device code
(weboss server.js 29451-30211 and the 1455 callback 42740-42861)."""
from __future__ import annotations
import html
import logging
import threading
from urllib.parse import parse_qs, urlencode
from . import callback_server, config, identity, token_store, transport
from .errors import OAuthError, sanitize

log = logging.getLogger(__name__)

COMPLETED_KEEP_MS = 60_000
SWEEP_EVERY_MS = 5 * 60_000
SWEEP_AGE_MS = 10 * 60_000
BACKGROUND = True            # tests turn the maintenance thread off and call tick() themselves

LOCK = threading.RLock()
pending_oauth_flows: dict[str, dict] = {}
pending_antigravity_flows: dict[str, dict] = {}
pending_xai_device_flows: dict[str, dict] = {}
_last_sweep = 0
_maintenance: threading.Thread | None = None


# ---------------------------------------------------------------- maintenance

def _complete(flow: dict, result: dict) -> None:
    flow.update(completed=True, result=result, completedAt=config.now_ms())


def _waiting() -> bool:
    return any(not f['completed'] for f in (*pending_oauth_flows.values(), *pending_antigravity_flows.values()))


def _release_if_idle() -> None:
    if not _waiting():
        callback_server.release_when_idle()


def tick() -> None:
    """Completed flows leave 60 s after completion; every 5 minutes flows older than 10 minutes leave (the xAI device
    map included, weboss gap 12); the 1455 listener closes 60 s after the last pending flow ended."""
    global _last_sweep
    now = config.now_ms()
    with LOCK:
        for flows in (pending_oauth_flows, pending_antigravity_flows):
            for state in [s for s, f in flows.items() if f['completed'] and now - f.get('completedAt', now) >= COMPLETED_KEEP_MS]:
                flows.pop(state, None)
        if now - _last_sweep >= SWEEP_EVERY_MS:
            _last_sweep = now
            for flows in (pending_oauth_flows, pending_antigravity_flows, pending_xai_device_flows):
                for state in [s for s, f in flows.items() if now - f['createdAt'] > SWEEP_AGE_MS]:
                    flows.pop(state, None)
        _release_if_idle()
    callback_server.tick()


def _loop() -> None:
    import time
    while True:
        time.sleep(5)
        try:
            tick()
        except Exception:  # noqa: BLE001 - the loop must keep running
            log.exception('[OAUTH] flow maintenance failed')


def _ensure_maintenance() -> None:
    global _maintenance, _last_sweep
    if not _last_sweep:
        _last_sweep = config.now_ms()
    if BACKGROUND and (_maintenance is None or not _maintenance.is_alive()):
        _maintenance = threading.Thread(target=_loop, name='oauth-flows', daemon=True)
        _maintenance.start()


def _flow_started() -> None:
    _ensure_maintenance()
    callback_server.ensure_running()


def reset() -> None:
    """Forget every pending flow (tests)."""
    global _last_sweep
    with LOCK:
        pending_oauth_flows.clear()
        pending_antigravity_flows.clear()
        pending_xai_device_flows.clear()
        _last_sweep = 0


# ---------------------------------------------------------------- PKCE: Gemini CLI, OpenAI, Claude

def ensure_provider_config(provider: str) -> dict:
    entry = config.OAUTH_PROVIDERS.get(provider)
    if not entry:
        raise OAuthError(f'Unsupported provider {provider}', status=500)
    return entry


def authorize_params(provider: str, entry: dict, challenge: str, state: str) -> dict:
    params = {'response_type': 'code', 'client_id': entry['clientId'], 'redirect_uri': entry['redirectUri'],
              'scope': entry['scope'], 'code_challenge': challenge, 'code_challenge_method': 'S256', 'state': state}
    if provider == 'openai':
        params.update({'id_token_add_organizations': 'true', 'codex_cli_simplified_flow': 'true', 'originator': 'moise'})
    elif provider in ('gemini', 'antigravity'):
        params.update({'access_type': 'offline', 'prompt': 'consent'})
    elif provider == 'anthropic':
        params['code'] = 'true'
    return params


def oauth_start(provider: str) -> dict:
    if provider == 'xai':
        raise OAuthError('Use the xAI device connection flow.')
    entry = ensure_provider_config(provider)
    state = identity.new_state(16)
    verifier, challenge = identity.generate_pkce()
    with LOCK:
        pending_oauth_flows[state] = {'provider': provider, 'verifier': verifier, 'redirectUri': entry['redirectUri'],
                                      'createdAt': config.now_ms(), 'completed': False, 'result': None}
    _flow_started()
    return {'authUrl': f'{entry["authorizeUrl"]}?{urlencode(authorize_params(provider, entry, challenge, state))}', 'state': state}


def oauth_poll(state: str) -> dict:
    flow = pending_oauth_flows.get(state)
    if not flow:
        return {'status': 'not_found'}
    if flow['completed']:
        result = flow['result'] or {}
        out = {'status': 'completed', 'success': bool(result.get('success'))}
        if result.get('error'):
            out['error'] = result['error']
        return out
    return {'status': 'pending'}


def _exchange_code(provider: str, code: str, state: str, flow: dict, paren_status: bool, connected_at: bool) -> dict:
    entry = ensure_provider_config(provider)
    payload = {'grant_type': 'authorization_code', 'client_id': entry['clientId'], 'code': code,
               'code_verifier': flow['verifier'], 'redirect_uri': flow.get('redirectUri') or entry['redirectUri']}
    if provider == 'anthropic':
        payload['state'] = state
    if entry.get('clientSecret'):
        payload['client_secret'] = entry['clientSecret']
    with transport.client(30) as http:
        response = http.post(entry['tokenUrl'], json=payload) if entry['useJson'] else http.post(entry['tokenUrl'], data=payload)
    if not response.is_success:
        status = f'({response.status_code})' if paren_status else str(response.status_code)
        raise OAuthError(f'Token exchange failed {status}: {sanitize(response.text, 1000)}')
    data = response.json()
    now = config.now_ms()
    record = {'accessToken': data.get('access_token'), 'refreshToken': data.get('refresh_token') or None,
              'expiresAt': now + int(float(data.get('expires_in') or 3600) * 1000)}
    if connected_at:
        record['connectedAt'] = now
    if provider == 'gemini':
        record['geminiProjectId'] = identity.discover_gemini_project(record['accessToken'])
    elif provider == 'openai':
        record['openAiAccountId'] = identity.extract_openai_account_id(record['accessToken'])
    token_store.set_token(provider, record)
    return record


def _newest_pending(provider: str) -> tuple[str | None, dict | None]:
    flows = [(s, f) for s, f in pending_oauth_flows.items() if f['provider'] == provider and not f['completed']]
    return max(flows, key=lambda item: item[1]['createdAt']) if flows else (None, None)


def oauth_exchange(provider: str, callback_input: str) -> dict:
    ensure_provider_config(provider)
    raw = str(callback_input or '').strip()
    if provider == 'anthropic' and raw.startswith('sk-ant-oat'):
        # weboss: the setup-token is saved as is, for 24 h, with no refresh token and no validation call.
        token_store.set_token('anthropic', {'accessToken': raw, 'refreshToken': None, 'expiresAt': config.now_ms() + 86_400_000})
        return {'success': True, 'provider': provider, 'mode': 'token'}
    parsed = identity.parse_oauth_callback(raw, provider)
    with LOCK:
        # Qwen has no Express session: the flow is the one of the pasted state, else the newest pending one (deviation 2).
        state, flow = (parsed['state'], pending_oauth_flows.get(parsed['state'])) if parsed.get('state') else (None, None)
        if not flow:
            pending_state, flow = _newest_pending(provider)
            state = state or pending_state
    if not flow or flow['provider'] != provider:
        raise OAuthError('No pending OAuth flow. Start again.')
    if parsed.get('error'):
        raise OAuthError(f'{parsed["error"]}: {parsed.get("errorDescription") or ""}'.strip())
    if not parsed.get('code'):
        raise OAuthError('Could not extract authorization code from input')
    flow_state = next((s for s, f in pending_oauth_flows.items() if f is flow), state)
    if parsed.get('state') and parsed['state'] != flow_state:
        raise OAuthError('State mismatch')
    _exchange_code(provider, parsed['code'], flow_state, flow, paren_status=False, connected_at=True)
    with LOCK:
        _complete(flow, {'success': True})
        _release_if_idle()
    return {'success': True, 'provider': provider}


def oauth_disconnect(provider: str) -> dict:
    token_store.set_token(provider, None)
    with LOCK:
        # weboss keeps them, so a late callback still connected the account (weboss gap 14).
        for state in [s for s, f in pending_oauth_flows.items() if f['provider'] == provider]:
            pending_oauth_flows.pop(state, None)
        _release_if_idle()
    return {'success': True}


# ---------------------------------------------------------------- xAI device code

def xai_device_start() -> dict:
    discovery = identity.get_xai_oauth_discovery()
    with transport.client(20) as http:
        response = http.post(discovery['deviceAuthorizationEndpoint'],
                             data={'client_id': config.XAI_OAUTH['clientId'], 'scope': config.XAI_OAUTH['scope']})
    try:
        data = response.json() if response.is_success else {}
    except ValueError:
        data = {}
    if not data.get('device_code'):
        raise OAuthError(f'xAI device start failed {response.status_code}: {sanitize(response.text, 500)}')
    state = identity.new_state(18)
    interval_ms = max(1500, int(float(data.get('interval') or 5) * 1000))
    expires_ms = max(60_000, int(float(data.get('expires_in') or 900) * 1000))
    now = config.now_ms()
    with LOCK:
        pending_xai_device_flows[state] = {'deviceCode': data['device_code'], 'tokenEndpoint': discovery['tokenEndpoint'],
                                           'createdAt': now, 'expiresAt': now + expires_ms, 'intervalMs': interval_ms, 'nextPollAt': 0}
    _ensure_maintenance()
    return {'ok': True, 'state': state, 'userCode': data.get('user_code') or '', 'verificationUri': data.get('verification_uri') or '',
            'verificationUriComplete': data.get('verification_uri_complete') or data.get('verification_uri') or '',
            'expiresInMs': expires_ms, 'intervalMs': interval_ms}


def xai_device_poll(state: str) -> dict:
    flow = pending_xai_device_flows.get(state)
    if not flow:
        return {'ok': True, 'status': 'not_found'}
    now = config.now_ms()
    if now >= flow['expiresAt']:
        pending_xai_device_flows.pop(state, None)
        return {'ok': True, 'status': 'expired', 'success': False, 'error': 'xAI connection code expired'}
    if flow['nextPollAt'] and now < flow['nextPollAt']:
        return {'ok': True, 'status': 'pending', 'retryAfterMs': flow['nextPollAt'] - now}
    flow['nextPollAt'] = now + flow['intervalMs']
    with transport.client(20) as http:
        response = http.post(flow['tokenEndpoint'], data={'grant_type': config.XAI_OAUTH['deviceGrantType'],
                                                          'client_id': config.XAI_OAUTH['clientId'], 'device_code': flow['deviceCode']})
    try:
        data = response.json()
    except ValueError:
        data = {}
    if not response.is_success:
        error = str((data or {}).get('error') or '').strip()
        if error == 'authorization_pending':
            return {'ok': True, 'status': 'pending', 'retryAfterMs': flow['intervalMs']}
        if error == 'slow_down':
            flow['intervalMs'] += 5000
            return {'ok': True, 'status': 'pending', 'retryAfterMs': flow['intervalMs']}
        if error in ('access_denied', 'authorization_denied'):
            pending_xai_device_flows.pop(state, None)
            return {'ok': True, 'status': 'denied', 'success': False, 'error': 'xAI connection was denied'}
        if error == 'expired_token':
            pending_xai_device_flows.pop(state, None)
            return {'ok': True, 'status': 'expired', 'success': False, 'error': 'xAI connection code expired'}
        return {'ok': True, 'status': 'failed', 'success': False,
                'error': f'xAI device poll failed {response.status_code}: {sanitize(response.text, 500) or error or "unknown error"}'}
    record = identity.normalize_xai_token_response(data, token_store.get_token('xai') or {}, 'device-code')
    token_store.set_token('xai', record)
    pending_xai_device_flows.pop(state, None)
    return {'ok': True, 'status': 'completed', 'success': True, 'accountId': record.get('accountId'),
            'accountEmail': record.get('accountEmail'), 'expiresAt': record.get('expiresAt')}


def xai_disconnect() -> dict:
    token_store.set_token('xai', None)
    with LOCK:
        pending_xai_device_flows.clear()
    return {'success': True}


# ---------------------------------------------------------------- Antigravity

def antigravity_start() -> dict:
    entry = config.ANTIGRAVITY_OAUTH
    state = identity.new_state(16)
    verifier, challenge = identity.generate_pkce()
    with LOCK:
        pending_antigravity_flows[state] = {'verifier': verifier, 'redirectUri': entry['redirectUri'],
                                            'createdAt': config.now_ms(), 'completed': False, 'result': None}
    _flow_started()
    return {'authUrl': f'{entry["authorizeUrl"]}?{urlencode(authorize_params("antigravity", entry, challenge, state))}', 'state': state}


def exchange_antigravity_code_and_persist(code: str, verifier: str, redirect_uri: str | None) -> dict:
    entry = config.ANTIGRAVITY_OAUTH
    with transport.client(30) as http:
        response = http.post(entry['tokenUrl'], data={
            'grant_type': 'authorization_code', 'client_id': entry['clientId'], 'client_secret': entry['clientSecret'],
            'code': code, 'code_verifier': verifier, 'redirect_uri': redirect_uri or entry['redirectUri']})
    if not response.is_success:
        raise OAuthError(f'Antigravity token exchange failed {response.status_code}: {sanitize(response.text, 1000)}', status=500)
    data = response.json()
    previous = token_store.get_token('antigravityImage') or {}
    access = data.get('access_token')
    refresh = data.get('refresh_token') or previous.get('refreshToken')
    if not access:
        raise OAuthError('Antigravity token exchange missing access_token', status=500)
    if not refresh:
        raise OAuthError('Antigravity exchange returned no refresh_token. Re-run the connect flow and approve OFFLINE access '
                         '(the consent screen must show all requested scopes).', status=500)
    pool = identity.discover_all_antigravity_projects(access)
    if not pool:
        raise OAuthError('Antigravity project discovery failed. Please reconnect.', status=500)
    record = {'accessToken': access, 'refreshToken': refresh,
              'expiresAt': config.now_ms() + int(float(data.get('expires_in') or 3600) * 1000),
              'projectId': pool[0], 'projectsPool': pool}
    token_store.set_token('antigravityImage', record)
    return record


def antigravity_poll(state: str) -> dict:
    flow = pending_antigravity_flows.get(state)
    if not flow:
        return {'status': 'not_found'}
    if flow['completed']:
        result = flow['result'] or {}
        return {'status': 'completed', 'success': bool(result.get('success')), 'error': result.get('error'),
                'projectId': result.get('projectId')}
    return {'status': 'pending'}


def antigravity_exchange(callback_input: str) -> dict:
    raw = str(callback_input or '').strip()
    if not raw:
        raise OAuthError('callbackInput is required')
    parsed = identity.parse_oauth_callback(raw, 'gemini')
    if parsed.get('error'):
        raise OAuthError(f'{parsed["error"]}: {parsed.get("errorDescription") or ""}'.strip())
    if not parsed.get('code') or not parsed.get('state'):
        raise OAuthError('Could not parse callback URL. Paste full URL with code and state.')
    flow = pending_antigravity_flows.get(parsed['state'])
    if not flow:
        raise OAuthError('OAuth flow expired or not found. Start connection again.')
    record = exchange_antigravity_code_and_persist(parsed['code'], flow['verifier'], flow['redirectUri'])
    with LOCK:
        _complete(flow, {'success': True, 'projectId': record['projectId']})
        _release_if_idle()
    return {'success': True, 'projectId': record['projectId'], 'expiresAt': record['expiresAt']}


def antigravity_disconnect() -> dict:
    token_store.set_token('antigravityImage', None)
    with LOCK:
        pending_antigravity_flows.clear()
        _release_if_idle()
    return {'success': True}


# ---------------------------------------------------------------- the 127.0.0.1:1455/auth/callback page

CALLBACK_SUCCESS_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Connected</title>
<style>*{margin:0;padding:0;box-sizing:border-box;}body{background:#0a0a0f;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh;}
.card{text-align:center;padding:3rem;}.check{width:64px;height:64px;margin:0 auto 1.5rem;border-radius:50%;background:#16a34a;display:flex;align-items:center;justify-content:center;color:#fff;font-size:32px;}
h1{font-size:1.25rem;margin-bottom:0.5rem;color:#fff;}p{color:#94a3b8;font-size:0.875rem;}</style></head>
<body><div class="card"><div class="check">&#10003;</div>
<h1>Connected Successfully</h1><p>You can close this window.</p></div>
<script>setTimeout(()=>window.close(),1500);</script></body></html>"""


def callback_error_html(message: str) -> str:
    # weboss interpolates the message unescaped (weboss gap 9).
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>Error</title>\n'
            '<style>*{margin:0;padding:0;box-sizing:border-box;}body{background:#0a0a0f;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;'
            'display:flex;align-items:center;justify-content:center;min-height:100vh;}\n.card{text-align:center;padding:3rem;max-width:480px;}'
            'h1{font-size:1.25rem;margin-bottom:0.5rem;color:#f87171;}p{color:#94a3b8;font-size:0.875rem;word-break:break-all;}</style></head>\n'
            f'<body><div class="card"><h1>Authentication Failed</h1><p>{html.escape(str(message))}</p></div></body></html>')


def handle_callback(query: str) -> tuple[int, str]:
    params = parse_qs(query)
    get = lambda key: (params.get(key) or [''])[0]  # noqa: E731
    code, state = get('code'), get('state')
    error = get('error') or get('error_description')
    if error:
        with LOCK:
            for flows in (pending_antigravity_flows, pending_oauth_flows):
                if state in flows:
                    _complete(flows[state], {'success': False, 'error': error})
            _release_if_idle()
        return 400, callback_error_html(error)
    if not code or not state:
        return 400, callback_error_html('Missing code or state parameter')
    antigravity_flow = pending_antigravity_flows.get(state)
    if antigravity_flow:
        if antigravity_flow['completed']:
            return 400, callback_error_html('Flow already completed.')
        try:
            record = exchange_antigravity_code_and_persist(code, antigravity_flow['verifier'], antigravity_flow['redirectUri'])
            result, answer = {'success': True, 'projectId': record['projectId']}, (200, CALLBACK_SUCCESS_HTML)
        except Exception as failure:  # noqa: BLE001 - the page and the poll show it
            message = str(failure) or 'Unknown error'
            result, answer = {'success': False, 'error': message}, (500, callback_error_html(message))
        with LOCK:
            _complete(antigravity_flow, result)
            _release_if_idle()
        return answer
    flow = pending_oauth_flows.get(state)
    if not flow:
        return 400, callback_error_html('Unknown OAuth state. Start the flow again.')
    if flow['completed']:
        return 400, callback_error_html('Flow already completed.')
    try:
        _exchange_code(flow['provider'], code, state, flow, paren_status=True, connected_at=False)
        result, answer = {'success': True}, (200, CALLBACK_SUCCESS_HTML)
    except Exception as failure:  # noqa: BLE001 - as weboss: any failure completes the flow, so the poll shows it at once
        message = sanitize(failure, 1000) or 'Unknown error'
        result, answer = {'success': False, 'error': message}, (500, callback_error_html(message))
    with LOCK:
        _complete(flow, result)
        _release_if_idle()
    return answer
