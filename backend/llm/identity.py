"""PKCE, callback parsing, JWT identity and Google project discovery (weboss server.js 28498-29097)."""
from __future__ import annotations
import base64
import hashlib
import json
import re
import secrets
import threading
from urllib.parse import parse_qs, urlparse
import httpx
from . import config, transport
from .errors import OAuthError


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip('=')


def generate_pkce() -> tuple[str, str]:
    """(verifier, challenge): verifier = base64url(32 random bytes), challenge = base64url(sha256(verifier))."""
    verifier = b64url(secrets.token_bytes(32))
    return verifier, b64url(hashlib.sha256(verifier.encode()).digest())


def new_state(nbytes: int = 16) -> str:
    return secrets.token_hex(nbytes)


def parse_oauth_callback(value: str, provider: str) -> dict:
    text = str(value or '').strip()
    if text.startswith(('http://', 'https://')):
        query = parse_qs(urlparse(text).query)
        get = lambda key: (query.get(key) or [''])[0]  # noqa: E731
        return {'code': get('code'), 'state': get('state'), 'error': get('error'), 'errorDescription': get('error_description')}
    if provider == 'anthropic' and '#' in text:
        code, state = text.split('#', 1)
        return {'code': code, 'state': state, 'error': '', 'errorDescription': ''}
    return {'code': text, 'state': '', 'error': '', 'errorDescription': ''}


def decode_jwt_payload(token) -> dict | None:
    try:
        part = str(token or '').split('.')[1]
        value = json.loads(base64.urlsafe_b64decode(part + '=' * (-len(part) % 4)))
        return value if isinstance(value, dict) else None
    except (IndexError, ValueError):
        return None


def extract_openai_account_id(token) -> str:
    claim = (decode_jwt_payload(token) or {}).get('https://api.openai.com/auth') or {}
    return str(claim.get('chatgpt_account_id') or claim.get('organization_id') or '') if isinstance(claim, dict) else ''


def sanitize_codex_session_id(value) -> str:
    raw = str(value or '').strip()
    clean = re.sub(r'[^a-zA-Z0-9._:-]', '_', raw)
    if len(clean) > 120:
        return 'codex_' + hashlib.sha256(raw.encode()).hexdigest()[:32]
    return clean


def normalize_xai_token_response(data: dict, current: dict | None = None, auth_flow: str = 'device-code') -> dict:
    current = dict(current or {})
    access = str(data.get('access_token') or '').strip()
    if not access:
        raise OAuthError('xAI token response missing access token')
    claims = decode_jwt_payload(data.get('id_token')) or decode_jwt_payload(access) or {}
    record = {**current,
              'accessToken': access,
              'refreshToken': data.get('refresh_token') or current.get('refreshToken'),
              'idToken': data.get('id_token') or current.get('idToken'),
              'expiresAt': config.now_ms() + int(float(data.get('expires_in') or 3600) * 1000) - config.REFRESH_BUFFER_MS,
              'accountId': claims.get('sub') or current.get('accountId'),
              'accountEmail': claims.get('email') or current.get('accountEmail'),
              'authFlow': auth_flow,
              'scope': data.get('scope') or current.get('scope') or config.XAI_OAUTH['scope'],
              'updatedAt': config.now_ms()}
    record.pop('reconnectRequired', None)
    record.pop('endedAt', None)
    return record


_xai_discovery: dict | None = None
_xai_lock = threading.Lock()


def get_xai_oauth_discovery() -> dict:
    """GET the xAI OpenID configuration, cached one hour; writes the endpoints back into OAUTH_PROVIDERS.xai."""
    global _xai_discovery
    with _xai_lock:
        if _xai_discovery and config.now_ms() - _xai_discovery['fetchedAt'] < 3600_000:
            return _xai_discovery
        with transport.client(20) as http:
            response = http.get(config.XAI_OAUTH['discoveryUrl'])
        if not response.is_success:
            raise OAuthError(f'xAI OAuth discovery failed {response.status_code}: {response.text}', status=400)
        data = response.json()
        _xai_discovery = {
            'fetchedAt': config.now_ms(),
            'deviceAuthorizationEndpoint': data.get('device_authorization_endpoint') or f'{config.XAI_OAUTH["issuer"]}/oauth2/device_authorization',
            'tokenEndpoint': data.get('token_endpoint') or config.OAUTH_PROVIDERS['xai']['tokenUrl'],
            'authorizationEndpoint': data.get('authorization_endpoint') or config.OAUTH_PROVIDERS['xai']['authorizeUrl'],
        }
        config.OAUTH_PROVIDERS['xai']['tokenUrl'] = _xai_discovery['tokenEndpoint']
        config.OAUTH_PROVIDERS['xai']['authorizeUrl'] = _xai_discovery['authorizationEndpoint']
        return _xai_discovery


def _project_of(data) -> str | None:
    project = (data or {}).get('cloudaicompanionProject') if isinstance(data, dict) else None
    if isinstance(project, dict) and project.get('id'):
        return project['id']
    if isinstance(project, str) and project:
        return project
    return None


def discover_gemini_project(access: str) -> str | None:
    for endpoint in ('https://daily-cloudcode-pa.sandbox.googleapis.com', 'https://cloudcode-pa.googleapis.com'):
        try:
            with transport.client(30) as http:
                response = http.post(f'{endpoint}/v1internal:loadCodeAssist',
                                     headers={'Authorization': f'Bearer {access}', 'Content-Type': 'application/json'},
                                     json={'metadata': {'ideType': 'IDE_UNSPECIFIED', 'platform': 'PLATFORM_UNSPECIFIED',
                                                        'pluginType': 'GEMINI'}})
        except httpx.HTTPError:
            continue
        if response.is_success:
            project = _project_of(response.json())
            if project:
                return project
    return None


def discover_antigravity_project(access: str) -> str | None:
    for endpoint in config.ANTIGRAVITY_OAUTH['discoveryEndpoints']:
        try:
            with transport.client(30) as http:
                response = http.post(f'{endpoint}/v1internal:loadCodeAssist', headers={
                    'Authorization': f'Bearer {access}', 'Content-Type': 'application/json',
                    'User-Agent': config.ANTIGRAVITY_OAUTH['userAgent'], 'X-Goog-Api-Client': 'gl-node/22.21.1'},
                    json={'metadata': {'ide_type': 'ANTIGRAVITY', 'ide_version': '1.19.6', 'ide_name': 'antigravity'}})
        except httpx.HTTPError:
            continue
        if response.is_success:
            project = _project_of(response.json())
            if project:
                return project
    return None


def discover_all_antigravity_projects(access: str) -> list[str]:
    pool: list[str] = []
    try:
        with transport.client(30) as http:
            response = http.get('https://cloudresourcemanager.googleapis.com/v1/projects',
                                headers={'Authorization': f'Bearer {access}', 'Content-Type': 'application/json'})
        if response.is_success:
            for project in response.json().get('projects') or []:
                if project.get('projectId') and project.get('lifecycleState') == 'ACTIVE':
                    pool.append(project['projectId'])
    except (httpx.HTTPError, ValueError):
        pass
    primary = discover_antigravity_project(access)
    if primary:
        if primary in pool:
            pool.remove(primary)
        pool.insert(0, primary)
    return [p for p in pool if p]
