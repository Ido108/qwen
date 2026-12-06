"""Token refresh with one refresh at a time per provider, reconnect marking and the status object
(weboss refreshIfNeeded 29186, refreshAntigravityIfNeeded 28817, markOAuthReconnectRequired 29164, buildOauthStatus 29379)."""
from __future__ import annotations
import json
import logging
import threading
from concurrent.futures import Future
from typing import Callable
import httpx
from . import config, identity, token_store, transport
from .errors import (OAuthError, connection_expired_error, connection_expired_message, connection_missing_error,
                     is_dead_refresh_token_response, sanitize)

log = logging.getLogger(__name__)
PROVIDERS = ('openai', 'anthropic', 'gemini', 'xai')

_lock = threading.Lock()
_in_flight: dict[str, Future] = {}


def store_key(provider: str) -> str:
    return 'antigravityImage' if provider == 'antigravity' else provider


def _coalesce(provider: str, work: Callable[[], dict]) -> dict:
    """A second caller waits for the refresh already running and gets its result (Codex rotates refresh tokens, so a
    parallel second refresh would kill the connection with refresh_token_reused)."""
    with _lock:
        future = _in_flight.get(provider)
        owner = future is None
        if owner:
            future = Future()
            _in_flight[provider] = future
    if not owner:
        log.info('[OAUTH] Coalescing concurrent %s refresh', provider)
        return future.result()
    try:
        result = work()
        future.set_result(result)
        return result
    except BaseException as error:
        future.set_exception(error)
        raise
    finally:
        with _lock:
            _in_flight.pop(provider, None)


def mark_reconnect_required(provider: str) -> OAuthError:
    """Flags the stored record and RETURNS the expired error (callers raise it)."""
    key = store_key(provider)
    with token_store.LOCK:
        record = token_store.get_token(key)
        if record:
            token_store.set_token(key, {**record, 'reconnectRequired': True, 'endedAt': config.now_ms()})
            if record.get('connectedAt'):
                hours = (config.now_ms() - record['connectedAt']) / 3600_000
                log.warning('[OAUTH] %s ended the sign-in %.1f h after it was made', provider, hours)
    return connection_expired_error(provider)


def _adoptable(fresh: dict, token: dict) -> bool:
    """Another path already refreshed: the stored token is not the one this caller read and is valid for 60 s more.
    (weboss tests the access token only when forced, so a due token still 1-5 minutes from expiry was taken as
    refreshed and the refresh waited for the last minute.)"""
    return bool(fresh.get('accessToken') and fresh.get('expiresAt') and config.now_ms() < fresh['expiresAt'] - 60_000
                and fresh['accessToken'] != token.get('accessToken'))


def _post_token(url: str, payload: dict, use_json: bool, provider: str) -> httpx.Response:
    try:
        with transport.client(config.REFRESH_TIMEOUT_S) as http:
            return http.post(url, json=payload) if use_json else http.post(url, data=payload)
    except httpx.HTTPError as error:
        reason = type(error).__name__ if not str(error) else str(error)
        raise OAuthError(f'{provider} token endpoint did not answer: {reason}', status=502, provider=provider) from error


def refresh_if_needed(provider: str, force: bool = False) -> dict:
    config_entry = config.OAUTH_PROVIDERS.get(provider)
    if not config_entry:
        raise OAuthError(f'Unsupported provider {provider}')
    token = token_store.get_token(provider) or {}
    if not token.get('accessToken'):
        raise connection_missing_error(provider)
    if token.get('reconnectRequired'):
        raise connection_expired_error(provider)
    if not force and (not token.get('expiresAt') or config.now_ms() < token['expiresAt'] - config.REFRESH_BUFFER_MS):
        return token
    if not token.get('refreshToken'):
        if force:
            raise mark_reconnect_required(provider)
        raise connection_expired_error(provider)

    def work() -> dict:
        fresh = token_store.get_token(provider) or {}
        if _adoptable(fresh, token):
            return fresh
        current = {**token, 'refreshToken': fresh.get('refreshToken') or token['refreshToken']}
        url = config_entry['tokenUrl']
        if provider == 'xai':
            url = identity.get_xai_oauth_discovery()['tokenEndpoint']
        payload = {'grant_type': 'refresh_token', 'client_id': config_entry['clientId'], 'refresh_token': current['refreshToken']}
        if config_entry.get('clientSecret'):
            payload['client_secret'] = config_entry['clientSecret']
        response = _post_token(url, payload, config_entry['useJson'], provider)
        if not response.is_success:
            if is_dead_refresh_token_response(response.status_code, response.text):
                again = token_store.get_token(provider) or {}
                if _adoptable(again, token):
                    return again
                raise mark_reconnect_required(provider)
            raise OAuthError(f'{provider} refresh failed {response.status_code}: {sanitize(response.text, 500)}',
                             status=502, provider=provider)
        data = response.json()
        if provider == 'xai':
            current = identity.normalize_xai_token_response(data, current, 'refresh')
        else:
            current['accessToken'] = data['access_token']
            current['expiresAt'] = config.now_ms() + int(float(data.get('expires_in') or 3600) * 1000) - config.REFRESH_BUFFER_MS
            if data.get('refresh_token'):
                current['refreshToken'] = data['refresh_token']
        if provider == 'openai':
            current['openAiAccountId'] = identity.extract_openai_account_id(current['accessToken']) or current.get('openAiAccountId')
        elif provider == 'gemini' and not current.get('geminiProjectId'):
            current['geminiProjectId'] = identity.discover_gemini_project(current['accessToken'])
        token_store.set_token(provider, current)
        return current

    return _coalesce(provider, work)


def refresh_antigravity_if_needed(force: bool = False) -> dict:
    token = token_store.get_token('antigravityImage') or {}
    if not token.get('accessToken'):
        raise connection_missing_error('antigravity')
    if token.get('reconnectRequired'):
        raise connection_expired_error('antigravity')
    if not force and (not token.get('expiresAt') or config.now_ms() < token['expiresAt'] - config.REFRESH_BUFFER_MS):
        return token
    if not token.get('refreshToken'):
        raise connection_expired_error('antigravity')

    def work() -> dict:
        # weboss has no lock and no re-read here; the port uses the same rules as the other providers (weboss gap 5).
        fresh = token_store.get_token('antigravityImage') or {}
        if _adoptable(fresh, token):
            return fresh
        current = {**token, 'refreshToken': fresh.get('refreshToken') or token['refreshToken']}
        response = _post_token(config.ANTIGRAVITY_OAUTH['tokenUrl'], {
            'grant_type': 'refresh_token', 'client_id': config.ANTIGRAVITY_OAUTH['clientId'],
            'client_secret': config.ANTIGRAVITY_OAUTH['clientSecret'], 'refresh_token': current['refreshToken']},
            False, 'antigravity')
        if not response.is_success:
            if is_dead_refresh_token_response(response.status_code, response.text):
                raise mark_reconnect_required('antigravity')
            try:
                parsed = response.json()
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and (parsed.get('error_description') or parsed.get('error_uri')):
                detail = f'{parsed.get("error", "")}: {parsed.get("error_description") or parsed.get("error_uri")}'
            else:
                detail = sanitize(response.text, 200)
            raise OAuthError(f'Antigravity refresh failed ({response.status_code}) {detail}', status=502, provider='antigravity')
        data = response.json()
        current['accessToken'] = data['access_token']
        current['expiresAt'] = config.now_ms() + int(float(data.get('expires_in') or 3600) * 1000)
        if data.get('refresh_token'):
            current['refreshToken'] = data['refresh_token']
        pool = identity.discover_all_antigravity_projects(current['accessToken'])
        current['projectsPool'] = pool
        current['projectId'] = (pool[0] if pool else None) or current.get('projectId')
        if not current['projectId']:
            raise OAuthError('Antigravity project discovery failed after token refresh.', status=502, provider='antigravity')
        token_store.set_token('antigravityImage', current)
        return current

    return _coalesce('antigravity', work)


def access(provider: str, force: bool = False) -> dict:
    return refresh_antigravity_if_needed(force) if provider == 'antigravity' else refresh_if_needed(provider, force)


def _due(token: dict | None) -> bool:
    return bool(token and token.get('accessToken') and token.get('refreshToken') and not token.get('reconnectRequired')
                and token.get('expiresAt') and config.now_ms() >= token['expiresAt'] - config.REFRESH_BUFFER_MS)


def build_oauth_status() -> dict:
    tokens = token_store.read_tokens()
    errors: dict[str, str] = {}
    for provider in PROVIDERS:
        if _due(tokens.get(provider)):
            try:
                refresh_if_needed(provider)
            except Exception as error:  # noqa: BLE001 - the status shows the failure
                errors[provider] = str(error)[:300]
                log.warning('[OAUTH-STATUS] %s refresh failed while building status: %s', provider, error)
            tokens = token_store.read_tokens()
    if _due(tokens.get('antigravityImage')):
        try:
            refresh_antigravity_if_needed()
        except Exception as error:  # noqa: BLE001
            errors['antigravity'] = str(error)[:300]
            log.warning('[OAUTH-STATUS] antigravity refresh failed while building status: %s', error)
        tokens = token_store.read_tokens()

    def provider_status(provider: str, token: dict | None, **extra) -> dict:
        token = token or {}
        has_token = bool(token.get('accessToken'))
        expires_at = token.get('expiresAt') or None
        expired = bool(has_token and expires_at and config.now_ms() >= expires_at - config.REFRESH_BUFFER_MS)
        has_refresh = bool(token.get('refreshToken'))
        reconnect = has_token and (bool(token.get('reconnectRequired')) or (expired and not has_refresh))
        connected = has_token and not reconnect
        refresh_error = errors.get(provider)
        usable = connected and not refresh_error
        return {'connected': connected, 'usable': usable, 'expired': expired, 'expiresAt': expires_at,
                'hasRefreshToken': has_refresh, 'reconnectRequired': reconnect,
                'lastValidationError': (refresh_error or connection_expired_message(provider)) if has_token and not usable else None,
                'authMode': 'oauth' if connected else 'apikey', **extra}

    return {
        'antigravity': provider_status('antigravity', tokens.get('antigravityImage')),
        'openai': provider_status('openai', tokens.get('openai')),
        'anthropic': provider_status('anthropic', tokens.get('anthropic')),
        'gemini': provider_status('gemini', tokens.get('gemini'), geminiProjectId=(tokens.get('gemini') or {}).get('geminiProjectId')),
        'xai': provider_status('xai', tokens.get('xai'), accountId=(tokens.get('xai') or {}).get('accountId'),
                               accountEmail=(tokens.get('xai') or {}).get('accountEmail')),
    }


def antigravity_status() -> dict:
    """GET /api/oauth/antigravity/status without the agy probe."""
    token = token_store.get_token('antigravityImage') or {}
    if not token.get('accessToken'):
        return {'connected': False, 'source': 'none'}
    refresh_error = None
    reconnect = bool(token.get('reconnectRequired'))
    due = not token.get('expiresAt') or config.now_ms() >= token['expiresAt'] - config.REFRESH_BUFFER_MS
    if due and token.get('refreshToken') and not reconnect:
        try:
            token = refresh_antigravity_if_needed()
        except Exception as error:  # noqa: BLE001
            refresh_error = sanitize(error, 240)
            reconnect = getattr(error, 'code', None) == 'OAUTH_RECONNECT_REQUIRED'
    if reconnect:
        return {'connected': False, 'reconnectRequired': True, 'source': 'none'}
    return {'connected': True, 'expired': not token.get('expiresAt') or config.now_ms() >= token['expiresAt'] - 60_000,
            'refreshable': bool(token.get('refreshToken')), 'refreshError': refresh_error, 'projectId': token.get('projectId'),
            'expiresAt': token.get('expiresAt'), 'source': 'browser'}


def merge_imported_tokens(existing: dict, incoming: dict) -> dict:
    """weboss mergeImportedOAuthTokens: an older copy never rolls the store back; keys not sent are kept."""
    merged = dict(existing or {})
    for provider, token in (incoming or {}).items():
        if not isinstance(token, dict) or provider not in token_store.TOKEN_KEYS:
            continue
        current = merged.get(provider)
        if not (isinstance(current, dict) and current.get('accessToken')):
            merged[provider] = token
        elif (token.get('expiresAt') or 0) > (current.get('expiresAt') or 0):
            merged[provider] = {**current, **token, 'refreshToken': token.get('refreshToken') or current.get('refreshToken')}
        else:
            merged[provider] = {**token, **current, 'refreshToken': current.get('refreshToken') or token.get('refreshToken')}
    return merged


def masked_tokens() -> dict:
    """GET /api/oauth/export: the store with accessToken and refreshToken replaced by "set" (deviation 1)."""
    out = {}
    for key, record in token_store.read_tokens().items():
        if isinstance(record, dict):
            out[key] = {k: ('set' if k in ('accessToken', 'refreshToken', 'idToken') and v else v) for k, v in record.items()}
    return json.loads(json.dumps(out))
