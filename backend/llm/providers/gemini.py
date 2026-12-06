"""Gemini through the Gemini CLI OAuth (Code Assist) and through an API key (weboss_llm.md 9.1 and 9.7)."""
from __future__ import annotations
import logging
import httpx
from .. import config, refresh, token_store, transport
from ..api import LlmError
from ..errors import OAuthError, is_no_license_text, sanitize
from .common import Call, Result, check_refusal, error, from_oauth, gemini_user_parts, read_gemini_stream, read_text, timeout

log = logging.getLogger(__name__)

ALIASES = {
    'gemini-3-8-flash': 'gemini-3.8-flash', 'gemini-3.8-flash-tiered': 'gemini-3.8-flash',
    'gemini-3-7-flash': 'gemini-3.7-flash', 'gemini-3.7-flash-tiered': 'gemini-3.7-flash',
    'gemini-3-6-flash': 'gemini-3.6-flash', 'gemini-3.6-flash-tiered': 'gemini-3.6-flash',
    'gemini-3.5-flash-high': 'gemini-3.5-flash', 'gemini-3.5-flash-preview': 'gemini-3.5-flash',
    'gemini-3-5-flash': 'gemini-3.5-flash', 'gemini-3-5-flash-high': 'gemini-3.5-flash',
    'gemini-3-5-flash-preview': 'gemini-3.5-flash', 'gemini-3-5-flash-medium': 'gemini-3.5-flash-medium',
    'gemini-3-5-flash-low': 'gemini-3.5-flash-low',
    'gemini-3.1-flash-lite-preview': 'gemini-3.1-flash-lite', 'gemini-3-pro-preview': 'gemini-3.1-pro-preview',
}

GEMINI_TEXT_FALLBACKS = {
    'gemini-4-carbon': ['gemini-4-argon', 'gemini-3.8-flash', 'gemini-3-flash-preview'],
    'gemini-4-hydrogen': ['gemini-4-carbon', 'gemini-4-argon', 'gemini-3.8-flash', 'gemini-3-flash-preview'],
    'gemini-4-argon': ['gemini-3.8-flash', 'gemini-3-flash-preview'],
    'gemini-3.8-flash': ['gemini-3-flash-preview', 'gemini-3.7-flash', 'gemini-3.6-flash'],
    'gemini-3.7-flash': ['gemini-3.8-flash', 'gemini-3.6-flash'],
    'gemini-3.6-flash': ['gemini-3.8-flash', 'gemini-3.7-flash'],
    'gemini-3.5-flash': ['gemini-3-flash-preview', 'gemini-3.1-pro-preview'],
    'gemini-3.1-pro-preview': ['gemini-3.5-flash', 'gemini-3-flash-preview'],
    'gemini-3.1-flash-lite': ['gemini-3.5-flash', 'gemini-3-flash-preview'],
    'gemini-3-flash-preview': ['gemini-3.8-flash', 'gemini-3.5-flash', 'gemini-3.1-pro-preview'],
    'gemini-2.5-flash': ['gemini-2.5-pro'],
    'gemini-2.5-pro': ['gemini-2.5-flash'],
}

CCA_URL = 'https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse'
NO_LICENSE_MEMORY_MS = 60 * 60_000
_no_license: dict[str, int] = {}     # refresh token -> until (ms)


def normalize_model_id(model: str) -> str:
    raw = str(model or '').strip()
    return ALIASES.get(raw, raw)


def chain_for(model: str) -> list[str]:
    primary = normalize_model_id(model)
    chain = [primary] + [normalize_model_id(m) for m in GEMINI_TEXT_FALLBACKS.get(primary, [])]
    return [m for i, m in enumerate(chain) if m and m not in chain[:i]]


def must_stop(failure: Exception) -> bool:
    """weboss textChainMustStop: no other model can change these answers."""
    code = getattr(failure, 'code', None)
    return code in ('OAUTH_RECONNECT_REQUIRED', 'CONTENT_REFUSED', 'NOT_CONNECTED') or is_no_license_text(str(failure))


def build_request(call: Call) -> dict:
    generation = {}
    if call.temperature is not None:
        generation['temperature'] = call.temperature
    generation['maxOutputTokens'] = call.max_tokens
    if call.params.get('thinkingConfig'):
        generation['thinkingConfig'] = dict(call.params['thinkingConfig'])
    if call.json_mode:
        generation['responseMimeType'] = 'application/json'
    return {'systemInstruction': {'parts': [{'text': call.system or ''}]},
            'contents': [{'role': 'user', 'parts': gemini_user_parts(call)}],
            'generationConfig': generation}


def _cca_once(call: Call, model: str) -> Result:
    try:
        tokens = refresh.refresh_if_needed('gemini')
    except OAuthError as failure:
        raise from_oauth(failure, 'gemini') from failure
    project = tokens.get('geminiProjectId')
    if not project:
        raise error('PROVIDER_ERROR', 'Missing Gemini project id. Reconnect OAuth.', 'gemini')
    refresh_token = tokens.get('refreshToken') or ''
    if _no_license.get(refresh_token, 0) > config.now_ms():
        raise error('PROVIDER_ERROR', 'Gemini OAuth error 403: You do not have a valid license of this product.', 'gemini', 403)
    body = {'project': project, 'model': model, 'request': build_request(call), 'userAgent': 'dream-browser-server',
            'requestId': f'req-{config.now_ms()}'}
    refreshed = False
    while True:
        headers = {'Authorization': f'Bearer {tokens["accessToken"]}', 'Content-Type': 'application/json',
                   'Accept': 'text/event-stream'}
        with transport.client(timeout(call.timeout_s)) as http, http.stream('POST', CCA_URL, json=body, headers=headers) as response:
            if response.is_success:
                text, usage = read_gemini_stream(response)
                break
            status, detail = response.status_code, read_text(response)
        # Force refresh and retry once on 401, a second 401 marks reconnect: weboss has no retry on this path
        # (weboss gap 4, deviation 7), so it follows the Codex path.
        if status == 401:
            if refreshed:
                raise from_oauth(refresh.mark_reconnect_required('gemini'), 'gemini')
            refreshed = True
            try:
                tokens = refresh.refresh_if_needed('gemini', force=True)
            except OAuthError as failure:
                raise from_oauth(failure, 'gemini') from failure
            continue
        if is_no_license_text(detail):
            _no_license[refresh_token] = config.now_ms() + NO_LICENSE_MEMORY_MS
        raise error('PROVIDER_ERROR', sanitize(detail, 1000) or f'Gemini OAuth error {status}', 'gemini', status)
    check_refusal(text, usage.get('finishReason'), 'gemini')
    return Result(text=text, model=model, usage=usage)


def call_cca(call: Call) -> Result:
    chain = chain_for(call.model)
    attempts = []
    for index, model in enumerate(chain):
        try:
            result = _cca_once(call, model)
            attempts.append({'model': model, 'ok': True})
            result.attempts = attempts
            return result
        except (LlmError, httpx.HTTPError, RuntimeError, ValueError) as failure:
            failure = wrap(failure, 'gemini')
            attempts.append({'model': model, 'ok': False, 'error': sanitize(failure, 300)})
            if index >= len(chain) - 1 or must_stop(failure):
                failure.attempts = attempts
                raise failure
            log.warning('[GEMINI-OAUTH] Text helper falling back %s -> %s: %s', model, chain[index + 1], sanitize(failure, 240))
    raise error('PROVIDER_ERROR', 'Gemini OAuth fallback chain failed', 'gemini')


def call_apikey(call: Call) -> Result:
    key = token_store.api_key('gemini')
    if not key:
        raise error('NOT_CONNECTED', 'No API key available for gemini', 'gemini')
    chain = chain_for(call.model)
    attempts = []
    for index, model in enumerate(chain):
        try:
            url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent'
            with transport.client(timeout(call.timeout_s)) as http, http.stream(
                    'POST', url, params={'alt': 'sse', 'key': key}, json=build_request(call),
                    headers={'Content-Type': 'application/json'}) as response:
                if not response.is_success:
                    status, detail = response.status_code, read_text(response)
                    raise error('PROVIDER_ERROR', sanitize(detail, 1000) or f'Gemini error {status}', 'gemini', status)
                text, usage = read_gemini_stream(response)
            check_refusal(text, usage.get('finishReason'), 'gemini')
            attempts.append({'model': model, 'ok': True})
            return Result(text=text, model=model, usage=usage, attempts=attempts)
        except (LlmError, httpx.HTTPError, RuntimeError, ValueError) as failure:
            failure = wrap(failure, 'gemini')
            attempts.append({'model': model, 'ok': False, 'error': sanitize(failure, 300)})
            if index >= len(chain) - 1 or failure.code == 'CONTENT_REFUSED':
                failure.attempts = attempts
                raise failure
            log.warning('[GEMINI-APIKEY] Text helper falling back %s -> %s: %s', model, chain[index + 1], sanitize(failure, 240))
    raise error('PROVIDER_ERROR', 'Gemini API key fallback chain failed', 'gemini')


def wrap(failure: Exception, provider: str) -> LlmError:
    if isinstance(failure, LlmError):
        return failure
    if isinstance(failure, httpx.TimeoutException):
        return error('TIMEOUT', f'The {provider} model did not answer in time.', provider)
    return error('PROVIDER_ERROR', sanitize(failure, 1000) or type(failure).__name__, provider)
