"""HTTP routes: /api/oauth/* as weboss (weboss_llm.md 4) and the Qwen /api/llm/* additions (design 7.4).

Errors answer {error, detail} with the same text: weboss pages read `error`, the app's api helper reads `detail`."""
from __future__ import annotations
import logging
import time
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse
from . import flows, refresh, registry, settings, token_store
from .api import LlmError, TextRequest, call_text_model
from .errors import OAuthError, sanitize

log = logging.getLogger(__name__)
router = APIRouter()
MASKED = 'set'


def fail(message, status: int = 400) -> JSONResponse:
    text = str(message) or 'Unknown error'
    return JSONResponse({'error': text, 'detail': text}, status_code=status)


def _oauth_error(failure: Exception, status: int = 500) -> JSONResponse:
    if isinstance(failure, OAuthError):
        return fail(failure, failure.status or status)
    log.warning('[OAUTH] %s', sanitize(failure, 300))
    return fail(sanitize(failure, 500), status)


# ---------------------------------------------------------------- PKCE: Gemini CLI, OpenAI, Claude

@router.post('/api/oauth/start')
def oauth_start(body: dict = Body(default={})):
    try:
        return flows.oauth_start(str(body.get('provider') or ''))
    except Exception as failure:  # noqa: BLE001
        return _oauth_error(failure)


@router.get('/api/oauth/poll/{state}')
def oauth_poll(state: str):
    return flows.oauth_poll(state)


@router.post('/api/oauth/exchange')
def oauth_exchange(body: dict = Body(default={})):
    try:
        return flows.oauth_exchange(str(body.get('provider') or ''), str(body.get('callbackInput') or '').strip())
    except Exception as failure:  # noqa: BLE001
        return _oauth_error(failure)


@router.post('/api/oauth/refresh')
def oauth_refresh(body: dict = Body(default={})):
    try:
        refresh.access(str(body.get('provider') or ''))
        return {'success': True}
    except Exception as failure:  # noqa: BLE001
        return fail(sanitize(failure, 500), 500)


@router.get('/api/oauth/export')
def oauth_export():
    return {'tokens': refresh.masked_tokens()}


@router.post('/api/oauth/import')
def oauth_import(body: dict = Body(default={})):
    incoming = body.get('tokens') if isinstance(body.get('tokens'), dict) else {}
    # An export carries "set" in place of every token; such a value is never written over a real one.
    cleaned = {}
    for key, record in incoming.items():
        if isinstance(record, dict):
            record = {k: v for k, v in record.items() if not (k in ('accessToken', 'refreshToken', 'idToken') and v == MASKED)}
            if record.get('accessToken') or (token_store.get_token(key) or {}).get('accessToken'):
                cleaned[key] = record
    with token_store.LOCK:
        token_store.write_tokens(refresh.merge_imported_tokens(token_store.read_tokens(), cleaned))
    return {'success': True}


@router.post('/api/oauth/disconnect')
def oauth_disconnect(body: dict = Body(default={})):
    return flows.oauth_disconnect(str(body.get('provider') or ''))


@router.get('/api/oauth/status')
@router.get('/api/oauth-status')
def oauth_status():
    try:
        return refresh.build_oauth_status()
    except Exception as failure:  # noqa: BLE001 - weboss answers {} with 200
        log.warning('[OAUTH-STATUS] %s', sanitize(failure, 300))
        return {}


# ---------------------------------------------------------------- xAI device code

@router.post('/api/oauth/xai/device/start')
def xai_device_start(body: dict = Body(default={})):
    try:
        return flows.xai_device_start()
    except Exception as failure:  # noqa: BLE001
        # weboss answers 502; the app's api helper reads 502 as "the app is offline", so this is a 400.
        return fail(sanitize(failure, 500), 400)


@router.get('/api/oauth/xai/device/poll/{state}')
def xai_device_poll(state: str):
    try:
        return flows.xai_device_poll(state)
    except Exception as failure:  # noqa: BLE001
        # weboss answers 500 and its page still reads the body, so the flow stops with the error at once. The app's api
        # helper throws on a 500 and the flow would keep polling until its timeout, so the same body comes with a 200.
        text = sanitize(failure, 500) or 'Unknown error'
        return {'ok': False, 'status': 'failed', 'success': False, 'error': text}


@router.get('/api/oauth/xai/status')
def xai_status():
    try:
        return refresh.build_oauth_status().get('xai') or {}
    except Exception as failure:  # noqa: BLE001
        log.warning('[OAUTH-STATUS] %s', sanitize(failure, 300))
        return {}


@router.post('/api/oauth/xai/refresh')
def xai_refresh():
    try:
        refresh.refresh_if_needed('xai')
        return {'success': True}
    except Exception as failure:  # noqa: BLE001
        return fail(sanitize(failure, 500), 400)


@router.post('/api/oauth/xai/disconnect')
def xai_disconnect():
    return flows.xai_disconnect()


# ---------------------------------------------------------------- Antigravity

@router.post('/api/oauth/antigravity/start')
def antigravity_start():
    try:
        return flows.antigravity_start()
    except Exception as failure:  # noqa: BLE001
        return _oauth_error(failure)


@router.get('/api/oauth/antigravity/poll/{state}')
def antigravity_poll(state: str):
    return flows.antigravity_poll(state)


@router.post('/api/oauth/antigravity/exchange')
def antigravity_exchange(body: dict = Body(default={})):
    try:
        return flows.antigravity_exchange(str(body.get('callbackInput') or '').strip())
    except Exception as failure:  # noqa: BLE001 - input problems are 400, a failed exchange or discovery 500
        return _oauth_error(failure)


@router.post('/api/oauth/antigravity/refresh')
def antigravity_refresh():
    try:
        record = refresh.refresh_antigravity_if_needed()
        return {'success': True, 'projectId': record.get('projectId'), 'expiresAt': record.get('expiresAt')}
    except Exception as failure:  # noqa: BLE001
        return fail(sanitize(failure, 500), 500)


@router.post('/api/oauth/antigravity/disconnect')
def antigravity_disconnect():
    return flows.antigravity_disconnect()


@router.get('/api/oauth/antigravity/status')
def antigravity_status():
    return refresh.antigravity_status()


# ---------------------------------------------------------------- Qwen: the saved selection, keys, models, a test call

@router.get('/api/llm/settings')
def llm_settings():
    return settings.public()


@router.put('/api/llm/settings')
def save_llm_settings(body: dict = Body(default={})):
    settings.save({k: v for k, v in body.items() if k != 'keys'})
    return settings.public()


@router.put('/api/llm/keys')
def save_llm_key(body: dict = Body(default={})):
    provider = str(body.get('provider') or '')
    if provider not in token_store.KEY_PROVIDERS:
        return fail(f'Unknown provider {provider}')
    token_store.save_key(provider, str(body.get('key') or ''))
    return settings.public()


@router.get('/api/llm/models')
def llm_models(provider: str = 'gemini', authMode: str = 'oauth'):  # noqa: N803 - the weboss query name
    if provider not in registry.PROVIDERS:
        return fail(f'Unknown provider {provider}')
    return registry.models_for(provider, authMode)


@router.post('/api/llm/test')
def llm_test(body: dict = Body(default={})):
    started = time.monotonic()
    request = TextRequest(system='You answer in one short line.', user='Reply with the word OK.', json_mode=False,
                          provider=body.get('provider') or None, model=body.get('model') or None,
                          auth_mode=body.get('authMode') or None, max_output_tokens=1024, purpose='llm-test', timeout_s=120)
    try:
        result = call_text_model(request)
    except LlmError as failure:
        return fail(failure, 400)
    return {'ok': bool(result.text.strip()), 'text': result.text.strip()[:500], 'model': result.model,
            'wireModel': result.wire_model, 'ms': int((time.monotonic() - started) * 1000)}
