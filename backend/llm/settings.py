"""The saved model selection (weboss kept it in the browser; Qwen keeps it on the server): AUTH_DIR/llm_settings.json.
No secret is stored here; keys live in llm_keys.dpapi."""
from __future__ import annotations
import json
import os
import threading
from pathlib import Path
from .. import secure_store
from . import registry, token_store

_lock = threading.Lock()
AUTH_MODES = ('oauth', 'apiKey')
# A saved mode that is not offered any more moves to the provider's own sign-in (gemini) or its API key.
_RETIRED_MODES = {'antigravity': {'gemini': 'oauth', 'anthropic': 'apiKey'}}


def _path() -> Path:
    return Path(secure_store.AUTH_DIR) / 'llm_settings.json'


def defaults() -> dict:
    return {'provider': registry.DEFAULT_PROVIDER, 'model': registry.DEFAULT_MODEL,
            'authModes': dict(registry.DEFAULT_AUTH_MODES), 'reasoning': None,
            'maxOutputTokens': registry.DEFAULT_MODEL_PARAMS['maxOutputTokens'], 'allowApiKeyFallback': False,
            'lastTextModels': {}}


def _clean(raw: dict) -> dict:
    value = defaults()
    if raw.get('provider') in registry.PROVIDERS:
        value['provider'] = raw['provider']
    for provider, mode in (raw.get('authModes') or {}).items():
        mode = _RETIRED_MODES[mode].get(provider, 'apiKey') if mode in _RETIRED_MODES else mode
        if provider in registry.PROVIDERS and mode in AUTH_MODES:
            value['authModes'][provider] = mode
    if isinstance(raw.get('model'), str) and raw['model'].strip():
        value['model'] = raw['model'].strip()
    if isinstance(raw.get('reasoning'), str) and raw['reasoning']:
        value['reasoning'] = raw['reasoning']
    try:
        value['maxOutputTokens'] = max(1024, int(raw.get('maxOutputTokens') or value['maxOutputTokens']))
    except (TypeError, ValueError):
        pass
    value['allowApiKeyFallback'] = raw.get('allowApiKeyFallback') is True
    value['lastTextModels'] = {str(k): str(v) for k, v in (raw.get('lastTextModels') or {}).items() if isinstance(v, str)}
    provider, mode = value['provider'], value['authModes'][value['provider']]
    value['model'] = registry.migrate_saved_text_model(provider, value['model'], mode)
    if not any(m['id'] == value['model'] for m in registry.get_models_for_auth_mode(provider, mode)):
        models = registry.get_models_for_auth_mode(provider, mode)
        value['model'] = registry.pick_auto_selected_model_id(
            provider, models, registry.remembered_text_model(value['lastTextModels'], provider, mode)) or value['model']
    params = registry.normalize_model_params_for_model(
        value['model'], {'reasoning': value['reasoning'], 'maxOutputTokens': value['maxOutputTokens']}, mode)
    value['reasoning'], value['maxOutputTokens'] = params['reasoning'], params['maxOutputTokens']
    return value


def load() -> dict:
    with _lock:
        try:
            raw = json.loads(_path().read_text(encoding='utf-8'))
        except (OSError, ValueError):
            raw = {}
    return _clean(raw if isinstance(raw, dict) else {})


def save(raw: dict) -> dict:
    value = _clean(raw or {})
    provider, mode = value['provider'], value['authModes'][value['provider']]
    value['lastTextModels'][f'{provider}:{mode}'] = value['model']
    with _lock:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(json.dumps(value, indent=1), encoding='utf-8')
        os.replace(temporary, path)
    return value


def public() -> dict:
    """GET /api/llm/settings: the selection plus which providers have an API key (never the key)."""
    value = load()
    keys = token_store.read_keys()
    value['keys'] = {provider: bool(keys.get(provider) or token_store.api_key(provider)) for provider in registry.PROVIDERS}
    return value
