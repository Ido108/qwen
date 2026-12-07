"""The OAuth tokens and API keys, DPAPI-encrypted in AUTH_DIR (design 7.2).

oauth_tokens.dpapi = {gemini, openai, anthropic, xai} with the weboss record fields;
llm_keys.dpapi = {gemini, openai, anthropic, xai, kimi, openrouter}. Never another tool's sign-in files."""
from __future__ import annotations
import json
import os
import threading
from pathlib import Path
from .. import secure_store

TOKEN_KEYS = ('gemini', 'openai', 'anthropic', 'xai')
KEY_PROVIDERS = ('gemini', 'openai', 'anthropic', 'xai', 'kimi', 'openrouter')
ENV_KEYS = {'gemini': 'GEMINI_API_KEY', 'openai': 'OPENAI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY',
            'xai': 'XAI_API_KEY', 'kimi': 'KIMI_API_KEY'}

LOCK = threading.RLock()


def _dir() -> Path:
    return Path(secure_store.AUTH_DIR)


def _read(name: str) -> dict:
    with LOCK:
        try:
            raw = (_dir() / name).read_bytes()
        except OSError:
            return {}
        try:
            value = json.loads(secure_store._crypt(raw, decrypt=True).decode('utf-8'))
        except (RuntimeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}


def _write(name: str, value: dict) -> None:
    with LOCK:
        folder = _dir()
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        temporary = target.with_name(target.name + '.tmp')
        temporary.write_bytes(secure_store._crypt(json.dumps(value or {}).encode('utf-8')))
        os.replace(temporary, target)


def read_tokens() -> dict:
    return {k: v for k, v in _read('oauth_tokens.dpapi').items() if k in TOKEN_KEYS}


def write_tokens(tokens: dict) -> None:
    _write('oauth_tokens.dpapi', {k: v for k, v in (tokens or {}).items() if v})


def get_token(key: str) -> dict | None:
    value = read_tokens().get(key)
    return value if isinstance(value, dict) else None


def set_token(key: str, record: dict | None) -> None:
    """Writes a NEW record for the key (old flags disappear), or removes it."""
    with LOCK:
        tokens = read_tokens()
        if record:
            tokens[key] = record
        else:
            tokens.pop(key, None)
        write_tokens(tokens)


def read_keys() -> dict:
    return {k: v for k, v in _read('llm_keys.dpapi').items() if k in KEY_PROVIDERS and v}


def dedup_api_key_input(value: str) -> str:
    """weboss dedupApiKeyInput: a key pasted twice is cut at the second copy."""
    text = str(value or '').strip()
    for prefix in ('sk-proj-', 'sk-svcacct-', 'sk-', 'AIzaSy', 'xai-', 'r8_'):
        if text.startswith(prefix):
            second = text.find(prefix, len(prefix))
            if second > 0:
                return text[:second]
    return text


def save_key(provider: str, value: str) -> None:
    if provider not in KEY_PROVIDERS:
        raise ValueError(f'Unknown provider {provider}')
    with LOCK:
        keys = read_keys()
        value = dedup_api_key_input(value)
        if value:
            keys[provider] = value
        else:
            keys.pop(provider, None)
        _write('llm_keys.dpapi', keys)


def api_key(provider: str) -> str:
    """The saved key, else the environment key (only when no key is saved)."""
    saved = read_keys().get(provider)
    if saved:
        return saved
    env = ENV_KEYS.get(provider)
    return (os.environ.get(env) or '').strip() if env else ''
