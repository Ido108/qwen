"""The text model registry (weboss types.ts 856-1380 at 9d68a87), served to the page by GET /api/llm/models.

registry_snapshot.json pins the ids per provider and auth mode; tests/test_llm_registry.py compares the two, so a
weboss update is a deliberate diff of both files. claude-haiku-5-5 is the one moise model added to the weboss list
(lead decision 2)."""
from __future__ import annotations
import re

PROVIDERS = ('gemini', 'openai', 'anthropic', 'xai', 'kimi')
AUTH_MODES = ('apiKey', 'oauth', 'antigravity')
_ALL = ['apiKey', 'oauth', 'antigravity']
_KO = ['apiKey', 'oauth']
_EFFORT = ['low', 'medium', 'high', 'xhigh', 'max']
_OFF_EFFORT = ['off', 'low', 'medium', 'high', 'xhigh', 'max']
_GROK = ['low', 'medium', 'high', 'xhigh']


def _m(id_: str, name: str, auth=None, levels=None, max_out=None) -> dict:
    model = {'id': id_, 'name': name}
    if auth is not None:
        model['auth'] = list(auth)
    if levels is not None:
        model['reasoningLevels'] = list(levels)
    if max_out is not None:
        model['maxOutputTokens'] = max_out
    return model


BUILTIN_MODELS: dict[str, list[dict]] = {
    'gemini': [
        _m('gemini-4-hydrogen', 'Gemini 4 Hydrogen', _ALL),
        _m('gemini-4-neon', 'Gemini 4 Neon', ['antigravity']),
        _m('gemini-4-argon', 'Gemini 4 Argon', _ALL),
        _m('gemini-4-carbon', 'Gemini 4 Carbon', _ALL),
        _m('gemini-3.8-flash', 'Gemini 3.8 Flash', _ALL),
        _m('gemini-3.7-flash', 'Gemini 3.7 Flash', _KO),
        _m('gemini-3.6-flash', 'Gemini 3.6 Flash', _KO),
        _m('gemini-3.5-flash', 'Gemini 3.5 Flash', _KO),
        _m('gemini-3-flash-preview', 'Gemini 3 Flash', _ALL),
        _m('gemini-3.1-pro-preview', 'Gemini 3.1 Pro', _KO),
        _m('gemini-3.5-flash-lite', 'Gemini 3.5 Flash Lite', _ALL),
        _m('gemini-3.1-flash-lite', 'Gemini 3.1 Flash-lite', _ALL),
        _m('gemini-2.5-pro', 'Gemini 2.5 Pro', ['apiKey']),
        _m('gemini-2.5-flash', 'Gemini 2.5 Flash', ['apiKey', 'antigravity']),
        _m('gemini-2.5-flash-lite', 'Gemini 2.5 Flash Lite', ['apiKey'], max_out=65536),
    ],
    'openai': [
        _m('gpt-6.2-astra', 'GPT 6.2 Astra'),
        _m('gpt-6.2-sol', 'GPT 6.2 Sol'),
        _m('gpt-6.1-sol', 'GPT 6.1 Sol'),
        _m('gpt-6.1-terra', 'GPT 6.1 Terra', _KO),
        _m('gpt-6-astra', 'GPT 6 Astra'),
        _m('gpt-6-sol', 'GPT 6 Sol'),
        _m('gpt-6-luna', 'GPT 6 Luna'),
        _m('gpt-5.6-sol', 'GPT 5.6 Sol'),
        _m('gpt-5.6-terra', 'GPT 5.6 Terra'),
        _m('gpt-5.6-luna', 'GPT 5.6 Luna'),
        # Codex rejects GPT 5.5 and older ("not supported when using Codex with a ChatGPT account").
        _m('gpt-5.5', 'GPT 5.5', ['apiKey']),
        _m('gpt-5.5-pro', 'GPT 5.5 Pro', ['apiKey']),
        _m('gpt-5.3', 'GPT 5.3', ['apiKey']),
        _m('gpt-5.4', 'GPT 5.4', ['apiKey']),
        _m('gpt-5.2', 'GPT 5.2', ['apiKey']),
        _m('gpt-5.2-pro', 'GPT 5.2 Pro', ['apiKey']),
        _m('gpt-5.1', 'GPT 5.1', ['apiKey']),
        _m('gpt-5-mini', 'GPT 5 Mini', ['apiKey']),
        _m('gpt-5-nano', 'GPT 5 Nano', ['apiKey']),
        _m('gpt-4.1', 'GPT 4.1', ['apiKey']),
    ],
    'anthropic': [
        _m('claude-opus-5-5', 'Claude Opus 5.5', ['antigravity'], ['low', 'medium', 'high'], 128000),
        _m('claude-sonnet-5-5', 'Claude Sonnet 5.5', ['antigravity'], ['low', 'medium', 'high'], 128000),
        _m('claude-fable-5-2', 'Claude Fable 5.2', _KO, _EFFORT),
        _m('claude-haiku-5-5', 'Claude Haiku 5.5', _KO, _OFF_EFFORT),
        _m('claude-fable-5-1', 'Claude Fable 5.1', _KO, _EFFORT),
        _m('claude-fable-5', 'Claude Fable 5', ['apiKey'], _EFFORT, 128000),
        _m('claude-opus-5', 'Claude Opus 5', ['apiKey'], _OFF_EFFORT, 128000),
        _m('claude-opus-4-8', 'Claude Opus 4.8', ['apiKey'], _OFF_EFFORT, 128000),
        _m('claude-opus-4-7', 'Claude Opus 4.7', ['apiKey'], _OFF_EFFORT, 128000),
        _m('claude-sonnet-5', 'Claude Sonnet 5', _KO, _OFF_EFFORT),
        _m('claude-opus-4-6', 'Claude Opus 4.6'),
        _m('claude-sonnet-4-6', 'Claude Sonnet 4.6'),
        _m('claude-sonnet-4-5-20250929', 'Claude Sonnet 4.5'),
        _m('claude-haiku-4-5-20251001', 'Claude Haiku 4.5 (Fast)'),
    ],
    'xai': [
        _m('grok-4.7', 'Grok 4.7', _KO, _GROK, 65536),
        _m('grok-4.7-build-fast', 'Grok 4.7 Fast', ['oauth'], _GROK, 65536),
        _m('grok-4.6', 'Grok 4.6', _KO, _GROK, 65536),
        _m('grok-4.5', 'Grok 4.5', _KO, ['low', 'medium', 'high'], 65536),
        _m('grok-4.3-latest', 'Grok 4.3 Latest', _KO, ['off', 'low', 'medium', 'high'], 65536),
        _m('grok-4-0709', 'Grok 4', ['apiKey'], ['off'], 65536),
        _m('grok-4-1-fast-reasoning', 'Grok 4.1 Fast Reasoning', ['apiKey'], ['off'], 65536),
        _m('grok-4-fast-reasoning', 'Grok 4 Fast Reasoning', ['apiKey'], ['off'], 65536),
        _m('grok-code-fast-1', 'Grok Code Fast 1', ['apiKey'], ['off'], 65536),
        _m('grok-3', 'Grok 3', ['apiKey'], ['off'], 65536),
        _m('grok-3-mini', 'Grok 3 Mini', ['apiKey'], ['off'], 65536),
    ],
    'kimi': [
        _m('kimi-k2.5', 'Kimi K2.5'),
        _m('kimi-k2.5-preview', 'Kimi K2.5 (Legacy)'),
    ],
}

DEFAULT_PROVIDER = 'gemini'
DEFAULT_MODEL = 'gemini-3.8-flash'
DEFAULT_AUTH_MODES = {'gemini': 'oauth', 'openai': 'oauth', 'anthropic': 'oauth', 'xai': 'apiKey', 'kimi': 'apiKey'}
DEFAULT_MODEL_PARAMS = {'maxOutputTokens': 16384, 'reasoning': 'off', 'temperature': 0.2}


def find_model(model_id: str) -> dict | None:
    for provider in PROVIDERS:
        for model in BUILTIN_MODELS[provider]:
            if model['id'] == model_id:
                return model
    return None


def provider_of(model_id: str) -> str | None:
    for provider in PROVIDERS:
        if any(m['id'] == model_id for m in BUILTIN_MODELS[provider]):
            return provider
    return None


def get_models_for_auth_mode(provider: str, auth_mode: str) -> list[dict]:
    models = BUILTIN_MODELS.get(provider, [])
    if auth_mode == 'antigravity':
        if provider == 'gemini':
            return [m for m in models if 'auth' not in m or 'antigravity' in m['auth']]
        return [m for m in models if 'antigravity' in m.get('auth', [])]
    return [m for m in models if 'auth' not in m or auth_mode in m['auth']]


def pick_auto_selected_model_id(provider: str, models: list[dict], remembered: str | None = None) -> str | None:
    if remembered and any(m['id'] == remembered for m in models):
        return remembered
    if provider == 'gemini' and any(m['id'] == 'gemini-3.8-flash' for m in models):
        return 'gemini-3.8-flash'
    return models[0]['id'] if models else None


def remembered_text_model(last_text_models: dict | None, provider: str, auth_mode: str) -> str | None:
    last = last_text_models or {}
    return last.get(f'{provider}:{auth_mode}') or last.get(provider)


# ---------------------------------------------------------------- retirements (types.ts migrateSavedTextModel)

RETIRED_GEMINI_TEXT_MODELS = {
    'gemini-3-pro-preview': 'gemini-3.1-pro-preview',
    'gemini-3-pro-low': 'gemini-3.1-pro-preview',
    'gemini-3.1-flash-lite-preview': 'gemini-3.1-flash-lite',
    'gemini-3.8-flash-tiered': 'gemini-3.8-flash',
    'gemini-3.7-flash-tiered': 'gemini-3.7-flash',
    'gemini-3.6-flash-tiered': 'gemini-3.6-flash',
}
NOT_ON_ANTIGRAVITY_GEMINI_TEXT_MODEL = re.compile(r'^(?:gemini-3\.[567]-flash(?!-lite)|gemini-3\.1-pro|gemini-2\.5-pro)')
REMOVED_GROK_TEXT_MODELS = frozenset({
    'grok-4.3', 'grok-latest', 'grok-4', 'grok-4-fast', 'grok-4.1-fast', 'grok-4-fast-non-reasoning',
    'grok-4-1-fast-non-reasoning', 'grok-4.20-multi-agent', 'grok-4.20-multi-agent-beta-0309',
    'grok-4.20-beta-0309-reasoning', 'grok-4.20-beta-0309-non-reasoning'})


def is_retired_on_codex(model_id: str) -> bool:
    model = str(model_id or '').strip().lower()
    if re.match(r'^o\d', model) or model.startswith('chatgpt-'):
        return True
    match = re.match(r'^gpt-(\d+)(?:\.(\d+))?', model)
    return bool(match) and float(f'{match.group(1)}.{match.group(2) or 0}') <= 5.5


def is_retired_claude_model(model_id: str) -> bool:
    model = re.sub(r'-\d{8}$', '', str(model_id or '').strip().lower())
    match = re.match(r'^claude-(\d+)(?:-(\d+))?(?:-|$)', model) or re.search(r'-(\d+)(?:-(\d+))?$', model)
    return bool(match) and float(f'{match.group(1)}.{match.group(2) or 0}') < 4.5


def migrate_saved_text_model(provider: str, model_id: str, auth_mode: str | None = None) -> str:
    if provider == 'gemini':
        model = RETIRED_GEMINI_TEXT_MODELS.get(model_id, model_id)
        return 'gemini-3.8-flash' if auth_mode == 'antigravity' and NOT_ON_ANTIGRAVITY_GEMINI_TEXT_MODEL.match(model) else model
    if provider == 'xai' and model_id in REMOVED_GROK_TEXT_MODELS:
        return 'grok-4.7'
    if provider == 'xai' and model_id == 'grok-4.7-build-fast' and auth_mode != 'oauth':
        return 'grok-4.7'
    if provider == 'openai' and auth_mode == 'oauth' and is_retired_on_codex(model_id):
        return 'gpt-5.6-terra'
    if provider == 'anthropic' and is_retired_claude_model(model_id):
        return 'claude-sonnet-5'
    return model_id


# ---------------------------------------------------------------- reasoning levels and output limits

def _antigravity_gemini_levels(model_id: str, auth_mode: str | None) -> list[str] | None:
    if auth_mode != 'antigravity':
        return None
    model = str(model_id or '').strip().lower()
    if model == 'gemini-3.1-pro-low':
        return ['low']
    if re.match(r'^gemini-4-(?:hydrogen|neon)(?:[.\-]|$)', model):
        return ['low', 'medium', 'high', 'xhigh']
    if model.startswith('gemini-3') or model.startswith('gemini-4'):
        return ['low', 'medium', 'high']
    return None


def get_model_reasoning_levels(model_id: str, auth_mode: str | None = None) -> list[str]:
    levels = _antigravity_gemini_levels(model_id, auth_mode)
    if levels:
        return levels
    configured = find_model(model_id)
    if configured and configured.get('reasoningLevels'):
        return list(configured['reasoningLevels'])
    m = model_id or ''
    if m == 'gpt-4.1':
        return ['off']
    if m in ('gpt-6.2-astra', 'gpt-6.2-sol', 'gpt-6.1-sol', 'gpt-6-astra'):
        return ['low', 'medium', 'high', 'xhigh', 'max']
    if m.startswith('gpt-6'):
        return ['off', 'low', 'medium', 'high', 'xhigh', 'max']
    if m in ('gpt-5.5-pro', 'gpt-5.2-pro', 'gpt-5-pro'):
        return ['medium', 'high', 'xhigh']
    if m.startswith('gpt-5.6'):
        return ['off', 'low', 'medium', 'high', 'xhigh', 'max']
    if m in ('gpt-5.5', 'gpt-5.2', 'gpt-5.3', 'gpt-5.4'):
        return ['off', 'low', 'medium', 'high', 'xhigh']
    if m == 'gpt-5.1':
        return ['off', 'low', 'medium', 'high']
    if m.startswith('gpt-5'):
        return ['minimal', 'low', 'medium', 'high']
    if 'opus-4-6' in m or 'sonnet-4-6' in m:
        return ['off', 'low', 'medium', 'high', 'max']
    if 'claude' in m:
        return ['off', 'low', 'medium', 'high']
    if re.match(r'^gemini-4-(?:hydrogen|neon)(?:[.\-]|$)', m):
        return ['low', 'medium', 'high', 'xhigh']
    if m == 'gemini-3.1-pro-preview' or re.match(r'^gemini-3\.[78]-flash', m) or m.startswith('gemini-4'):
        return ['low', 'medium', 'high']
    if m.startswith('gemini-3'):
        return ['minimal', 'low', 'medium', 'high']
    if m == 'gemini-2.5-pro':
        return ['low', 'medium', 'high', 'max']
    if 'gemini-2.5-flash' in m:
        return ['off', 'low', 'medium', 'high', 'max']
    if m in ('kimi-k2.5', 'kimi-k2-5', 'kimi-k2.5-preview'):
        return ['off', 'high']
    return ['off']


def get_default_reasoning_level(model_id: str, auth_mode: str | None, levels: list[str]) -> str:
    model = str(model_id or '').strip().lower()
    if re.match(r'^gemini-(?:3\.[678]-flash|4-(?:argon|carbon|hydrogen|neon))', model) and 'medium' in levels:
        return 'medium'
    if re.match(r'^gpt-6\.2-(?:astra|sol)$', model) and 'medium' in levels:
        return 'medium'
    if auth_mode == 'antigravity' and _antigravity_gemini_levels(model_id, auth_mode) and 'high' in levels:
        return 'high'
    return 'off' if 'off' in levels else (levels[0] if levels else 'off')


def get_reasoning_level_label(model_id: str, level: str) -> str:
    if model_id == 'grok-4.3-latest' and level == 'off':
        return 'none'
    if re.match(r'^(?:gpt-5\.\d|gpt-6(?:\.1-terra|-(?:sol|luna)))', model_id or '') and level == 'off':
        return 'none'
    return level


def get_model_max_output_tokens(model_id: str) -> int:
    configured = find_model(model_id)
    if configured and configured.get('maxOutputTokens'):
        return configured['maxOutputTokens']
    m = model_id or ''
    if m.startswith('gpt-6') or '5.2' in m or m.startswith('gpt-5.6') or m in (
            'gpt-5.5', 'gpt-5.5-pro', 'gpt-5.3', 'gpt-5.4', 'gpt-5.1', 'gpt-5-mini', 'gpt-5-nano'):
        return 128000
    if m == 'gpt-4.1':
        return 32768
    if 'opus-4-6' in m or 'sonnet-4-6' in m:
        return 128000
    if 'sonnet-4-5' in m or 'haiku-4-5' in m:
        return 64000
    return 65536


def normalize_model_params_for_model(model_id: str, params: dict | None = None, auth_mode: str | None = None) -> dict:
    params = params or {}
    maximum = get_model_max_output_tokens(model_id or '')
    levels = get_model_reasoning_levels(model_id or '', auth_mode)
    raw_reasoning = params.get('reasoning') or DEFAULT_MODEL_PARAMS['reasoning']
    if raw_reasoning in levels:
        reasoning = raw_reasoning
    elif raw_reasoning == 'max' and 'xhigh' in levels:
        reasoning = 'xhigh'
    else:
        reasoning = get_default_reasoning_level(model_id or '', auth_mode, levels)
    try:
        tokens = int(params.get('maxOutputTokens', DEFAULT_MODEL_PARAMS['maxOutputTokens']))
    except (TypeError, ValueError):
        tokens = DEFAULT_MODEL_PARAMS['maxOutputTokens']
    temperature = params.get('temperature')
    return {'maxOutputTokens': max(1024, min(tokens, maximum)), 'reasoning': reasoning,
            'temperature': temperature if isinstance(temperature, (int, float)) and not isinstance(temperature, bool)
            else DEFAULT_MODEL_PARAMS['temperature']}


def models_for(provider: str, auth_mode: str) -> list[dict]:
    """GET /api/llm/models rows."""
    out = []
    for model in get_models_for_auth_mode(provider, auth_mode):
        levels = get_model_reasoning_levels(model['id'], auth_mode)
        out.append({'id': model['id'], 'name': model['name'], 'reasoningLevels': levels,
                    'defaultReasoning': get_default_reasoning_level(model['id'], auth_mode, levels),
                    'maxOutputTokens': get_model_max_output_tokens(model['id'])})
    return out
