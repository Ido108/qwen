"""The one entry point for text model calls: a port of weboss callServerTextModelOnce (weboss_llm.md 9.8, design 7.5)."""
from __future__ import annotations
import json
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Literal

log = logging.getLogger(__name__)

ERROR_CODES = ('OAUTH_RECONNECT_REQUIRED', 'NOT_CONNECTED', 'CONTENT_REFUSED', 'USAGE_LIMIT',
               'UNSUPPORTED_ATTACHMENT', 'TIMEOUT', 'PROVIDER_ERROR')


@dataclass(frozen=True)
class Attachment:
    kind: Literal['image', 'audio', 'video']
    mime: str
    data: bytes
    name: str = ''


@dataclass(frozen=True)
class TextRequest:
    system: str
    user: str
    attachments: tuple[Attachment, ...] = ()
    json_mode: bool = True
    provider: str | None = None        # None = the saved selection
    model: str | None = None
    auth_mode: str | None = None
    reasoning: str | None = None       # None = the model default (registry rules)
    max_output_tokens: int = 16384
    temperature: float | None = 0.2
    purpose: str = 'director'
    timeout_s: float = 1800


@dataclass(frozen=True)
class TextResult:
    text: str
    provider: str
    model: str
    auth_mode: str
    wire_model: str | None
    usage: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)
    fallback: dict | None = None


class LlmError(RuntimeError):
    """A failed model call. `code` is one of ERROR_CODES; `provider` is the provider that failed, when known."""

    def __init__(self, code: str, message: str | None = None, provider: str | None = None):
        if code not in ERROR_CODES:
            raise ValueError(f'Unknown LLM error code {code}')
        super().__init__(message or code)
        self.code = code
        self.provider = provider


# ---------------------------------------------------------------- connections

TOKEN_FOR = {('gemini', 'oauth'): 'gemini', ('gemini', 'antigravity'): 'antigravityImage', ('anthropic', 'antigravity'): 'antigravityImage',
             ('openai', 'oauth'): 'openai', ('anthropic', 'oauth'): 'anthropic', ('xai', 'oauth'): 'xai'}


def is_connected(provider: str, auth_mode: str) -> bool:
    """A saved token that is not marked for reconnect (oauth, antigravity), or a saved or env API key (apiKey)."""
    from . import token_store
    if auth_mode == 'apiKey':
        return bool(token_store.api_key(provider))
    key = TOKEN_FOR.get((provider, auth_mode))
    token = token_store.get_token(key) if key else None
    return bool(token and token.get('accessToken') and not token.get('reconnectRequired'))


# ---------------------------------------------------------------- one call

def _selection(req: TextRequest) -> tuple[str, str, str, str]:
    """provider, auth mode, model and reasoning: the request's values, else the saved selection, else the defaults."""
    from . import registry, settings
    saved = settings.load()
    provider = req.provider or saved['provider']
    if provider not in registry.PROVIDERS:
        raise LlmError('PROVIDER_ERROR', f'Unsupported provider {provider}', provider)
    auth_mode = req.auth_mode or saved['authModes'].get(provider) or registry.DEFAULT_AUTH_MODES[provider]
    if auth_mode == 'antigravity' and provider not in ('gemini', 'anthropic'):
        auth_mode = 'apiKey'
    same = provider == saved['provider'] and auth_mode == saved['authModes'].get(provider)
    model = req.model or (saved['model'] if same else None) or \
        registry.remembered_text_model(saved['lastTextModels'], provider, auth_mode) or ''
    model = registry.migrate_saved_text_model(provider, model, auth_mode)
    offered = registry.get_models_for_auth_mode(provider, auth_mode)
    if not any(m['id'] == model for m in offered):
        model = registry.pick_auto_selected_model_id(provider, offered) or model
    reasoning = req.reasoning or (saved['reasoning'] if same and model == saved['model'] else None)
    reasoning = registry.normalize_model_params_for_model(model, {'reasoning': reasoning}, auth_mode)['reasoning']
    return provider, auth_mode, model, reasoning


def _params(provider: str, model: str, reasoning: str) -> dict:
    from . import params
    if provider == 'gemini':
        thinking = params.gemini_thinking_config(model, reasoning)
        return {'thinkingConfig': thinking} if thinking else {}
    if provider == 'openai':
        effort = params.openai_reasoning_effort(model, reasoning)
        return {'reasoningEffort': effort} if effort else {}
    if provider == 'xai':
        effort = params.xai_reasoning_effort(model, reasoning)
        return {'reasoningEffort': effort} if effort else {}
    if provider == 'anthropic':
        return params.anthropic_thinking(model, reasoning)
    return {}


def _check_attachments(provider: str, model: str, attachments) -> None:
    from . import config
    if sum(len(a.data) for a in attachments) > config.INLINE_MEDIA_LIMIT:
        raise LlmError('UNSUPPORTED_ATTACHMENT', f'The attachments are larger than {config.INLINE_MEDIA_LIMIT // (1024 * 1024)} MB.', provider)
    for attachment in attachments:
        if attachment.kind != 'image' and provider != 'gemini':
            raise LlmError('UNSUPPORTED_ATTACHMENT', f'{model} does not take {attachment.kind} input.', provider)


def _dispatch(call):
    from .providers import anthropic, antigravity, chat, codex, gemini, xai
    provider, auth_mode = call.provider, call.auth_mode
    if provider == 'gemini':
        return {'oauth': gemini.call_cca, 'antigravity': antigravity.call_gemini}.get(auth_mode, gemini.call_apikey)(call)
    if provider == 'anthropic':
        if auth_mode == 'antigravity':
            if not antigravity.is_chat_model(call.model):
                raise LlmError('PROVIDER_ERROR', f'{call.model} is not offered on Antigravity', provider)
            return antigravity.call_claude(call)
        return anthropic.generate(call)
    if provider == 'openai':
        return codex.generate(call) if auth_mode == 'oauth' else chat.generate_openai(call)
    if provider == 'xai':
        return xai.generate(call)
    return chat.generate_kimi(call)


def _once(req: TextRequest, provider: str, auth_mode: str, model: str, reasoning: str) -> TextResult:
    from . import registry
    from .providers.common import Call
    from .providers.gemini import wrap
    _check_attachments(provider, model, req.attachments)
    maximum = registry.get_model_max_output_tokens(model)
    call = Call(provider=provider, model=model, auth_mode=auth_mode, system=req.system, user=req.user,
                attachments=tuple(req.attachments), json_mode=req.json_mode, reasoning=reasoning,
                max_tokens=max(1024, min(int(req.max_output_tokens or 16384), maximum)), temperature=req.temperature,
                timeout_s=req.timeout_s, session_id=req.purpose, params=_params(provider, model, reasoning))
    try:
        result = _dispatch(call)
    except Exception as failure:  # noqa: BLE001 - every failure leaves as an LlmError with a code
        raise wrap(failure, provider) from failure
    return TextResult(text=result.text, provider=result.provider or provider, model=result.model or model, auth_mode=auth_mode,
                      wire_model=result.wire_model, usage=dict(result.usage or {}), attempts=list(result.attempts or []),
                      fallback=result.fallback)


def _must_stop(failure: LlmError) -> bool:
    from .providers.gemini import must_stop
    return must_stop(failure)


def call_text_model(req: TextRequest) -> TextResult:
    from . import settings
    provider, auth_mode, model, reasoning = _selection(req)
    try:
        return _once(req, provider, auth_mode, model, reasoning)
    except LlmError as failure:
        first = failure
    attempts = list(getattr(first, 'attempts', None) or [])
    has_media = any(a.kind != 'image' for a in req.attachments)
    # Gemini 4 -> Grok: once on grok-4.7 through xAI OAuth (weboss 2652-2681); audio and video cannot go to Grok.
    if (provider == 'gemini' and auth_mode in ('oauth', 'antigravity') and re.match(r'^gemini-4-', model)
            and first.code not in ('OAUTH_RECONNECT_REQUIRED', 'NOT_CONNECTED') and not has_media and is_connected('xai', 'oauth')):
        log.warning('[LLM] %s failed (%s); answering with grok-4.7 through xAI OAuth', model, str(first)[:200])
        try:
            from . import registry
            grok_reasoning = registry.normalize_model_params_for_model('grok-4.7', {'reasoning': reasoning}, 'oauth')['reasoning']
            result = _once(req, 'xai', 'oauth', 'grok-4.7', grok_reasoning)
            return replace(result, attempts=attempts + result.attempts,
                           fallback={'sourceModel': model, 'targetModel': 'grok-4.7', 'reason': first.code})
        except LlmError as failure:
            log.warning('[LLM] grok-4.7 fallback failed: %s', str(failure)[:200])
    # allowApiKeyFallback: an opt-in, because the key bills a different account (weboss types.ts:772).
    if (auth_mode != 'apiKey' and first.code != 'CONTENT_REFUSED' and settings.load()['allowApiKeyFallback']
            and is_connected(provider, 'apiKey')):
        log.warning('[LLM] %s %s failed (%s); retrying on the API key', provider, auth_mode, str(first)[:200])
        key_model = model if model in {m['id'] for m in _offered(provider, 'apiKey')} else None
        try:
            key_req = replace(req, provider=provider, auth_mode='apiKey', model=key_model)
            result = _once(key_req, *_selection(key_req))
            return replace(result, attempts=attempts + result.attempts,
                           fallback={'sourceModel': model, 'targetModel': result.model, 'reason': 'api_key'})
        except LlmError as failure:
            log.warning('[LLM] API key fallback failed: %s', str(failure)[:200])
    raise first


def _offered(provider: str, auth_mode: str) -> list[dict]:
    from . import registry
    return registry.get_models_for_auth_mode(provider, auth_mode)


# ---------------------------------------------------------------- JSON answers

def parse_json_text(text: str):
    """Code fences stripped, then the text from the first { to the last }."""
    cleaned = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', str(text or '').strip(), flags=re.I)
    start, end = cleaned.find('{'), cleaned.rfind('}')
    if start < 0 or end < start:
        raise ValueError('the answer has no JSON object')
    return json.loads(cleaned[start:end + 1])


def call_json(req: TextRequest, schema: dict, repairs: int = 2) -> tuple[dict, TextResult]:
    from ..director.schemas import validate
    # The prompts name the fields in words; the exact shape (required keys, enums) is only known from the schema.
    req = replace(req, system=f'{req.system}\n\nThe JSON answer must match this JSON Schema:\n'
                              f'{json.dumps(schema, separators=(",", ":"))}')
    current = req
    for turn in range(max(0, repairs) + 1):
        result = call_text_model(current)
        try:
            answer = parse_json_text(result.text)
            errors = validate(answer, schema)
        except ValueError as failure:
            answer, errors = None, [f'not valid JSON ({failure})']
        if not errors:
            return answer, result
        if turn < repairs:
            # The calls are single turn, so the repair turn carries the last answer with the errors.
            current = replace(req, user=f'{req.user}\n\nYour last answer:\n{result.text}\n\n'
                                        f'Your last answer did not match the schema: {"; ".join(errors[:20])}. Return only the corrected JSON.')
    failure = LlmError('PROVIDER_ERROR', f'The answer did not match the schema: {"; ".join(errors[:5])}', result.provider)
    failure.raw = result.text
    raise failure
