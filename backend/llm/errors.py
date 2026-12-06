"""Connection and provider error texts (weboss lib/generationFailureOutcome.js and server.js helpers)."""
from __future__ import annotations
import json
import re
from . import config

OAUTH_RECONNECT_REQUIRED = 'OAUTH_RECONNECT_REQUIRED'
NO_ANTIGRAVITY_MODEL_MESSAGE = 'This Antigravity account has no model for this request. Choose another model or connection.'
MODEL_DECLINED_MESSAGE = 'The language model declined this part. Edit the brief or the part.'


class OAuthError(RuntimeError):
    """A connection failure. `code` is OAUTH_RECONNECT_REQUIRED, NOT_CONNECTED or None; `status` is the HTTP status
    a route answers with."""

    def __init__(self, message: str, code: str | None = None, status: int = 400, provider: str | None = None):
        super().__init__(message)
        self.code, self.status, self.provider = code, status, provider


def label(provider: str) -> str:
    return config.LABELS.get(provider, str(provider or 'account'))


def connection_expired_message(provider: str) -> str:
    return f'Your {label(provider)} connection expired. Reconnect it in {config.PLACE} and try again.'


def connection_missing_message(provider: str) -> str:
    return f'Connect your {label(provider)} account in {config.PLACE} and try again.'


def connection_expired_error(provider: str) -> OAuthError:
    return OAuthError(connection_expired_message(provider), OAUTH_RECONNECT_REQUIRED, 401, provider)


def connection_missing_error(provider: str) -> OAuthError:
    return OAuthError(connection_missing_message(provider), 'NOT_CONNECTED', 401, provider)


_DEAD_REFRESH = re.compile(r'\b(?:invalid_grant|token_expired|invalid_refresh_token|refresh_token_(?:reused|expired|invalidated))\b', re.I)


def is_dead_refresh_token_response(status: int, body: str) -> bool:
    return status in (400, 401) and bool(_DEAD_REFRESH.search(str(body or '')))


def codex_usage_limit_message(status: int, body: str, now_ms: int | None = None) -> str | None:
    try:
        parsed = json.loads(str(body or ''))
    except ValueError:
        return None
    err = parsed.get('error') or parsed if isinstance(parsed, dict) else {}
    if not isinstance(err, dict):
        return None
    code = str(err.get('code') or err.get('type') or '')
    if not re.search(r'usage_limit_reached|usage_not_included', code, re.I):
        return None
    plan = f' ({str(err["plan_type"]).lower()} plan)' if err.get('plan_type') else ''
    try:
        resets_at = float(err.get('resets_at'))
    except (TypeError, ValueError):
        resets_at = 0
    now = config.now_ms() if now_ms is None else now_ms
    minutes = max(0, round((resets_at * 1000 - now) / 60000)) if resets_at > 0 else None
    return f'ChatGPT usage limit{plan}.' + ('' if minutes is None else f' Try again in ~{minutes} min.')


def is_no_license_text(text) -> bool:
    return bool(re.search(r'valid license of this product', str(text or ''), re.I))


def is_model_content_refusal_error(text) -> bool:
    return bool(re.search(r'reason=content_refused_by_model|^The AI model declined this request\.', str(text or ''), re.I))


def is_model_content_refusal_text(text) -> bool:
    """A short answer with no markup that opens with a refusal (weboss isModelContentRefusalText, narrow on purpose)."""
    trimmed = str(text or '').strip()
    if not trimmed or len(trimmed) > 2000 or re.search(r'<[a-z!]', trimmed, re.I) or re.match(r'^[\s`]*[\[{]', trimmed):
        return False
    if len(trimmed) > 700 and not re.search(r'\b(?:fulfill|refuse|decline|safety|policy|guidelines)\b', trimmed, re.I):
        return False
    return bool(re.match(r"^(i(’|')?m sorry|i am sorry|i cannot|i can(’|')?t|i am unable|i(’|')?m unable|i will not|i won(’|')?t|sorry,"
                         r"|the prompt could not be submitted)", trimmed, re.I)
                or re.search(r'\bprohibited use policy\b', trimmed, re.I)
                or re.match(r'^(לא ניתן|אני (?:מצטער|לא יכול|לא יכולה)|לא אוכל|איני יכול|אינני יכול|אין באפשרותי|מצטער)', trimmed))


SAFETY_FINISH = re.compile(r'^(SAFETY|PROHIBITED_CONTENT|BLOCKLIST|SPII|RECITATION)$', re.I)


def is_safety_finish(reason) -> bool:
    return bool(SAFETY_FINISH.match(str(reason or '')))


def refusal_message(finish_reason=None) -> str:
    return ('The AI model declined this request. (reason=content_refused_by_model'
            + (f', finishReason={finish_reason}' if finish_reason else '') + ')')


def sanitize(value, max_length: int = 300) -> str:
    """weboss sanitizeProviderLogDetail: tokens and secrets never reach a log or an error text."""
    text = str(value or '')
    text = re.sub(r'Bearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer [redacted]', text, flags=re.I)
    text = re.sub(r'("(?:access|refresh|id)_token"\s*:\s*")[^"]+"', r'\1[redacted]"', text, flags=re.I)
    text = re.sub(r'("(?:client_secret|code|code_verifier)"\s*:\s*")[^"]+"', r'\1[redacted]"', text, flags=re.I)
    text = re.sub(r'\b((?:access|refresh|id)_token)=[^&\s]+', r'\1=[redacted]', text, flags=re.I)
    text = re.sub(r'\bclient_secret=[^&\s]+', 'client_secret=[redacted]', text, flags=re.I)
    return text[:max_length]
