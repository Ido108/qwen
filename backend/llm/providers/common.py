"""What every call surface shares: the call description, attachments in each surface's shape, errors, streams."""
from __future__ import annotations
import base64
import json
from dataclasses import dataclass, field
import httpx
from ..api import Attachment, LlmError
from ..errors import OAuthError, is_safety_finish, refusal_message, sanitize
from .. import sse

JSON_INSTRUCTION = '\n IMPORTANT: Return ONLY raw JSON. No markdown blocks.'


@dataclass
class Call:
    provider: str
    model: str
    auth_mode: str
    system: str
    user: str
    attachments: tuple[Attachment, ...] = ()
    json_mode: bool = True
    reasoning: str = 'off'
    max_tokens: int = 16384
    temperature: float | None = 0.2
    timeout_s: float = 1800
    session_id: str = ''
    params: dict = field(default_factory=dict)   # thinkingConfig, reasoningEffort, thinkingType, ...


@dataclass
class Result:
    text: str
    model: str
    wire_model: str | None = None
    usage: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)
    fallback: dict | None = None
    provider: str | None = None
    auth_mode: str | None = None


def error(code: str, message: str, provider: str | None, status: int | None = None) -> LlmError:
    failure = LlmError(code, message, provider)
    failure.status = status
    return failure


def from_oauth(failure: OAuthError, provider: str) -> LlmError:
    code = failure.code if failure.code in ('OAUTH_RECONNECT_REQUIRED', 'NOT_CONNECTED') else 'PROVIDER_ERROR'
    return error(code, str(failure), failure.provider or provider)


def timeout(seconds: float, first_answer: float | None = None) -> httpx.Timeout:
    seconds = max(1.0, float(seconds))
    return httpx.Timeout(seconds, connect=min(30.0, seconds), read=min(seconds, first_answer) if first_answer else seconds)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def data_url(attachment: Attachment) -> str:
    return f'data:{attachment.mime};base64,{b64(attachment.data)}'


def require_images_only(call: Call) -> None:
    """Audio and video go only to the Gemini surfaces (CLI, Antigravity, key)."""
    for attachment in call.attachments:
        if attachment.kind != 'image':
            raise error('UNSUPPORTED_ATTACHMENT', f'{call.model} does not take {attachment.kind} input.', call.provider)


def gemini_user_parts(call: Call) -> list[dict]:
    """weboss puts the inline media at the start of the parts, then the text."""
    parts = [{'inlineData': {'mimeType': a.mime, 'data': b64(a.data)}} for a in call.attachments]
    return parts + [{'text': call.user or ''}]


def openai_chat_user_content(call: Call):
    if not call.attachments:
        return call.user
    return [{'type': 'image_url', 'image_url': {'url': data_url(a), 'detail': 'high'}} for a in call.attachments] + \
        [{'type': 'text', 'text': call.user}]


def anthropic_user_content(call: Call):
    if not call.attachments:
        return call.user
    return [{'type': 'image', 'source': {'type': 'base64', 'media_type': a.mime, 'data': b64(a.data)}} for a in call.attachments] + \
        [{'type': 'text', 'text': call.user}]


def read_gemini_stream(response: httpx.Response) -> tuple[str, dict]:
    """Text (thought parts skipped), usage and finish reason of a Gemini SSE stream; payload is `j` or `j.response`."""
    text = ''
    usage: dict = {}
    for event in sse.data_lines(response):
        if event.get('error'):
            detail = event['error']
            raise RuntimeError(sanitize(json.dumps(detail) if isinstance(detail, (dict, list)) else detail, 1000))
        payload = event.get('response') if isinstance(event.get('response'), dict) else event
        candidate = (payload.get('candidates') or [{}])[0] or {}
        for part in (candidate.get('content') or {}).get('parts') or []:
            if isinstance(part.get('text'), str) and not part.get('thought'):
                text += part['text']
        if payload.get('usageMetadata'):
            usage = {**usage, **payload['usageMetadata']}
        if candidate.get('finishReason'):
            usage['finishReason'] = candidate['finishReason']
        if (payload.get('promptFeedback') or {}).get('blockReason') and not usage.get('finishReason'):
            usage['finishReason'] = 'SAFETY'
    return text, usage


def check_refusal(text: str, finish_reason, provider: str) -> None:
    """An empty answer with a safety finish is the model declining the content: it ends the chain."""
    if not str(text or '').strip() and is_safety_finish(finish_reason):
        raise error('CONTENT_REFUSED', refusal_message(finish_reason), provider)


def read_text(response: httpx.Response) -> str:
    try:
        response.read()
        return response.text
    except httpx.HTTPError:
        return ''
