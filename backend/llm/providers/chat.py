"""The API key chat/completions surfaces: OpenAI and Kimi (weboss_llm.md 9.7, callServerTextModelOnce 9.8)."""
from __future__ import annotations
import json
from .. import token_store, transport
from ..errors import sanitize
from ..params import supports_openai_chat_temperature
from .common import Call, Result, error, openai_chat_user_content, read_text, require_images_only, timeout
from .xai import read_chat_stream

OPENAI_URL = 'https://api.openai.com/v1/chat/completions'
KIMI_URL = 'https://api.moonshot.ai/v1/chat/completions'


def messages(call: Call) -> list[dict]:
    return [{'role': 'system', 'content': call.system}, {'role': 'user', 'content': openai_chat_user_content(call)}]


def openai_body(call: Call) -> dict:
    body = {'model': call.model, 'stream': True, 'stream_options': {'include_usage': True}, 'messages': messages(call)}
    if call.json_mode:
        body['response_format'] = {'type': 'json_object'}
    if call.max_tokens:
        body['max_completion_tokens'] = call.max_tokens
    effort = call.params.get('reasoningEffort')
    if effort:
        body['reasoning_effort'] = effort
    if isinstance(call.temperature, (int, float)) and supports_openai_chat_temperature(call.model, effort):
        body['temperature'] = call.temperature
    return body


def kimi_body(call: Call) -> dict:
    body = {'model': call.model, 'messages': messages(call), 'max_tokens': call.max_tokens or 16384}
    if isinstance(call.temperature, (int, float)):
        body['temperature'] = call.temperature
    return body


def _key(provider: str) -> str:
    key = token_store.api_key(provider)
    if not key:
        raise error('NOT_CONNECTED', f'No API key available for {provider}', provider)
    return key


def generate_openai(call: Call) -> Result:
    require_images_only(call)
    sent = {'Content-Type': 'application/json', 'Authorization': f'Bearer {_key("openai")}'}
    with transport.client(timeout(call.timeout_s)) as http, \
            http.stream('POST', OPENAI_URL, json=openai_body(call), headers=sent) as response:
        if response.is_success:
            text, usage = read_chat_stream(response, 'openai')
            return Result(text=text, model=call.model, usage=usage)
        status, detail = response.status_code, read_text(response)
    raise error('PROVIDER_ERROR', f'OpenAI error {status}: {sanitize(detail, 500)}', 'openai', status)


def generate_kimi(call: Call) -> Result:
    require_images_only(call)
    sent = {'Content-Type': 'application/json', 'Authorization': f'Bearer {_key("kimi")}'}
    with transport.client(timeout(call.timeout_s)) as http:
        response = http.post(KIMI_URL, json=kimi_body(call), headers=sent)
    if not response.is_success:
        raise error('PROVIDER_ERROR', f'Kimi error {response.status_code}: {sanitize(response.text, 500)}', 'kimi', response.status_code)
    try:
        payload = response.json()
    except json.JSONDecodeError as failure:
        raise error('PROVIDER_ERROR', 'Kimi returned an answer that is not JSON', 'kimi') from failure
    choice = (payload.get('choices') or [{}])[0] or {}
    return Result(text=str((choice.get('message') or {}).get('content') or ''), model=call.model, usage=payload.get('usage') or {})
