"""OpenAI through the ChatGPT / Codex OAuth connection (weboss_llm.md 9.4; server.js /api/openai/oauth/generate 32121)."""
from __future__ import annotations
import platform
import sys
from .. import identity, refresh, sse, transport
from ..errors import OAuthError, codex_usage_limit_message, sanitize
from ..params import supports_openai_text_verbosity
from .common import JSON_INSTRUCTION, Call, Result, data_url, error, from_oauth, read_text, require_images_only, timeout

URL = 'https://chatgpt.com/backend-api/codex/responses'


def user_agent() -> str:
    """weboss sends `pi (<process.platform> <process.version>; <process.arch>)`, for example "pi (win32 v22.x.y; x64)"."""
    machine = platform.machine().lower()
    arch = {'amd64': 'x64', 'x86_64': 'x64', 'aarch64': 'arm64'}.get(machine, machine)
    return f'pi ({sys.platform} v{platform.python_version()}; {arch})'


def output_text(payload) -> str:
    """weboss extractOpenAIResponseOutputText: the longest output text of a snapshot; never reasoning, never a delta."""
    if not isinstance(payload, dict):
        return ''
    kind = payload.get('type') if isinstance(payload.get('type'), str) else ''
    if kind == 'reasoning' or 'reasoning' in kind or 'summary' in kind:
        return ''
    candidates: list[str] = []

    def push(value):
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())

    def content(parts):
        for part in parts if isinstance(parts, list) else []:
            part_type = part.get('type') if isinstance(part, dict) and isinstance(part.get('type'), str) else ''
            if part_type.startswith('reasoning') or part_type.startswith('summary') or not isinstance(part, dict):
                continue
            push(part.get('text'))
            push(part.get('output_text'))
            push(part.get('value'))

    def item(entry):
        if not isinstance(entry, dict) or entry.get('type') == 'reasoning':
            return
        push(entry.get('text'))
        push(entry.get('output_text'))
        content(entry.get('content'))

    push(payload.get('output_text'))
    push(payload.get('text'))
    content(payload.get('content'))
    for entry in payload.get('output') if isinstance(payload.get('output'), list) else []:
        item(entry)
    response = payload.get('response')
    if isinstance(response, dict):
        push(response.get('output_text'))
        for entry in response.get('output') if isinstance(response.get('output'), list) else []:
            item(entry)
    return max(candidates, key=len) if candidates else ''


def build_body(call: Call) -> dict:
    content = [{'type': 'input_image', 'detail': 'auto', 'image_url': data_url(a)} for a in call.attachments]
    content.append({'type': 'input_text', 'text': call.user})
    session = identity.sanitize_codex_session_id(call.session_id)
    body = {'model': call.model, 'store': False, 'stream': True,
            'instructions': call.system + (JSON_INSTRUCTION if call.json_mode else ''),
            'input': [{'role': 'user', 'content': content}]}
    if supports_openai_text_verbosity(call.model):
        body['text'] = {'verbosity': 'medium'}
    body['include'] = ['reasoning.encrypted_content']
    if session:
        body['prompt_cache_key'] = session
    body['tool_choice'] = 'auto'
    body['parallel_tool_calls'] = True
    if call.params.get('reasoningEffort'):
        body['reasoning'] = {'effort': call.params['reasoningEffort']}
    return body


def headers(access: str, account_id: str, session: str) -> dict:
    out = {'Authorization': f'Bearer {access}', 'chatgpt-account-id': account_id, 'OpenAI-Beta': 'responses=experimental',
           'originator': 'pi', 'User-Agent': user_agent(), 'accept': 'text/event-stream', 'content-type': 'application/json'}
    if session:
        out['session_id'] = session
    return out


def read_stream(response) -> tuple[str, dict]:
    text, usage = '', {}
    for event in sse.events(response):
        kind = event.get('type') if isinstance(event.get('type'), str) else ''
        extracted = '' if kind.endswith('.delta') else output_text(event.get('response') or event.get('output_item') or event.get('item') or event)
        if extracted and len(extracted) >= len(text):
            text = extracted
        if kind == 'response.output_text.delta' and isinstance(event.get('delta'), str):
            text += event['delta']
        if kind == 'error':
            raise error('PROVIDER_ERROR', str(event.get('message') or event.get('code') or 'OpenAI Codex OAuth call failed'), 'openai')
        if kind == 'response.failed':
            raise error('PROVIDER_ERROR', str(((event.get('response') or {}).get('error') or {}).get('message')
                                              or 'OpenAI Codex OAuth call failed'), 'openai')
        nested = event.get('response')
        found = event.get('usage') or (nested.get('usage') if isinstance(nested, dict) else None)
        if isinstance(found, dict):
            usage = found
    return text, usage


def generate(call: Call) -> Result:
    require_images_only(call)
    try:
        tokens = refresh.refresh_if_needed('openai')
    except OAuthError as failure:
        raise from_oauth(failure, 'openai') from failure
    account_id = tokens.get('openAiAccountId') or identity.extract_openai_account_id(tokens.get('accessToken'))
    if not account_id:
        raise from_oauth(refresh.mark_reconnect_required('openai'), 'openai')
    body = build_body(call)
    session = identity.sanitize_codex_session_id(call.session_id)
    refreshed = False
    while True:
        with transport.client(timeout(call.timeout_s)) as http, \
                http.stream('POST', URL, json=body, headers=headers(tokens['accessToken'], account_id, session)) as response:
            if response.is_success:
                text, usage = read_stream(response)
                return Result(text=text, model=call.model, usage=usage)
            status, detail = response.status_code, read_text(response)
        if status == 401:
            if refreshed:
                raise from_oauth(refresh.mark_reconnect_required('openai'), 'openai')
            refreshed = True
            try:
                tokens = refresh.refresh_if_needed('openai', force=True)
            except OAuthError as failure:
                raise from_oauth(failure, 'openai') from failure
            account_id = tokens.get('openAiAccountId') or account_id
            continue
        limit = codex_usage_limit_message(status, detail)
        if limit:
            raise error('USAGE_LIMIT', limit, 'openai', status)
        raise error('PROVIDER_ERROR', f'OpenAI error {status}: {sanitize(detail, 500)}', 'openai', status)
