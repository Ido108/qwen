"""Grok through the xAI OAuth device connection (Grok Build proxy for grok-4.7 and grok-4.7-build-fast) and through an
API key (weboss_llm.md 9.6; lib/xaiBuildTextTransport.js, server.js /api/xai/generate 31919)."""
from __future__ import annotations
import re
import threading
from .. import refresh, sse, token_store, transport
from ..errors import OAuthError, sanitize
from .common import Call, Result, error, from_oauth, openai_chat_user_content, read_text, require_images_only, timeout

BUILD_PROXY_MODELS = frozenset({'grok-4.7', 'grok-4.7-build-fast'})
FAST_MODEL = 'grok-4.7-build-fast'
BUILD_URL = 'https://cli-chat-proxy.grok.com/v1/chat/completions'
API_URL = 'https://api.x.ai/v1/chat/completions'
GROK_CLI_CLIENT_VERSION = '1.0.13'
# The proxy answers 426 below its floor, and the floor can rise with no deploy here, so the version is learned.
client_version = GROK_CLI_CLIENT_VERSION
_version_lock = threading.Lock()


def required_version(text: str) -> str | None:
    match = re.search(r'\bversion\s+v?(\d+(?:\.\d+)+)\s+or\s+(?:later|newer|higher)', str(text or ''), re.I)
    return match.group(1) if match else None


def is_newer(candidate: str, current: str) -> bool:
    a = [int(x) for x in candidate.split('.')]
    b = [int(x) for x in current.split('.')]
    for i in range(max(len(a), len(b))):
        diff = (a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)
        if diff:
            return diff > 0
    return False


def route(auth_mode: str, model: str, bearer: str) -> dict:
    model_id = str(model or '').strip()
    oauth = auth_mode == 'oauth'
    if model_id == FAST_MODEL and not oauth:
        raise error('PROVIDER_ERROR', 'Grok 4.7 Fast requires the Grok Build OAuth connection', 'xai')
    build = oauth and model_id in BUILD_PROXY_MODELS
    sent = {'Content-Type': 'application/json', 'Authorization': f'Bearer {bearer}'}
    if build:
        sent.update({'X-XAI-Token-Auth': 'xai-grok-cli', 'x-grok-model-override': model_id,
                     'x-grok-client-identifier': 'weboss', 'x-grok-client-version': client_version})
    return {'url': BUILD_URL if build else API_URL, 'headers': sent, 'build': build}


def build_body(call: Call) -> dict:
    body = {'model': call.model, 'stream': True, 'stream_options': {'include_usage': True},
            'messages': [{'role': 'system', 'content': call.system}, {'role': 'user', 'content': openai_chat_user_content(call)}]}
    if call.json_mode:
        body['response_format'] = {'type': 'json_object'}
    if call.max_tokens:
        body['max_completion_tokens'] = call.max_tokens
    if call.params.get('reasoningEffort'):
        body['reasoning_effort'] = call.params['reasoningEffort']
    if isinstance(call.temperature, (int, float)):
        body['temperature'] = call.temperature
    return body


def read_chat_stream(response, provider: str) -> tuple[str, dict]:
    """chat/completions SSE: choices[0].delta.content (a string or a parts array), finish_reason, usage."""
    text, usage = '', {}
    for event in sse.data_lines(response):
        if event.get('error'):
            detail = event['error']
            raise error('PROVIDER_ERROR', sanitize(detail.get('message') if isinstance(detail, dict) else detail, 1000), provider)
        choice = (event.get('choices') or [{}])[0] or {}
        content = (choice.get('delta') or {}).get('content')
        if isinstance(content, str):
            text += content
        elif isinstance(content, list):
            text += ''.join(part.get('text') or '' for part in content if isinstance(part, dict))
        if choice.get('finish_reason'):
            usage['finish_reason'] = choice['finish_reason']
        if isinstance(event.get('usage'), dict):
            usage.update(event['usage'])
    return text, usage


def _send(http, chosen: dict, body: dict):
    """One POST; on a 426 from the proxy, learn the version it names and send once more (weboss fetchXaiText)."""
    global client_version
    response = http.send(http.build_request('POST', chosen['url'], json=body, headers=chosen['headers']), stream=True)
    if response.status_code != 426 or not chosen['build']:
        return response
    needed = required_version(read_text(response))
    response.close()
    if not needed or not is_newer(needed, chosen['headers']['x-grok-client-version']):
        return http.send(http.build_request('POST', chosen['url'], json=body, headers=chosen['headers']), stream=True)
    with _version_lock:
        if is_newer(needed, client_version):
            client_version = needed
    return http.send(http.build_request('POST', chosen['url'], json=body,
                                        headers={**chosen['headers'], 'x-grok-client-version': needed}), stream=True)


def generate(call: Call) -> Result:
    require_images_only(call)
    oauth = call.auth_mode == 'oauth'
    if oauth:
        try:
            bearer = refresh.refresh_if_needed('xai')['accessToken']
        except OAuthError as failure:
            raise from_oauth(failure, 'xai') from failure
    else:
        bearer = token_store.api_key('xai')
        if not bearer:
            raise error('NOT_CONNECTED', 'No API key available for xai', 'xai')
    body = build_body(call)
    refreshed = False
    while True:
        chosen = route(call.auth_mode, call.model, bearer)
        with transport.client(timeout(call.timeout_s)) as http:
            response = _send(http, chosen, body)
            try:
                if response.is_success:
                    text, usage = read_chat_stream(response, 'xai')
                    return Result(text=text, model=call.model, usage=usage)
                status, detail = response.status_code, read_text(response)
            finally:
                response.close()
        if status == 401 and oauth:
            if refreshed:
                raise from_oauth(refresh.mark_reconnect_required('xai'), 'xai')
            refreshed = True
            try:
                bearer = refresh.refresh_if_needed('xai', force=True)['accessToken']
            except OAuthError as failure:
                raise from_oauth(failure, 'xai') from failure
            continue
        raise error('PROVIDER_ERROR', sanitize(detail, 1000) or f'xAI error {status}', 'xai', status)
