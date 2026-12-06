"""Claude through the setup-token / OAuth code connection and through an API key (weboss_llm.md 9.5;
server.js /api/anthropic/oauth/generate 32548 and /api/anthropic/generate 32381)."""
from __future__ import annotations
from .. import refresh, sse, token_store, transport
from ..errors import OAuthError, refusal_message, sanitize
from ..params import apply_anthropic_model_rules
from .common import JSON_INSTRUCTION, Call, Result, anthropic_user_content, error, from_oauth, read_text, require_images_only, timeout

URL = 'https://api.anthropic.com/v1/messages'
OAUTH_BETA = 'claude-code-20250219,oauth-2025-04-20'


def oauth_headers(token: str) -> dict:
    # weboss sends no "You are Claude Code" system line; the beta header and x-app do the work (weboss_llm.md 12.1).
    return {'content-type': 'application/json', 'anthropic-version': '2023-06-01', 'Authorization': f'Bearer {token}',
            'anthropic-beta': OAUTH_BETA, 'x-app': 'cli'}


def key_headers(key: str) -> dict:
    return {'content-type': 'application/json', 'x-api-key': key, 'anthropic-version': '2023-06-01'}


def build_body(call: Call) -> dict:
    params = call.params
    body = {'model': call.model, 'stream': True, 'max_tokens': call.max_tokens or 16384,
            'system': call.system + (JSON_INSTRUCTION if call.json_mode else ''),
            'messages': [{'role': 'user', 'content': anthropic_user_content(call)}]}
    if params.get('thinkingType') == 'adaptive':
        body.update(temperature=1.0, thinking={'type': 'adaptive'}, output_config={'effort': params.get('thinkingEffort') or 'high'})
    elif params.get('thinkingType') == 'enabled':
        budget = params.get('thinkingBudget') or 10000
        body.update(temperature=1.0, thinking={'type': 'enabled', 'budget_tokens': budget})
        if body['max_tokens'] <= budget:
            body['max_tokens'] = budget + 8192
    elif isinstance(call.temperature, (int, float)):
        body['temperature'] = call.temperature
    return apply_anthropic_model_rules(body, params)


def read_stream(response) -> tuple[str, dict]:
    text, usage = '', {}
    for event in sse.data_lines(response):
        kind = event.get('type')
        if kind == 'error':
            raise error('PROVIDER_ERROR', sanitize((event.get('error') or {}).get('message') or event, 1000), 'anthropic')
        if kind == 'message_start':
            usage.update(((event.get('message') or {}).get('usage')) or {})
        elif kind == 'content_block_delta':
            delta = event.get('delta') or {}
            if delta.get('type') == 'text_delta':
                text += delta.get('text') or ''
        elif kind == 'message_delta':
            usage.update(event.get('usage') or {})
            if (event.get('delta') or {}).get('stop_reason'):
                usage['stop_reason'] = event['delta']['stop_reason']
    return text, usage


def generate(call: Call) -> Result:
    require_images_only(call)
    body = build_body(call)
    oauth = call.auth_mode == 'oauth'
    if oauth:
        try:
            token = refresh.refresh_if_needed('anthropic')['accessToken']
        except OAuthError as failure:
            raise from_oauth(failure, 'anthropic') from failure
    else:
        token = token_store.api_key('anthropic')
        if not token:
            raise error('NOT_CONNECTED', 'No API key available for anthropic', 'anthropic')
    refreshed = False
    while True:
        # A pasted sk-ant-oat key goes out as the OAuth token, as weboss does.
        sent_headers = oauth_headers(token) if oauth or token.startswith('sk-ant-oat') else key_headers(token)
        with transport.client(timeout(call.timeout_s)) as http, http.stream('POST', URL, json=body, headers=sent_headers) as response:
            if response.is_success:
                text, usage = read_stream(response)
                break
            status, detail = response.status_code, read_text(response)
        # Force refresh and retry once on 401, a second 401 marks reconnect: weboss has no retry on this path
        # (weboss gap 4, deviation 7), so it follows the Codex path.
        if status == 401 and oauth:
            if refreshed:
                raise from_oauth(refresh.mark_reconnect_required('anthropic'), 'anthropic')
            refreshed = True
            try:
                token = refresh.refresh_if_needed('anthropic', force=True)['accessToken']
            except OAuthError as failure:
                raise from_oauth(failure, 'anthropic') from failure
            continue
        raise error('PROVIDER_ERROR', sanitize(detail, 1000) or f'Anthropic{" OAuth" if oauth else ""} error {status}', 'anthropic', status)
    if usage.get('stop_reason') == 'refusal' and not text.strip():
        raise error('CONTENT_REFUSED', refusal_message('refusal'), 'anthropic')
    return Result(text=text, model=call.model, usage=usage)
