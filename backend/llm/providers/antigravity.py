"""Gemini and Claude through the Antigravity connection (weboss_llm.md 9.2 and 9.3; server.js 740-1100, 30470-30650,
40152-40300, lib/antigravityChat.js, lib/antigravityClaudeText.js)."""
from __future__ import annotations
import itertools
import json
import logging
import re
import threading
import uuid
import httpx
from .. import config, refresh, transport
from ..api import LlmError
from ..errors import NO_ANTIGRAVITY_MODEL_MESSAGE, OAuthError, is_safety_finish, refusal_message, sanitize
from .common import JSON_INSTRUCTION, Call, Result, error, from_oauth, gemini_user_parts, read_gemini_stream, read_text, timeout
from .gemini import must_stop, normalize_model_id, wrap

log = logging.getLogger(__name__)

WIRE_ALIASES = {
    'gemini-4-carbon': 'gemini-4-carbon-medium', 'gemini-4-carbon-low': 'gemini-4-carbon-low',
    'gemini-4-carbon-medium': 'gemini-4-carbon-medium', 'gemini-4-carbon-high': 'gemini-4-carbon-high',
    'gemini-4-hydrogen': 'gemini-4-hydrogen-medium', 'gemini-4-hydrogen-low': 'gemini-4-hydrogen-low',
    'gemini-4-hydrogen-medium': 'gemini-4-hydrogen-medium', 'gemini-4-hydrogen-high': 'gemini-4-hydrogen-high',
    'gemini-4-hydrogen-xhigh': 'gemini-4-hydrogen-xhigh',
    'gemini-4-neon': 'gemini-4-neon-medium', 'gemini-4-neon-low': 'gemini-4-neon-low',
    'gemini-4-neon-medium': 'gemini-4-neon-medium', 'gemini-4-neon-high': 'gemini-4-neon-high',
    'gemini-4-neon-xhigh': 'gemini-4-neon-xhigh',
    'gemini-4-argon': 'gemini-4-argon-medium', 'gemini-4-argon-low': 'gemini-4-argon-low',
    'gemini-4-argon-medium': 'gemini-4-argon-medium', 'gemini-4-argon-high': 'gemini-4-argon-high',
    'gemini-3.8-flash': 'gemini-3.8-flash-medium', 'gemini-3.8-flash-low': 'gemini-3.8-flash-low',
    'gemini-3.8-flash-medium': 'gemini-3.8-flash-medium', 'gemini-3.8-flash-high': 'gemini-3.8-flash-high',
    'gemini-3.7-flash': 'gemini-3.7-flash-medium', 'gemini-3.7-flash-low': 'gemini-3.7-flash-low',
    'gemini-3.7-flash-medium': 'gemini-3.7-flash-medium', 'gemini-3.7-flash-high': 'gemini-3.7-flash-high',
    'gemini-3.1-pro-preview': 'gemini-pro-agent', 'gemini-3.1-pro-low': 'gemini-3.1-pro-low',
}
_G4 = {'maxOutputTokens': 65536, 'rejectsZeroThinkingBudget': True}
WIRE_PROFILES = {
    **{f'gemini-4-{name}-{level}': _G4 for name in ('carbon', 'argon') for level in ('low', 'medium', 'high')},
    **{f'gemini-4-{name}-{level}': _G4 for name in ('hydrogen', 'neon') for level in ('low', 'medium', 'high', 'xhigh')},
    **{f'gemini-3.{v}-flash-{level}': {'maxOutputTokens': 65536} for v in (7, 8) for level in ('low', 'medium', 'high')},
    'gemini-3.8-flash-tiered': {'maxOutputTokens': 65536},
    'gemini-3.1-pro-low': {'maxOutputTokens': 65535},
    'gemini-pro-agent': {'maxOutputTokens': 65535},
}
ENUM_LOGICALS = {'MODEL_PLACEHOLDER_M16': 'gemini-3.1-pro-preview', 'MODEL_PLACEHOLDER_M36': 'gemini-3.1-pro-low'}
WIRE_FALLBACKS = {
    **{k: [v] for k, v in WIRE_ALIASES.items() if k.startswith('gemini-4-') or k.startswith('gemini-3.7-')},
    'gemini-3.8-flash': ['gemini-3.8-flash-medium', 'gemini-3.8-flash-tiered'],
    'gemini-3.8-flash-low': ['gemini-3.8-flash-low', 'gemini-3.8-flash-medium', 'gemini-3.8-flash-tiered'],
    'gemini-3.8-flash-medium': ['gemini-3.8-flash-medium', 'gemini-3.8-flash-tiered'],
    'gemini-3.8-flash-high': ['gemini-3.8-flash-high', 'gemini-3.8-flash-tiered'],
    'gemini-3.1-pro-preview': ['gemini-pro-agent'],
    'gemini-3.1-pro-low': ['gemini-3.1-pro-low'],
    'gemini-3.1-flash-lite': ['gemini-3.1-flash-lite'],
    'gemini-3-flash-preview': ['gemini-3-flash'],
}
TEXT_FALLBACKS = {
    'gemini-4-carbon': ['gemini-4-argon', 'gemini-3.8-flash', 'gemini-3-flash'],
    'gemini-4-hydrogen': ['gemini-4-carbon', 'gemini-4-argon', 'gemini-3.8-flash', 'gemini-3-flash'],
    'gemini-4-neon': ['gemini-4-hydrogen', 'gemini-4-carbon', 'gemini-4-argon', 'gemini-3.8-flash', 'gemini-3-flash'],
    'gemini-4-argon': ['gemini-3.8-flash', 'gemini-3-flash'],
    'gemini-3.8-flash': ['gemini-3-flash'],
    'gemini-3.7-flash': ['gemini-3.8-flash', 'gemini-3-flash'],
    'gemini-3-flash-preview': ['gemini-3-flash', 'gemini-3.8-flash'],
    'gemini-3-flash': ['gemini-3-flash-preview', 'gemini-3.8-flash'],
    'gemini-3.1-pro-preview': ['gemini-3.1-pro-low', 'gemini-3-flash', 'gemini-3-flash-preview', 'gemini-3.8-flash'],
    'gemini-3.1-pro-low': ['gemini-3-flash', 'gemini-3-flash-preview', 'gemini-3.8-flash'],
    'gemini-3.1-flash-lite': ['gemini-3-flash', 'gemini-3.8-flash'],
}
STREAM_PATH = '/v1internal:streamGenerateContent?alt=sse'
_project_counter = itertools.count()


# ---------------------------------------------------------------- logical model -> wire

def is_removed(model: str) -> bool:
    model = str(model or '')
    if re.match(r'^MODEL_', model, re.I):
        return model not in ENUM_LOGICALS
    return bool(re.match(r'^gemini-3\.[567]-flash(?:-(?:low|medium|high))?$|^gemini-2\.5-pro$', model))


def replace_removed(model: str) -> str:
    if model == 'gemini-3-pro-low':
        return 'gemini-3.1-pro-low'
    if not is_removed(model):
        return model
    level = re.search(r'-(low|medium|high)$', str(model))
    return 'gemini-3.8-flash' + (level.group(0) if level else '')


def base_model(model: str) -> str:
    raw = str(model or '').strip()
    normalized = raw if raw == 'gemini-3-flash' else normalize_model_id(raw)
    if re.match(r'^MODEL_', normalized, re.I) and normalized in ENUM_LOGICALS:
        return ENUM_LOGICALS[normalized]
    out = re.sub(r'^(gemini-3\.[78]-flash|gemini-4-argon|gemini-4-carbon)-(?:low|medium|high)$', r'\1', replace_removed(normalized))
    return re.sub(r'^(gemini-4-(?:hydrogen|neon))-(?:low|medium|high|xhigh)$', r'\1', out)


def fallback_chain(model: str) -> list[str]:
    normalized = base_model(model)
    seen = {normalized}
    out = []
    for entry in TEXT_FALLBACKS.get(normalized, ['gemini-3.8-flash']):
        entry = entry if entry == 'gemini-3-flash' else normalize_model_id(entry)
        if entry and entry not in seen and not is_removed(entry):
            seen.add(entry)
            out.append(entry)
    return out


def logical_for_wire(wire: str) -> str | None:
    raw = str(wire or '').strip()
    if raw in ENUM_LOGICALS:
        return ENUM_LOGICALS[raw]
    return next((logical for logical, w in WIRE_ALIASES.items() if w == raw), None)


def wire_candidates(model: str) -> list[str]:
    raw = replace_removed(str(model or '').strip())
    if re.match(r'^MODEL_', raw, re.I):
        logical = logical_for_wire(raw)
        found = [*(WIRE_FALLBACKS.get(logical, []) if logical else []), logical]
    else:
        normalized = replace_removed(normalize_model_id(raw))
        found = WIRE_FALLBACKS.get(normalized) or [WIRE_ALIASES.get(normalized), normalized]
    out: list[str] = []
    for entry in found:
        if entry and not re.match(r'^MODEL_', str(entry), re.I) and entry not in out:
            out.append(entry)
    return out


def wire_model(model: str) -> str:
    return (wire_candidates(model) or [str(model or '').strip()])[0]


def build_chain(model: str) -> list[str]:
    requested = str(model or 'gemini-3.8-flash').strip()
    primary = requested if requested == 'gemini-3-flash' else replace_removed(normalize_model_id(requested))
    chain = [primary, *fallback_chain(primary)]
    chain = [m for i, m in enumerate(chain) if m and m not in chain[:i]]
    seen, out = set(), []
    for entry in chain:
        key = '|'.join(wire_candidates(entry)) or entry
        if key not in seen:
            seen.add(key)
            out.append(entry)
    return out


def _normalize_level(value, fallback='low'):
    v = re.sub(r'\s+', '-', str(value or '').strip().lower().replace('_', '-'))
    if v in ('off', 'none', 'no-thinking', 'no-reasoning', 'disabled', 'disable', 'zero', 'minimal', 'min', 'minimum',
             'lowest', 'extra-low', 'extralow', 'm187'):
        return 'minimal'
    if v == 'low':
        return 'low'
    if v in ('medium', 'med', 'm20'):
        return 'medium'
    if v in ('high', 'max', 'm132', 'm133'):
        return 'high'
    if v in ('xhigh', 'x-high', 'extra-high', 'extrahigh', 'very-high'):
        return 'xhigh'
    return fallback


def thinking_level_options(model: str) -> list[str]:
    m = str(model or '').strip().lower()
    if re.match(r'^gemini-4-(?:hydrogen|neon)(?:[.\-]|$)', m):
        return ['low', 'medium', 'high', 'xhigh']
    if re.match(r'^gemini-4-(?:argon|carbon)(?:[.\-]|$)', m):
        return ['low', 'medium', 'high']
    if not re.match(r'^gemini-3(?:[.\-]|$)', m):
        return []
    if re.match(r'^gemini-3\.(?:7|8)-flash(?:[.\-]|$)', m) or re.match(r'^gemini-3\.1-pro(?:[.\-]|$)', m):
        return ['low', 'medium', 'high']
    return ['minimal', 'low', 'medium', 'high']


def default_thinking_level(model: str) -> str:
    m = str(model or '').strip().lower()
    if re.match(r'^gemini-4-(?:argon|carbon|hydrogen|neon)(?:[.\-]|$)', m) or re.match(r'^gemini-3\.[5-8]-flash(?:[.\-]|$)', m):
        return 'medium'
    if re.match(r'^gemini-3\.1-flash-lite(?:[.\-]|$)', m):
        return 'minimal'
    if re.match(r'^gemini-3(?:\.1)?-pro(?:[.\-]|$)', m) or re.match(r'^gemini-3-flash(?:[.\-]|$)', m):
        return 'high'
    return 'low'


def _level_for_model(value, model, fallback=None):
    options = thinking_level_options(model)
    if not options:
        return None
    requested = _normalize_level(value, None)
    if requested and requested in options:
        return requested
    if requested == 'minimal' and 'low' in options:
        return 'low'
    if requested == 'xhigh' and 'high' in options:
        return 'high'
    fb = _normalize_level(fallback, None)
    if fb and fb in options:
        return fb
    default = default_thinking_level(model)
    return default if default in options else options[0]


def model_thinking_level(model: str) -> str | None:
    raw = str(model or '').strip()
    logical = logical_for_wire(raw) if re.match(r'^MODEL_', raw, re.I) else normalize_model_id(raw)
    model_id = str(logical or raw).strip()
    match = re.match(r'^(?:gemini-3\.[78]-flash|gemini-4-argon|gemini-4-carbon)-(low|medium|high)$', model_id) or \
        re.match(r'^gemini-4-(?:hydrogen|neon)-(low|medium|high|xhigh)$', model_id)
    if match:
        return match.group(1)
    return {'gemini-3.1-pro-low': 'low', 'gemini-3.1-pro-preview': 'high'}.get(model_id)


def request_thinking_level(request: dict) -> str | None:
    thinking = (request.get('generationConfig') or {}).get('thinkingConfig') or {}
    level = str(thinking.get('thinkingLevel') or '').strip().lower()
    if thinking.get('thinkingBudget') == 0:
        return 'low'
    if level == 'max':
        return 'high'
    if level in ('off', 'none'):
        return 'minimal'
    return level if level in ('minimal', 'low', 'medium', 'high', 'xhigh') else None


def resolve_model_for_request(model: str, request: dict) -> str:
    raw = str(model or '').strip()
    normalized = raw if raw == 'gemini-3-flash' else replace_removed(normalize_model_id(raw or 'gemini-3.8-flash'))
    if not normalized or normalized == 'gemini-3-flash':
        return normalized
    if re.match(r'^MODEL_', normalized, re.I):
        return logical_for_wire(normalized) or normalized
    if re.match(r'^(?:gemini-3\.[78]-flash|gemini-4-argon|gemini-4-carbon)-(?:low|medium|high)$', normalized) or \
            re.match(r'^gemini-4-(?:hydrogen|neon)-(?:low|medium|high|xhigh)$', normalized) or normalized == 'gemini-3.1-pro-low':
        return normalized
    requested = request_thinking_level(request)
    if normalized in ('gemini-3.7-flash', 'gemini-3.8-flash', 'gemini-4-argon', 'gemini-4-carbon', 'gemini-4-hydrogen', 'gemini-4-neon'):
        options = thinking_level_options(normalized)
        level = requested if requested in options else 'low' if requested == 'minimal' else 'high' if requested == 'xhigh' \
            else default_thinking_level(normalized)
        return f'{normalized}-{level}'
    if normalized == 'gemini-3.1-pro-preview':
        return 'gemini-3.1-pro-low' if requested == 'low' else 'gemini-3.1-pro-preview'
    return normalized


def apply_request_profile(request: dict, logical: str, wire: str) -> dict:
    """weboss applyAntigravityTextRequestProfile: the level goes in thinkingConfig.thinkingLevel, the wire ceiling
    clamps maxOutputTokens, level and budget never travel together, and the labels are added."""
    generation = dict(request.get('generationConfig') or {})
    if re.match(r'^gemini-3\.(?:7|6)-flash(?:[.\-]|$)', str(logical or ''), re.I):
        for key in ('temperature', 'topP', 'topK'):
            generation.pop(key, None)
    if re.match(r'^gemini-(?:3|4)', str(logical or ''), re.I):
        generation.pop('candidateCount', None)
    previous = dict(generation.get('thinkingConfig') or {})
    level = _level_for_model(previous['thinkingLevel'], logical, default_thinking_level(logical)) if previous.get('thinkingLevel') else None
    previous.pop('thinkingLevel', None)
    if level:
        previous.pop('thinkingBudget', None)
    profile = WIRE_PROFILES.get(str(wire or '').strip())
    if profile:
        try:
            asked = int(generation.get('maxOutputTokens'))
        except (TypeError, ValueError):
            asked = 0
        generation['maxOutputTokens'] = min(asked, profile['maxOutputTokens']) if asked > 0 else profile['maxOutputTokens']
        if profile.get('rejectsZeroThinkingBudget') and isinstance(previous.get('thinkingBudget'), (int, float)) and previous['thinkingBudget'] < 1:
            previous.pop('thinkingBudget', None)
        thinking = {**previous, 'thinkingLevel': level} if level else previous
        if thinking:
            generation['thinkingConfig'] = thinking
        else:
            generation.pop('thinkingConfig', None)
    else:
        model_level = model_thinking_level(logical) or level
        if model_level:
            previous.pop('thinkingBudget', None)
            generation['thinkingConfig'] = {**previous, 'thinkingLevel': model_level}
        elif previous:
            generation['thinkingConfig'] = previous
        else:
            generation.pop('thinkingConfig', None)
    labels = dict(request.get('labels') or {})
    if re.match(r'^MODEL_', str(wire or ''), re.I):
        labels['model_enum'] = str(wire).strip()
    labels.setdefault('trajectory_id', str(uuid.uuid4()))
    labels.setdefault('last_step_index', '1')
    labels.setdefault('used_claude', 'false')
    labels.setdefault('used_claude_conservative', 'false')
    return {**request, 'generationConfig': generation, 'labels': labels}


def headers(access_token: str) -> dict:
    return {'Authorization': f'Bearer {access_token}', 'Content-Type': 'application/json', 'Accept': 'text/event-stream',
            'User-Agent': config.ANTIGRAVITY_TEXT_USER_AGENT, 'X-Goog-Api-Client': 'google-cloud-sdk vscode_cloudshelleditor/0.1',
            'Client-Metadata': config.ANTIGRAVITY_TEXT_CLIENT_METADATA}


def request_id(trajectory: str | None = None) -> str:
    return f'agent/{uuid.uuid4()}/{config.now_ms()}/{trajectory or uuid.uuid4()}/2'


def request_body(project: str, wire: str, request: dict) -> dict:
    body = {'project': project, 'model': wire,
            'request': request if request.get('sessionId') else {**request, 'sessionId': f'weboss-{uuid.uuid4()}'},
            'userAgent': config.ANTIGRAVITY_TEXT_BODY_USER_AGENT,
            'requestId': request_id((request.get('labels') or {}).get('trajectory_id'))}
    if config.ANTIGRAVITY_TEXT_REQUEST_TYPE:
        body['requestType'] = config.ANTIGRAVITY_TEXT_REQUEST_TYPE
    return body


# ---------------------------------------------------------------- endpoint loop

class Answer:
    """A finished upstream answer: the read stream (ok), or the status and body of a failure."""

    def __init__(self, status: int, ok: bool, text: str = '', usage: dict | None = None, body: str = ''):
        self.status, self.ok, self.text, self.usage, self.body = status, ok, text, usage or {}, body


def _post_stream(url: str, body: dict, access: str, call_timeout: float, reader) -> Answer:
    first = config.ANTIGRAVITY_TEXT_FIRST_ANSWER_MS / 1000
    with transport.client(timeout(call_timeout, first_answer=first)) as http:
        with http.stream('POST', url, json=body, headers=headers(access)) as response:
            if not response.is_success:
                return Answer(response.status_code, False, body=read_text(response))
            # The first-answer limit holds until the answer starts; the body reads with the call timeout
            # (httpcore reads the read timeout from the request extensions when the body read starts).
            response.request.extensions['timeout'] = timeout(call_timeout).as_dict()
            text, usage = reader(response)
            return Answer(response.status_code, True, text, usage)


def fetch_stream(body: dict, access: str, call_timeout: float, reader, max_attempts: int | None = None,
                 retry_delay_ms: int | None = None) -> Answer:
    """weboss fetchAntigravityCloudCodeStream over daily, sandbox, prod: a 429 after a 404 stays the 404; 502/503/504,
    403 and 404 move to the next endpoint; another 5xx retries the round after the delay; anything else is the answer."""
    max_attempts = max(1, config.ANTIGRAVITY_TEXT_MAX_RETRIES if max_attempts is None else max_attempts)
    retry_delay_ms = config.ANTIGRAVITY_TEXT_RETRY_DELAY_MS if retry_delay_ms is None else retry_delay_ms
    last: Answer | None = None
    for attempt in range(1, max_attempts + 1):
        retry_round = False
        not_found: Answer | None = None
        for base in config.ANTIGRAVITY_OAUTH['discoveryEndpoints']:
            try:
                answer = _post_stream(f'{base}{STREAM_PATH}', body, access, call_timeout, reader)
            except httpx.ReadTimeout:
                seconds = round(config.ANTIGRAVITY_TEXT_FIRST_ANSWER_MS / 1000)
                answer = Answer(504, False, body=f'No answer from {body.get("model")} in {seconds}s')
            except httpx.TransportError as failure:
                retry_round = True
                log.warning('[GEMINI-ANTIGRAVITY] endpoint %s network error: %s', base, sanitize(failure, 180))
                continue
            if answer.ok:
                return answer
            if answer.status == 429 and not_found:
                continue
            last = answer
            if answer.status == 404:
                not_found = answer
            if answer.status in (502, 503, 504):
                retry_round = True
                continue
            if answer.status in (403, 404):
                continue
            if answer.status >= 500 and attempt < max_attempts:
                retry_round = True
                break
            return answer
        if not_found:
            last = not_found
        if not retry_round:
            break
        if attempt < max_attempts and retry_delay_ms > 0:
            transport.sleep(retry_delay_ms / 1000)
    if last:
        return last
    raise error('PROVIDER_ERROR', 'All Antigravity Cloud Code endpoints failed', 'gemini')


def busy_retry_delay_ms(body: str) -> int | None:
    """The wait before the one retry of a busy model (HTTP 429), or None when the quota or capacity is gone."""
    text = str(body or '')
    lower = text.lower()
    delay = None
    match = re.search(r'retryDelay["\s:]+(\d+)', text, re.I) or re.search(r'retry.?after["\s:]+(\d+)', text, re.I)
    retry_in = re.search(r'Please retry in ([0-9.]+)(ms|s)\b', text, re.I)
    if match:
        delay = int(match.group(1)) * 1000
    elif retry_in:
        delay = round(float(retry_in.group(1)) * (1 if retry_in.group(2).lower() == 'ms' else 1000))
    if 'no capacity available' in lower or re.search(
            r'quota_exhausted|model_capacity_exhausted|model_capacity_exceeded|insufficient_g1_credits_balance|exhausted your capacity'
            r'|capacity exceeded|exhausted your daily quota|limit:\s*0(?!\d|\.\d)', lower) \
            or re.search(r'"quotaid"\s*:\s*"[^"]*(?:perday|daily)', lower) or (delay or 0) > 5 * 60_000:
        return None
    return min(delay or 3000, 10000)


# ---------------------------------------------------------------- the live catalog

CATALOG_TTL_MS = 10 * 60_000
CATALOG_RETRY_MS = 60_000
_catalog: dict[str, dict] = {}
_catalog_lock = threading.Lock()


def catalog(access: str | None, project: str | None) -> set[str] | None:
    """The wires the account can run (daily endpoint fetchAvailableModels). Fails open: None skips nothing."""
    if not access or not project:
        return None
    with _catalog_lock:
        cached = _catalog.get(project)
        if cached and config.now_ms() - cached['checkedAt'] < (CATALOG_TTL_MS if cached['wires'] is not None else CATALOG_RETRY_MS):
            return cached['wires']
    wires = None
    try:
        with transport.client(5) as http:
            response = http.post(f'{config.ANTIGRAVITY_OAUTH["discoveryEndpoints"][0]}/v1internal:fetchAvailableModels',
                                 headers=headers(access), json={'project': project})
        if not response.is_success:
            raise RuntimeError(f'HTTP {response.status_code}')
        models = response.json().get('models')
        if not isinstance(models, dict):
            raise RuntimeError('the answer has no model list')
        wires = {wire for wire, entry in models.items() if entry and entry.get('disabled') is not True}
    except (httpx.HTTPError, RuntimeError, ValueError, AttributeError) as failure:
        log.warning('[GEMINI-ANTIGRAVITY] Model catalog not read: %s', sanitize(failure, 180))
    with _catalog_lock:
        _catalog[project] = {'checkedAt': config.now_ms(), 'wires': wires}
    return wires


def block_reason(model: str, wires: set[str] | None) -> str | None:
    if is_removed(normalize_model_id(model)):
        return 'Google does not serve this model on Antigravity'
    if wires is None:
        return None
    base = base_model(model)
    candidates = [w for logical in (base, f'{base}-low', f'{base}-medium', f'{base}-high') for w in wire_candidates(logical)]
    if any(w in wires for w in candidates):
        return None
    if base.startswith('gemini-4-carbon'):
        return 'this Antigravity account has no Gemini 4 Carbon access (Google AI Ultra only)'
    if base.startswith('gemini-4-argon'):
        return 'this Antigravity account has no Gemini 4 Argon access (Google AI Ultra only)'
    return 'Google does not serve this model on Antigravity for this account'


def filter_chain(chain: list[str], wires: set[str] | None) -> list[str]:
    kept = [m for m in chain if not block_reason(m, wires)]
    if kept:
        return kept
    return ['gemini-3.8-flash'] if not block_reason('gemini-3.8-flash', wires) else []


# ---------------------------------------------------------------- Gemini on Antigravity

def _session(provider: str = 'gemini', force: bool = False) -> dict:
    try:
        return refresh.refresh_antigravity_if_needed(force)
    except OAuthError as failure:
        raise from_oauth(failure, provider) from failure


def _refresh_after_401(provider: str = 'gemini') -> dict | None:
    """A dead refresh token ends every attempt; any other refresh failure leaves the 401 as this attempt's result."""
    try:
        return refresh.refresh_antigravity_if_needed(force=True)
    except OAuthError as failure:
        if failure.code == 'OAUTH_RECONNECT_REQUIRED':
            raise from_oauth(failure, provider) from failure
        log.warning('[GEMINI-ANTIGRAVITY] Token refresh after 401 failed: %s', sanitize(failure, 180))
        return None


def base_request(call: Call) -> dict:
    generation: dict = {}
    if call.temperature is not None:
        generation['temperature'] = call.temperature
    generation['maxOutputTokens'] = call.max_tokens
    if call.params.get('thinkingConfig'):
        generation['thinkingConfig'] = dict(call.params['thinkingConfig'])
    if call.json_mode:
        generation['responseMimeType'] = 'application/json'
    return {'systemInstruction': {'parts': [{'text': call.system or ''}]},
            'contents': [{'role': 'user', 'parts': gemini_user_parts(call)}], 'generationConfig': generation}


def _gemini_once(call: Call, requested_model: str, attempts: list) -> Result:
    """weboss callGeminiAntigravityTextOnce: per wire, rotate over the project pool; 401 once -> forced refresh and the
    same project; 400 once (after the last project) -> drop thinkingConfig and the same wire; then the next wire."""
    tokens = _session()
    pool = tokens.get('projectsPool') if isinstance(tokens.get('projectsPool'), list) and tokens.get('projectsPool') else \
        ([tokens['projectId']] if tokens.get('projectId') else [])
    if not pool:
        raise error('PROVIDER_ERROR', 'Missing Antigravity project id. Reconnect Antigravity in Settings.', 'gemini')
    active = base_request(call)
    model = resolve_model_for_request(requested_model, active)
    wires = wire_candidates(model)
    start = next(_project_counter)
    dropped_thinking = refreshed = False
    last: LlmError | None = None
    wi = 0
    while wi < len(wires):
        wire = wires[wi]
        attempt_request = apply_request_profile(active, model, wire)
        same_wire_again = False
        pi = 0
        while pi < len(pool):
            project = pool[(start + pi) % len(pool)]
            try:
                answer = fetch_stream(request_body(project, wire, attempt_request), tokens['accessToken'], call.timeout_s, read_gemini_stream)
            except (LlmError, httpx.HTTPError, RuntimeError, ValueError) as failure:
                last = wrap(failure, 'gemini')
                attempts.append({'model': model, 'wire': wire, 'project': project, 'ok': False, 'error': sanitize(last, 300)})
                if pi < len(pool) - 1:
                    pi += 1
                    continue
                raise last
            if answer.ok:
                if not answer.text.strip():
                    finish = answer.usage.get('finishReason')
                    if is_safety_finish(finish):
                        raise error('CONTENT_REFUSED', refusal_message(finish), 'gemini')
                    raise error('PROVIDER_ERROR', f'Antigravity {wire}: empty response' + (f' (finish={finish})' if finish else ''), 'gemini')
                attempts.append({'model': model, 'wire': wire, 'project': project, 'ok': True})
                return Result(text=answer.text, model=model, wire_model=wire, usage=answer.usage)
            if answer.status == 401 and not refreshed:
                refreshed = True
                fresh = _refresh_after_401()
                if fresh and fresh.get('accessToken'):
                    tokens = fresh
                    continue
            last = error('PROVIDER_ERROR', sanitize(answer.body, 1000) or f'Gemini Antigravity error {answer.status}', 'gemini', answer.status)
            last.body = answer.body
            attempts.append({'model': model, 'wire': wire, 'project': project, 'ok': False, 'status': answer.status,
                             'error': sanitize(last, 300)})
            if pi < len(pool) - 1:
                pi += 1
                continue
            if answer.status == 400 and not dropped_thinking and (active.get('generationConfig') or {}).get('thinkingConfig'):
                dropped_thinking = True
                active = {**active, 'generationConfig': {k: v for k, v in active['generationConfig'].items() if k != 'thinkingConfig'}}
                log.warning('[GEMINI-ANTIGRAVITY] Retrying %s wire=%s without thinkingConfig after HTTP 400', model, wire)
                same_wire_again = True
                break
            if wi >= len(wires) - 1:
                raise last
            break
        if not same_wire_again:
            wi += 1
    raise last or error('PROVIDER_ERROR', 'Gemini Antigravity text attempt failed before streaming', 'gemini')


def call_gemini(call: Call) -> Result:
    thinking = call.params.get('thinkingConfig')
    requested = resolve_model_for_request(call.model, {'generationConfig': {'thinkingConfig': thinking} if thinking else {}})
    try:
        account = refresh.refresh_antigravity_if_needed()
    except OAuthError as failure:
        if failure.code in ('OAUTH_RECONNECT_REQUIRED', 'NOT_CONNECTED'):
            raise from_oauth(failure, 'gemini') from failure
        account = None
    chain = filter_chain(build_chain(requested), catalog((account or {}).get('accessToken'), (account or {}).get('projectId')))
    if not chain:
        raise error('PROVIDER_ERROR', NO_ANTIGRAVITY_MODEL_MESSAGE, 'gemini')
    attempts: list = []
    last: LlmError | None = None
    for index, model in enumerate(chain):
        try:
            result = _gemini_once(call, model, attempts)
            result.attempts = attempts
            return result
        except (LlmError, httpx.HTTPError, RuntimeError, ValueError) as failure:
            last = wrap(failure, 'gemini')
            if must_stop(last):
                last.attempts = attempts
                raise last
            if index < len(chain) - 1:
                log.warning('[GEMINI-ANTIGRAVITY] falling back %s -> %s: %s', model, chain[index + 1], sanitize(last, 240))
    # The stream route's one busy retry: the last answer was a 429 that names a short wait.
    if last is not None and getattr(last, 'status', None) == 429:
        delay = busy_retry_delay_ms(getattr(last, 'body', '') or str(last))
        if delay is not None:
            transport.sleep(delay / 1000)
            try:
                result = _gemini_once(call, chain[-1], attempts)
                result.attempts = attempts
                return result
            except (LlmError, httpx.HTTPError, RuntimeError, ValueError) as failure:
                last = wrap(failure, 'gemini')
    last.attempts = attempts
    raise last


# ---------------------------------------------------------------- Claude on Antigravity

CHAT_MODELS = {'claude-opus-5-5': {'levels': ['low', 'medium', 'high'], 'maxOutputTokens': 128000},
               'claude-sonnet-5-5': {'levels': ['low', 'medium', 'high'], 'maxOutputTokens': 128000}}
CLAUDE_FALLBACK = {'model': 'gemini-3.8-flash', 'wire': 'gemini-3.8-flash-medium', 'maxOutputTokens': 65536}
CLAUDE_RETRY_MS = 30 * 60_000
_claude_quota: dict[str, dict] = {}


def is_chat_model(model: str) -> bool:
    return str(model or '').strip().lower() in CHAT_MODELS


def chat_wire(model: str, effort) -> str:
    model_id = str(model or '').strip().lower()
    levels = CHAT_MODELS.get(model_id, {}).get('levels', ['low', 'medium', 'high'])
    level = str(effort or '').strip().lower()
    return f'{model_id}-{level if level in levels else "high" if level in ("xhigh", "max") else levels[0]}'


def chat_output_tokens(model: str, requested) -> int:
    ceiling = CHAT_MODELS.get(str(model or '').strip().lower(), {}).get('maxOutputTokens', 128000)
    budget = int(requested or 0) or ceiling
    return min(1024 if budget <= 1024 else budget + 16000, ceiling)


def quota_reset_ms(message: str) -> int:
    match = re.search(r'Resets in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?', str(message or ''), re.I)
    if not match or not any(match.groups()):
        return 0
    h, m, s = (int(x or 0) for x in match.groups())
    return (h * 3600 + m * 60 + s) * 1000


_THINK_BLOCK = re.compile(r'<(?:antml:)?invoke\s+name="think"\s*>[\s\S]*?(?:</(?:antml:)?invoke>|$)', re.I)
_EMPTY_CALLS = re.compile(r'<(?:antml:)?function_calls>\s*</(?:antml:)?function_calls>', re.I)


def strip_leaked_thinking(text: str) -> str:
    """Claude on Antigravity sometimes writes its reasoning as a fake think tool call inside the text."""
    if not re.search(r'<(?:antml:)?invoke\s+name="think"', text or '', re.I):
        return text
    return _EMPTY_CALLS.sub('', _THINK_BLOCK.sub('', text)).strip()


def _read_chat(response: httpx.Response) -> tuple[str, dict]:
    text, usage = read_gemini_stream(response)
    return strip_leaked_thinking(text), usage


def _claude_wire(call: Call, wire: str | None = None, model: str | None = None, max_tokens: int | None = None) -> Result:
    """lib/antigravityChat.js callWire: up to 3 attempts; 401 once -> forced refresh; 429 "Resets in Ns" with N <= 30
    -> wait N+1 s; an empty answer with a safety finish is a refusal."""
    use_wire = wire or chat_wire(call.model, call.reasoning)
    generation = {'maxOutputTokens': chat_output_tokens(call.model, call.max_tokens)}
    if isinstance(call.temperature, (int, float)):
        generation['temperature'] = call.temperature
    if max_tokens and generation['maxOutputTokens'] > max_tokens:
        generation['maxOutputTokens'] = max_tokens
    if wire and call.json_mode:
        generation['responseMimeType'] = 'application/json'
    system = call.system + (JSON_INSTRUCTION if call.json_mode and not wire else '')
    request: dict = {'contents': [{'role': 'user', 'parts': gemini_user_parts(call)}]}
    if system:
        request['systemInstruction'] = {'parts': [{'text': system}]}
    request['generationConfig'] = generation
    session = _session('anthropic')
    refreshed = False
    last: LlmError | None = None
    attempt = 0
    while attempt < 3:
        body = {'project': session.get('projectId'), 'model': use_wire, 'request': {**request, 'sessionId': f'chat-{uuid.uuid4()}'},
                'requestType': 'agent', 'userAgent': 'antigravity', 'requestId': request_id()}
        answer = fetch_stream(body, session['accessToken'], call.timeout_s, _read_chat, max_attempts=1)
        if answer.ok:
            if answer.text:
                return Result(text=answer.text, model=model or call.model, wire_model=use_wire, usage=answer.usage)
            finish = answer.usage.get('finishReason')
            if is_safety_finish(finish):
                raise error('CONTENT_REFUSED', refusal_message(finish), 'anthropic')
            raise error('PROVIDER_ERROR', f'Antigravity {use_wire}: empty response' + (f' (finish={finish})' if finish else ''), 'anthropic')
        message = answer.body
        try:
            message = (json.loads(answer.body).get('error') or {}).get('message') or answer.body
        except (ValueError, AttributeError):
            pass
        last = error('PROVIDER_ERROR', f'Antigravity {use_wire} HTTP {answer.status}: {sanitize(message, 300)}', 'anthropic', answer.status)
        if answer.status == 401 and not refreshed:
            refreshed = True
            session = _session('anthropic', force=True)
            continue
        if answer.status != 429:
            break
        reset = re.search(r'Resets in (\d+)s', str(message), re.I)
        if not reset or int(reset.group(1)) > 30:
            break
        transport.sleep(int(reset.group(1)) + 1)
        attempt += 1
    raise last or error('PROVIDER_ERROR', f'Antigravity {use_wire}: no endpoint answered', 'anthropic')


def call_claude(call: Call, allow_fallback: bool = True) -> Result:
    """lib/antigravityChat.js streamAntigravityChat: Claude, else Gemini 3.8 Flash on the same account; a 429 quota
    answer pauses Claude for this project."""
    session = _session('anthropic')
    quota = _claude_quota.setdefault(str(session.get('projectId') or 'default'), {'pausedUntil': 0, 'exhausted': False})

    def run_fallback(reason: str, exhausted: bool) -> Result:
        if not allow_fallback:
            raise error('PROVIDER_ERROR', f'Configured Antigravity model unavailable: {reason}', 'anthropic')
        log.warning('[ANTIGRAVITY-CLAUDE] %s %s; answering with %s', chat_wire(call.model, call.reasoning), reason, CLAUDE_FALLBACK['model'])
        result = _claude_wire(call, wire=CLAUDE_FALLBACK['wire'], model=CLAUDE_FALLBACK['model'], max_tokens=CLAUDE_FALLBACK['maxOutputTokens'])
        result.fallback = {'sourceModel': call.model, 'targetModel': CLAUDE_FALLBACK['model'], 'reason': 'quota' if exhausted else 'provider_error'}
        result.provider = 'gemini'
        return result

    if config.now_ms() < quota['pausedUntil']:
        return run_fallback('quota exhausted until its reset', quota['exhausted'])
    try:
        result = _claude_wire(call)
        quota['exhausted'] = False
        return result
    except (LlmError, httpx.HTTPError, RuntimeError, ValueError) as failure:
        failure = wrap(failure, 'anthropic')
        if failure.code in ('CONTENT_REFUSED', 'OAUTH_RECONNECT_REQUIRED', 'NOT_CONNECTED'):
            raise
        exhausted = False
        if getattr(failure, 'status', None) == 429:
            reset = quota_reset_ms(str(failure))
            exhausted = bool(re.search(r'quota', str(failure), re.I)) or reset > 60_000
            quota['pausedUntil'] = config.now_ms() + (min(reset or CLAUDE_RETRY_MS, CLAUDE_RETRY_MS) if exhausted else max(reset, 60_000))
            if exhausted:
                quota['exhausted'] = True
        return run_fallback(f'failed ({str(failure)[:120]})', exhausted)


def reset_for_tests() -> None:
    _claude_quota.clear()
    with _catalog_lock:
        _catalog.clear()
