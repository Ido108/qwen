"""Per-provider request parameters (weboss server.js 2362-2484 and lib/anthropicModelRules.js)."""
from __future__ import annotations
import re

LEVELS = ('off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')


def normalize_reasoning(value) -> str:
    level = str(value or '').strip().lower()
    if not level or level == 'none':
        return 'off'
    return level if level in LEVELS else 'off'


def is_gemini3_text_model(model: str) -> bool:
    return bool(re.match(r'^gemini-(?:3|4)', str(model or '').strip(), re.I))


def gemini_thinking_config(model: str, reasoning) -> dict | None:
    level = normalize_reasoning(reasoning)
    if level == 'off':
        return None
    model = str(model or '')
    if is_gemini3_text_model(model):
        if level in ('max', 'xhigh'):
            return {'thinkingLevel': 'xhigh' if re.match(r'^gemini-4-(?:hydrogen|neon)(?:[.\-]|$)', model) else 'high'}
        return {'thinkingLevel': level}
    if '2.5-flash' in model:
        return {'thinkingBudget': {'minimal': 1024, 'low': 1024, 'medium': 8192, 'high': 24576, 'xhigh': 24576, 'max': 24576}.get(level) or 1024}
    if model == 'gemini-2.5-pro':
        return {'thinkingBudget': {'minimal': 1024, 'low': 1024, 'medium': 8192, 'high': 24576, 'xhigh': 32768, 'max': 32768}.get(level) or 8192}
    return None


def normalize_openai_model(model: str) -> str:
    return re.sub(r'^models/', '', str(model or '').strip().lower())


def openai_reasoning_effort(model: str, reasoning) -> str | None:
    level = normalize_reasoning(reasoning)
    m = normalize_openai_model(model)
    if m.startswith('gpt-6'):
        if level == 'off':
            return 'none' if re.match(r'^gpt-6(?:\.1-terra|-(?:sol|luna))', m) else None
        if level == 'minimal':
            return 'low'
        return level if level in ('low', 'medium', 'high', 'xhigh', 'max') else None
    numeric = re.search(r'gpt-5\.(\d+)', m)
    minor = int(numeric.group(1)) if numeric else None
    supports_none = minor is not None and minor >= 1
    supports_xhigh = minor is not None and minor >= 2
    supports_max = minor == 6
    if level == 'off':
        return 'none' if supports_none else None
    if level == 'minimal':
        return 'low' if supports_none else 'minimal'
    if level == 'xhigh':
        return 'xhigh' if supports_xhigh else 'high'
    if level == 'max':
        return 'max' if supports_max else 'xhigh' if supports_xhigh else 'high'
    return level if level in ('low', 'medium', 'high') else None


def supports_openai_text_verbosity(model: str) -> bool:
    return bool(re.match(r'^gpt-5(?:[.\-]|$)', normalize_openai_model(model)))


def supports_openai_chat_temperature(model: str, effort: str | None = '') -> bool:
    m = normalize_openai_model(model)
    if re.match(r'^o\d(?:[.\-]|$)', m) or re.match(r'^gpt-6(?:[.\-]|$)', m):
        return False
    if '-chat' in m:
        return True
    numeric = re.match(r'^gpt-5\.(\d+)(?:[.\-]|$)', m)
    if numeric:
        effort = str(effort or '').strip().lower()
        return (not effort or effort == 'none') if int(numeric.group(1)) <= 2 else False
    return not re.match(r'^gpt-5(?:[.\-]|$)', m)


def xai_reasoning_efforts(model: str) -> list[str]:
    m = str(model or '')
    if m == 'grok-4.3-latest':
        return ['none', 'low', 'medium', 'high']
    if m in ('grok-4.7', 'grok-4.7-build-fast', 'grok-4.6'):
        return ['low', 'medium', 'high', 'xhigh']
    if m == 'grok-4.5':
        return ['low', 'medium', 'high']
    return []


def xai_reasoning_effort(model: str, reasoning) -> str | None:
    efforts = xai_reasoning_efforts(model)
    if not efforts:
        return None
    level = normalize_reasoning(reasoning)
    can_disable = 'none' in efforts
    if level == 'off':
        return 'none' if can_disable else None
    if level in ('xhigh', 'max'):
        return 'xhigh' if 'xhigh' in efforts else 'high'
    if level in ('low', 'medium', 'high'):
        return level
    return 'none' if can_disable else None


# Models with adaptive thinking and effort instead of sampling or token budgets. claude-haiku-5-5 (moise) is added
# with the claude-opus-5 rule: thinking can be disabled only with the low, medium and high efforts.
EFFORT_MODEL_RULES = {
    'claude-fable-5-2': {'canDisableThinking': False},
    'claude-fable-5-1': {'canDisableThinking': False},
    'claude-fable-5': {'canDisableThinking': False},
    'claude-haiku-5-5': {'canDisableThinking': True, 'disabledEfforts': ['low', 'medium', 'high']},
    'claude-opus-5': {'canDisableThinking': True, 'disabledEfforts': ['low', 'medium', 'high']},
    'claude-opus-4-8': {'canDisableThinking': True},
    'claude-opus-4-7': {'canDisableThinking': True},
    'claude-sonnet-5': {'canDisableThinking': True},
}
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')


def is_anthropic_effort_model(model: str) -> bool:
    return str(model or '').strip().lower() in EFFORT_MODEL_RULES


def apply_anthropic_model_rules(body: dict, model_params: dict) -> dict:
    if not is_anthropic_effort_model(body.get('model')):
        return body
    rule = EFFORT_MODEL_RULES[str(body['model']).strip().lower()]
    for key in ('temperature', 'top_p', 'top_k'):
        body.pop(key, None)
    effort = model_params.get('thinkingEffort') if model_params.get('thinkingEffort') in EFFORTS else 'low'
    disabled = rule.get('disabledEfforts')
    can_disable = rule['canDisableThinking'] and (disabled is None or effort in disabled)
    body['thinking'] = {'type': 'adaptive'} if model_params.get('thinkingType') or not can_disable else {'type': 'disabled'}
    body['output_config'] = {'effort': effort}
    return body


def anthropic_thinking(model: str, reasoning) -> dict:
    level = normalize_reasoning(reasoning)
    if level == 'off':
        return {}
    if is_anthropic_effort_model(model):
        return {'thinkingType': 'adaptive', 'thinkingEffort': 'low' if level == 'minimal' else level}
    if 'opus-4-6' in str(model or '') or 'sonnet-4-6' in str(model or ''):
        return {'thinkingType': 'adaptive', 'thinkingEffort': 'max' if level == 'max' else 'high' if level == 'xhigh' else level}
    return {'thinkingType': 'enabled',
            'thinkingBudget': {'minimal': 5000, 'low': 5000, 'medium': 10000, 'high': 20000, 'xhigh': 40000, 'max': 40000}.get(level) or 10000}
