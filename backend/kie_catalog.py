"""The Kie.ai video models (reference/kie-video-catalog.json): each model's input fields as the docs define them, the
check of a person's values against them, and the input that is sent to Kie (local files uploaded first)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .common import APP_DIR, resolve_audio, resolve_image, resolve_video

DEFAULT_PATH = APP_DIR / 'reference' / 'kie-video-catalog.json'
PAGES = {'text', 'image', 'references', 'video-to-video', 'lipsync', 'upscale', 'extend', 'audio'}
TYPES = {'prompt', 'text', 'select', 'number', 'integer', 'bool', 'image', 'images', 'video', 'videos', 'audio', 'audios', 'json'}
MEDIA = {'image': resolve_image, 'video': resolve_video, 'audio': resolve_audio}
_cache: dict[str, tuple[float, list]] = {}


def path() -> Path:
    return Path(os.environ.get('QWEN_KIE_CATALOG') or DEFAULT_PATH)


def catalog() -> list[dict]:
    file = path()
    try:
        stamp = file.stat().st_mtime
    except OSError:
        return []
    cached = _cache.get(str(file))
    if not cached or cached[0] != stamp:
        data = json.loads(file.read_text(encoding='utf-8'))
        cached = (stamp, data['models'] if isinstance(data, dict) else data)
        _cache[str(file)] = cached
    return cached[1]


def entry(model_id: str) -> dict:
    for item in catalog():
        if item.get('id') == model_id:
            return item
    raise ValueError('This Kie.ai model is not available.')


def media_kind(field: dict) -> str | None:
    kind = field['type'].rstrip('s')
    return kind if kind in MEDIA else None


def _in_range(field: dict, value) -> bool:
    return (field.get('min') is None or value >= field['min']) and (field.get('max') is None or value <= field['max'])


def problems(item: dict, nested: bool = False) -> list[str]:
    """What is wrong with one catalog entry (the catalog test reports these)."""
    found = []
    name = item.get('id', '?')
    if not nested:
        for key in ('id', 'model', 'title', 'vendor', 'pages', 'fields', 'price', 'output'):
            if key not in item:
                found.append(f'{name}: no {key}')
        if item.get('id') != 'kie:' + str(item.get('model')):
            found.append(f'{name}: id is not "kie:" + model')
        if not item.get('pages') or set(item.get('pages', [])) - PAGES:
            found.append(f'{name}: unknown pages {sorted(set(item.get("pages", [])) - PAGES)}')
        if item.get('output') not in ('video', 'audio'):
            found.append(f'{name}: output must be video or audio')
    keys = [field.get('key') for field in item.get('fields', [])]
    if len(keys) != len(set(keys)):
        found.append(f'{name}: field keys repeat')
    for field in item.get('fields', []):
        where = f'{name}.{field.get("key")}'
        if field.get('type') not in TYPES:
            found.append(f'{where}: unknown type {field.get("type")}')
            continue
        if not field.get('label'):
            found.append(f'{where}: no label')
        if field['type'] == 'select':
            if not field.get('options'):
                found.append(f'{where}: no options')
            elif 'default' in field and field['default'] not in field['options']:
                found.append(f'{where}: default {field["default"]!r} not in options')
        if field['type'] in ('number', 'integer') and 'default' in field and not (
                isinstance(field['default'], (int, float)) and _in_range(field, field['default'])):
            found.append(f'{where}: default {field["default"]!r} outside {field.get("min")}..{field.get("max")}')
        if field['type'] == 'bool' and 'default' in field and not isinstance(field['default'], bool):
            found.append(f'{where}: default is not true or false')
        if field.get('item_fields'):
            found += problems({'id': where, 'model': '', 'fields': field['item_fields']}, nested=True)
        when = field.get('when')
        if when and (when.get('key') not in keys or not isinstance(when.get('in'), list)):
            found.append(f'{where}: when names no field of this model')
    price = item.get('price') or {}
    rates = price.get('per_second')
    for part in (rates, price.get('addon'), price.get('audio_rates')):
        if isinstance(part, dict) and 'by' in part and part['by'] not in keys:
            found.append(f'{name}: price by {part["by"]!r}, a field this model does not have')
    if isinstance(rates, dict) and not isinstance(rates.get('rate'), (int, float)) and not isinstance(rates.get('rates'), dict):
        found.append(f'{name}: price per_second needs rate or by + rates')
    for part, key in ((price.get('audio_rates'), 'key'), (price.get('image_extra'), 'key'), ((price.get('addon') or {}).get('when'), 'key')):
        if isinstance(part, dict) and part.get(key) not in keys:
            found.append(f'{name}: price names {part.get(key)!r}, a field this model does not have')
    if price.get('verified') and not rates:
        found.append(f'{name}: verified price without per_second')
    seconds = price.get('seconds_from')
    for source in seconds if isinstance(seconds, list) else [seconds] if seconds else []:
        if source not in ('input_video', 'input_audio', 'frames') and source not in keys:
            found.append(f'{name}: price seconds_from {source!r} is not a field')
        if source == 'frames' and not {'num_frames', 'frames_per_second'} <= set(keys):
            found.append(f'{name}: price seconds_from frames without num_frames and frames_per_second')
    return found


def shown(field: dict, values: dict) -> bool:
    when = field.get('when')
    if not when:
        return True
    other = values.get(when['key'])
    return other in when['in'] or str(other) in [str(option) for option in when['in']]


def _empty(value) -> bool:
    return value is None or value == '' or value == [] or value == {}


def validate(item: dict, values: dict) -> dict:
    """The person's values, checked against the model's fields. Empty and hidden fields are left out (some models
    refuse fields they do not use, even empty ones). Media stay Qwen ids here."""
    clean = {}
    fields = {field['key']: field for field in item['fields']}
    for field in item['fields']:
        key, kind, label = field['key'], field['type'], field.get('label') or field['key']
        value = values.get(key)
        if not shown(field, {**{k: f.get('default') for k, f in fields.items()}, **values}):
            continue
        if _empty(value) and field.get('required') and 'default' in field:
            value = field['default']
        if _empty(value):
            if field.get('required'):
                raise ValueError(f'{label} is required.')
            continue
        if kind in ('prompt', 'text'):
            if not isinstance(value, str):
                raise ValueError(f'{label} must be text.')
            if not value.strip():
                if field.get('required'):
                    raise ValueError(f'{label} is required.')
                continue
            if field.get('max_length') and len(value) > field['max_length']:
                raise ValueError(f'{label} is longer than {field["max_length"]} characters.')
        elif kind == 'select':
            match = next((option for option in field['options'] if option == value or str(option) == str(value)), None)
            if match is None:
                raise ValueError(f'Choose one of the {label} options.')
            value = match
        elif kind in ('number', 'integer'):
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f'{label} must be a number.') from None
            if kind == 'integer':
                if value != int(value):
                    raise ValueError(f'{label} must be a whole number.')
                value = int(value)
            if not _in_range(field, value):
                raise ValueError(f'{label} must be from {field.get("min")} to {field.get("max")}.')
        elif kind == 'bool':
            if not isinstance(value, bool):
                raise ValueError(f'{label} must be on or off.')
        elif kind in ('image', 'video', 'audio'):
            if not isinstance(value, str):
                raise ValueError(f'Add the {label.lower()} again.')
            MEDIA[kind](value)
        elif kind in ('images', 'videos', 'audios'):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError(f'Add the {label.lower()} again.')
            if field.get('max_items') and len(value) > field['max_items']:
                raise ValueError(f'{label}: up to {field["max_items"]}.')
            for one in value:
                MEDIA[media_kind(field)](one)
        elif kind == 'json':
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    raise ValueError(f'{label} is not valid JSON.') from None
            if field.get('max_items') and isinstance(value, list) and len(value) > field['max_items']:
                raise ValueError(f'{label}: up to {field["max_items"]}.')
            if field.get('item_fields'):
                if not isinstance(value, list) or not all(isinstance(one, dict) for one in value):
                    raise ValueError(f'{label} must be a list.')
                value = [validate({'fields': field['item_fields']}, one) for one in value]
                if not value:
                    if field.get('required'):
                        raise ValueError(f'{label} is required.')
                    continue
        clean[key] = value
    return clean


def local_media(item: dict, clean: dict) -> list[tuple[str, Path]]:
    """(field type, local file) of every media value, in field order."""
    found = []
    for field in item['fields']:
        kind = media_kind(field)
        if kind and field['key'] in clean:
            value = clean[field['key']]
            for one in value if isinstance(value, list) else [value]:
                found.append((field['type'], MEDIA[kind](one)))
    return found


def build_input(item: dict, clean: dict, upload) -> dict:
    """The "input" of createTask: every media value replaced by the public URL that upload(path) returns. Fields that
    only steer the form (ui_only, like the mode select) are not sent."""
    result = {}
    for field in item['fields']:
        key = field['key']
        if key not in clean or field.get('ui_only'):
            continue
        kind = media_kind(field)
        value = clean[key]
        if field['type'] == 'json' and field.get('item_fields'):
            value = [build_input({'fields': field['item_fields']}, one, upload) for one in value]
        elif kind:
            value = [upload(MEDIA[kind](one)) for one in value] if isinstance(value, list) else upload(MEDIA[kind](value))
        result[key] = value
    return result
