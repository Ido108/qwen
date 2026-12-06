"""Playbooks: the hidden house instructions (design 9.1). Markdown files in backend/director/playbooks/ with a JSON
header between `<!--config` and `-->`, then `## ` sections that briefs.py cuts out by name. general.md is loaded first;
a format playbook adds its sections, and a section it repeats replaces the general one. The header drives code too.
Never sent to the browser or any API."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / 'playbooks'
FORMATS = ('music_clip', 'podcast_interview', 'dialogue_scene', 'cartoon_scene', 'story_ad')
SECTIONS = ('Role', 'What this format is', 'Story and structure', 'Shots', 'Cast, voices and lip sync',
            'Prompt format', 'Hard limits', 'Checklist')
_HEADER = re.compile(r'\A\s*<!--config\s*(\{.*?\})\s*-->', re.S)


@dataclass(frozen=True)
class Playbook:
    name: str
    config: dict
    sections: dict[str, str]
    version: int
    versions: dict[str, int] = field(default_factory=dict)   # {'general': n, '<format>': m}: goes into step hashes

    def section(self, *names: str) -> str:
        return '\n\n'.join(f'## {name}\n{self.sections[name]}' for name in names if self.sections.get(name))

    def shots_for(self, seconds: float) -> tuple[int, int]:
        """(fewest, most) shots for a part of that length (header `shots_by_length`: [from, to, fewest, most])."""
        for low, high, fewest, most in self.config['shots_by_length']:
            if low <= seconds < high:
                return fewest, most
        return tuple(self.config['shots_by_length'][-1][2:4])


def _parse(text: str) -> tuple[dict, dict[str, str]]:
    match = _HEADER.match(text)
    if not match:
        raise ValueError('A playbook starts with its <!--config {...} --> header.')
    config = json.loads(match[1])
    sections, name = {}, None
    for line in text[match.end():].splitlines():
        heading = re.match(r'^## (.+?)\s*$', line)
        if heading:
            name = heading[1]
            sections[name] = []
        elif name:
            sections[name].append(line)
    return config, {k: '\n'.join(v).strip() for k, v in sections.items()}


@lru_cache(maxsize=None)
def _read(name: str) -> tuple[dict, dict[str, str]]:
    return _parse((FOLDER / f'{name}.md').read_text(encoding='utf-8'))


def load(name: str) -> Playbook:
    """general plus the named format ('general' alone for steps that run before the format is known)."""
    general_config, general_sections = _read('general')
    if name == 'general':
        return Playbook('general', general_config, general_sections, general_config['version'],
                        {'general': general_config['version']})
    if name not in FORMATS:
        raise ValueError(f'Unknown playbook {name}')
    config, sections = _read(name)
    merged = dict(general_config)
    for key, value in config.items():
        merged[key] = {**merged[key], **value} if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return Playbook(name, merged, {**general_sections, **sections}, config['version'],
                    {'general': general_config['version'], name: config['version']})
