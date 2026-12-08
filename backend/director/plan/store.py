"""Reading and writing the project files the planning steps use.

A step gets `p`, the Project of backend.director.project. Planning needs only its folder: `p.root` (or `p.dir`).
Every read goes through here, so Ido's edits (plan/edits.json) are applied the same way each time a step reads.
"""
from __future__ import annotations
import json
from pathlib import Path
from ..schemas import Cast, ChatMessage, Edits, Input, Section
from ..steps.base import canonical_json, sha256_bytes, sha256_file
from .parts import designed


def root(p) -> Path:
    return Path(getattr(p, 'root', None) or getattr(p, 'dir'))


def path(p, rel: str) -> Path:
    return root(p) / rel


def exists(p, rel: str) -> bool:
    return path(p, rel).is_file()


def load(p, rel: str, model=None, default=None):
    file = path(p, rel)
    if not file.is_file():
        return default
    data = json.loads(file.read_text(encoding='utf-8'))
    return model.model_validate(data) if model else data


def save(p, rel: str, data) -> Path:
    from ...common import write_json
    file = path(p, rel)
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json(file, data.model_dump(by_alias=True, mode='json') if hasattr(data, 'model_dump') else data)
    return file


# Options only the render reads: changing the video model must not plan the piece again (cast, design, story).
RENDER_ONLY = ('ref_model', 't2v_model', 'image_model', 'quality', 'steps')
LEGACY = {'on': False}      # pipeline.py compares a stored hash made before RENDER_ONLY existed


def file_hash(p, rel: str) -> str:
    if rel != 'input.json' or LEGACY['on']:
        return sha256_file(path(p, rel))
    data = load(p, rel)
    options = {k: v for k, v in (data.get('options') or {}).items() if k not in RENDER_ONLY}
    if options.get('technique') == 'reference':
        del options['technique']    # the default: a project saved before the option existed keeps its plan
    return sha256_bytes(canonical_json({**data, 'options': options}).encode())


def hashes(p, rels) -> dict[str, str | None]:
    """The input part of a step hash: the content hash of each file it reads (None when absent)."""
    return {rel: file_hash(p, rel) if exists(p, rel) else None for rel in rels}


def input_of(p) -> Input:
    return load(p, 'input.json', Input)


def edits_of(p) -> Edits:
    return load(p, 'plan/edits.json', Edits) or Edits()


def has_audio(p) -> bool:
    return input_of(p).audio is not None


def pending_notes(p, part: int | None = None) -> list[str]:
    """Notes from the user that a writing call has not used yet: the whole-piece notes, plus the notes of one part."""
    return [message.text for message in pending_messages(p, part)]


def pending_messages(p, part: int | None = None) -> list[ChatMessage]:
    file = path(p, 'chat.jsonl')
    if not file.is_file():
        return []
    notes = []
    for line in file.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        message = ChatMessage.model_validate_json(line)
        if message.role != 'user' or message.applied_in:
            continue
        if message.parts is None or (part is not None and part in message.parts):
            notes.append(message)
    return notes


def sections_of(p) -> list[Section]:
    """Ido's sections when he changed them, else the structure step's."""
    edited = edits_of(p).sections
    if edited is not None:
        return edited
    structure = load(p, 'analysis/structure.json')
    return [Section.model_validate(s) for s in (structure or {}).get('sections', [])]


def cast_of(p, picks: bool = True) -> Cast | None:
    """plan/cast.json with the auto-picked designs (plan/designs.json, as `design:<job id>` references) and Ido's cast
    edits on top. With create_characters the picked design replaces the given picture, and a design reference no longer
    carries the People person; `picks=False` gives the cast with the given pictures."""
    cast = load(p, 'plan/cast.json', Cast)
    if cast is None:
        return None
    data = load(p, 'input.json', Input)
    create = bool(data and data.options.create_characters)
    designs = (load(p, 'plan/designs.json') or {}).get('characters', {}) if picks else {}
    edits = edits_of(p).cast
    for character in cast.characters:
        picked = (designs.get(character.id) or {}).get('picked')
        if picked and (create or not character.reference.image_ids):
            character.reference.image_ids = [f'design:{picked["job_id"]}']
        edit = edits.get(character.id)
        if not edit:
            continue
        for key in edit.model_fields_set - {'image_ids', 'height_px'}:
            setattr(character, key, getattr(edit, key))
        if 'image_ids' in edit.model_fields_set:
            character.reference.image_ids = list(edit.image_ids or [])
    stamp = max((c.reference.stamp or 0 for c in cast.characters), default=0)
    # a picture Ido picked for a created character is numbered in the lineup like a design; a People photo he picked
    # still carries its person (the rules for real people hold)
    picked_by_hand = {cid for cid, e in edits.items() if 'image_ids' in e.model_fields_set and e.image_ids}
    for character in (c for c in cast.characters if create and (designed(c) or c.id in picked_by_hand)):
        if designed(character):
            character.reference.person_id = None
        if character.on_screen and character.reference.stamp is None:
            stamp += 1
            character.reference.stamp = stamp
    return cast
