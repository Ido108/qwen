"""Per part choices that code makes before writing (design 10.5, 10.6): who lip syncs, which audio guide, which engine
and which reference mode. Deterministic, so the timing, write and compose steps compute the same answer."""
from __future__ import annotations
import re
from ..schemas import Cast, Character, GridPart

LIPSYNC_SHARE = 0.5            # the lip-sync character speaks more than half of the part's voiced seconds
REAL = ('real_person',)
# The brief asks for a clip without singing (checked first: "no lip sync" also holds the words "lip sync").
NO_SING_REQUEST = re.compile(r'\b(no|without|not) (any |a )?(lip[- ]?sync\w*|singing|performance)\b|\babstract\b|'
                             r'\b(no ?one|nobody) sings\b|(בלי|ללא) (ליפ ?סינק|שירה)|אבסטרקט|אף אחד לא שר', re.I)
SING_REQUEST = re.compile(r'\b(lip[- ]?sync\w*|sings? to (the )?camera|singing to (the )?camera)\b|'
                          r'ליפ ?סינק|שר(ה)? למצלמה', re.I)


def with_pictures(cast: Cast, pictures: dict) -> Cast:
    """The cast as one part shows it: a character with a picture of its own in this part (ScriptPart.pictures)
    uses that picture, and its wardrobe and identity marks when the picture changes them."""
    if not pictures:
        return cast
    characters = []
    for c in cast.characters:
        own = pictures.get(c.id)
        if own:
            update = {'reference': c.reference.model_copy(update={'image_ids': [own.image_id], 'person_id': None})}
            if own.wardrobe is not None:
                update['wardrobe'] = own.wardrobe
            if own.identity_marks is not None:
                update['identity_marks'] = own.identity_marks
            c = c.model_copy(update=update)
        characters.append(c)
    return cast.model_copy(update={'characters': characters})


def referenced(character: Character) -> bool:
    return bool(character.reference.image_ids or character.reference.person_id)


def designed(character: Character) -> bool:
    """The character's picture is a design made by the design step, not a photo."""
    ids = character.reference.image_ids
    return bool(ids) and ids[0].startswith('design:')


def voiced_seconds(part: GridPart, music: bool) -> dict[str, float]:
    """Voiced seconds per speaker id inside the part; in songs only lead lines count."""
    seconds: dict[str, float] = {}
    for line in part.lines:
        if not line.speaker or (music and line.voice not in ('lead', 'both')):
            continue
        overlap = max(0.0, min(line.at + line.dur, (part.end - part.start)) - max(line.at, 0.0))
        seconds[line.speaker] = seconds.get(line.speaker, 0.0) + overlap
    return seconds


def _dominant(part: GridPart, cast: Cast, music: bool) -> tuple[str | None, str | None, float]:
    """(character, speaker, seconds) of the speaker of more than half of the voiced seconds, mapped to an on-screen
    character."""
    seconds = voiced_seconds(part, music)
    total = sum(seconds.values())
    if not total:
        return None, None, 0.0
    speaker = max(seconds, key=seconds.get)
    char = cast.speaker_map.get(speaker)
    on_screen = {c.id for c in cast.characters if c.on_screen}
    if seconds[speaker] / total <= LIPSYNC_SHARE or char not in on_screen:
        return None, None, 0.0
    return char, speaker, seconds[speaker]


def lipsync_plan(parts: list[GridPart], cast: Cast, option: str, default: str, music: bool,
                 coverage: dict[int, dict] | None = None, amount: str = 'full') -> dict[int, tuple[str, str] | None]:
    """{part index: (character, speaker) or None}. `option` is input.options.lipsync; `auto` takes the playbook default.
    Songs: every sung part where one on-screen lead sings most of the lead lines (amount 'full'), or a third of them,
    those where one lead dominates most (amount 'some'); backing (choir) lines never count. Speech: a part whose visible face is
    the speaker alone (a C or D setup) and who speaks most of it."""
    mode = default if option == 'auto' else option
    plan: dict[int, tuple[str, str] | None] = {p.index: None for p in parts}
    if mode == 'none':
        return plan
    if music:
        sung = [p for p in parts if p.kind == 'sung']
        ranked = sorted(((s, p.index, c, sp) for p in sung for c, sp, s in [_dominant(p, cast, True)] if c),
                        key=lambda row: (-row[0], row[1]))
        for _, index, char, speaker in (ranked if amount == 'full' else ranked[:len(sung) // 3]):
            plan[index] = (char, speaker)
        return plan
    for part in parts:
        cover = (coverage or {}).get(part.index) or {}
        setup = cover.get('setup') or ''
        char, speaker, _ = _dominant(part, cast, False)
        if char and setup[:1] in ('C', 'D') and cover.get('speaker_visible') == char:
            plan[part.index] = (char, speaker)
    return plan


def audio_source(lipsync: tuple[str, str] | None, music: bool, no_audio_model: bool = False) -> str:
    """10.6 (no_stems.md): the lip-sync speaker's own lines (`speaker:<S>`); else the music between the voices in a song
    and silence in speech. A project without audio in voice_mode model has no guide at all (the render step sends
    none); 'silence' keeps the field valid."""
    if no_audio_model:
        return 'silence'
    if lipsync:
        return f'speaker:{lipsync[1]}'
    return 'music' if music else 'silence'


def engine_for(cast_ids: list[str], cast: Cast) -> str:
    by_id = {c.id: c for c in cast.characters}
    return 'ref2va' if any(referenced(by_id[c]) for c in cast_ids if c in by_id) else 't2v'


def reference_mode(cast_ids: list[str], cast: Cast, option: str, playbook_mode: str,
                   real_photo_images: set[str] = frozenset()) -> str:
    """auto: separate pictures when a referenced character of the part is a real person, else the playbook's mode."""
    if option != 'auto':
        return option
    by_id = {c.id: c for c in cast.characters}
    for cid in cast_ids:
        c = by_id.get(cid)
        if c and referenced(c) and not designed(c) and (c.kind in REAL or c.reference.person_id
                                                        or set(c.reference.image_ids) & set(real_photo_images)):
            return 'separate'
    return playbook_mode
