"""The final prompt of a part (design 11.3): the style prefix, the writer prompt with its tokens replaced, the suffix.

Lineup modes: the first {C1} becomes "Kai (number 1 in @Image1, the man with ...)", later mentions stay "Kai", and
image_labels is ["characters"], so the server's image_mentions makes "the characters from Image 1" and ref2va_prompt
turns that into <Subject 1>. Separate mode: the first {C2} becomes "Dana (@Image2)" with one label per picture.
The parenthesis before every @Image keeps the backend's "the <label> from Image N" regex away from the writer's words.
"""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass, field
from ..schemas import Cast, Character, ScriptPart
from .parts import referenced
from .validators import TOKEN, heard_lines

STAMP_SUFFIX = ('The numbered red name stamps in the reference picture are only labels: never show them, no text on '
                'screen.')
LINEUP_MODES = ('leads_lineup', 'part_cast_lineup')


@dataclass(frozen=True)
class RefSet:
    """The reference picture(s) of a part. `characters` are cast ids in picture order: the stamp order of a lineup, or
    one face per character in the separate mode. `files` and `hash` are the planning names; the render package makes
    the pictures (lineup.py) and uploads them."""
    mode: str
    characters: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    hash: str = ''


def noun(character: Character) -> str:
    if character.kind in ('cartoon', 'invented') and character.gender == 'unknown':
        return 'character'
    return {'male': 'man', 'female': 'woman'}.get(character.gender, 'person')


def short_description(character: Character) -> str:
    """"the man with a thick dark brown beard in an orange hoodie": the identity marks and the wardrobe, no names."""
    text = f'the {noun(character)}'
    if character.identity_marks:
        text += ' with ' + ' and '.join(character.identity_marks[:2])
    if character.wardrobe:
        # the reference picture shows the outfit: its first sentence names it; later sentences (other scenes, a
        # change of clothes) only pull those clothes into every shot
        text += f' in {first_sentence(character.wardrobe)}'
    return re.sub(r'[(){}@]', ' ', text).strip()


def first_sentence(text: str) -> str:
    return re.split(r'(?<=[.!?])\s+', text.strip(), maxsplit=1)[0].rstrip('.')


def full_description(character: Character) -> str:
    bits = [b for b in (character.age, character.look, ', '.join(character.identity_marks), character.wardrobe) if b]
    return re.sub(r'[(){}@]', ' ', ', '.join(bits)).strip() or short_description(character)


def marks_sentence(characters: list[Character]) -> str:
    """"In every shot Kai keeps the thick dark brown beard; Tal keeps the blond mustache.\""""
    bare = lambda mark: re.sub(r'^(a|an|the)\s+', '', mark.strip(), flags=re.I)
    marks = [f'{c.name} keeps the {" and the ".join(map(bare, c.identity_marks))}' for c in characters
             if c.identity_marks]
    return f'In every shot {"; ".join(marks)}. ' if marks else ''


def style_prefix(cast: Cast, refs: RefSet) -> str:
    """The clip3 STYLE pattern, composed from the cast: one style for everyone in a lineup, the identity marks of each
    referenced character, grown adults."""
    by_id = {c.id: c for c in cast.characters}
    people = [by_id[c] for c in refs.characters if c in by_id]
    text = ''
    if refs.mode in LINEUP_MODES and people:
        text += ('Every shot and every character, including the side characters and the crowd, is in exactly the same '
                 'style as the reference picture (@Image1). ')
    text += marks_sentence(people)
    if people:
        text += 'Everyone is a grown adult with an adult face and build, never boyish. '
    return text


def replace_tokens(prompt: str, cast: Cast, refs: RefSet) -> str:
    by_id = {c.id: c for c in cast.characters}
    seen: set[str] = set()

    def token(match: re.Match) -> str:
        cid = match[1]
        character = by_id.get(cid)
        if character is None:
            raise ValueError(f'{{{cid}}} is not in the cast')
        if cid in seen:
            return character.name
        seen.add(cid)
        if referenced(character) and cid in refs.characters:
            n = refs.characters.index(cid) + 1
            if refs.mode in LINEUP_MODES:
                return f'{character.name} (number {n} in @Image1, {short_description(character)})'
            return f'{character.name} (@Image{n})'
        return f'{character.name} ({full_description(character)})'

    return TOKEN.sub(token, prompt)


# These sentences avoid the words that make the video model sing (sing, lips, music, beat): naming them, even to
# forbid them, pulls the mouths toward the song the audio guide carries.
QUIET = 'Nobody in this part says a word: every mouth stays closed and still from the first frame to the last.'
BETWEEN = ('The mouth opens only on the words; in the pauses between lines and in the instrumental moments every '
           'mouth stays closed and still.')
TIMED = ('The words are heard only at about {spans}: the mouth moves only then, and before, between and after those '
         'moments every mouth stays closed and still.')
OFF_SCREEN = ('The voice comes from off screen: every mouth on screen stays closed and still from the first frame to '
              'the last.')


SPARSE = ('Only a few short words are heard in this part, at about {times}: the mouth opens only on those words and '
          'stays closed and still the rest of the time.')
SING, SING_FEW = 'sings with clear lip movements', 'sings only the few short words'
FEW_SHARE = 0.4      # below this share of the part sung, "clear lip movements" makes the model sing all the time
GAP = 0.6            # lines closer than this are one stretch of words


def _seconds(moments: list[float]) -> str:
    marks = [f'{m:.1f}' for m in moments]
    return (f'{", ".join(marks[:-1])} and {marks[-1]}' if len(marks) > 1 else marks[0]) + ' seconds'


def few_words(lines: list, seconds: float, sung: float) -> list[float]:
    """The starts of the sung moments (lines closer than half a second merged) when little of the part is sung."""
    if not lines or seconds <= 0 or sung / seconds >= FEW_SHARE:
        return []
    starts = []
    for line in sorted(lines, key=lambda l: l.at):
        if not starts or line.at - starts[-1] >= 0.5:
            starts.append(line.at)
    return starts


def word_spans(lines: list) -> list[tuple[float, float]]:
    """The stretches of the part (seconds from its start) where words are heard, lines close together merged."""
    spans: list[list[float]] = []
    for line in sorted(lines, key=lambda l: l.at):
        if spans and line.at - spans[-1][1] < GAP:
            spans[-1][1] = max(spans[-1][1], line.at + line.dur)
        else:
            spans.append([line.at, line.at + line.dur])
    return [(a, b) for a, b in spans]


def _spans(spans: list[tuple[float, float]]) -> str:
    marks = [f'{a:.1f} to {b:.1f}' for a, b in spans]
    return (f'{", ".join(marks[:-1])} and {marks[-1]}' if len(marks) > 1 else marks[0]) + ' seconds'


CROWD = re.compile(r'\b(crowd|people|guests|dancers|zombies?|ghouls?|corpses?|dead|others|figures|neighbou?rs|band|'
                   r'choir|friends|couples|audience|mourners|group|strangers|passers?-?by|onlookers|extras)\b', re.I)


def only_named(names: list[str], prompt: str) -> str:
    """The style opening speaks of "the side characters and the crowd", so a part of two people grows a third; a part
    whose own text has no crowd says that only its named people are there."""
    if not names:
        return ''
    # A cast picture of two people, described again in the text, can come out as a clone of one of them.
    once = 'Each person appears only once in the frame, never twice.'
    if CROWD.search(prompt):
        return once
    who = names[0] if len(names) == 1 else f'{", ".join(names[:-1])} and {names[-1]}'
    verb = 'is' if len(names) == 1 else 'are'
    return f'Only {who} {verb} in this part: no one else appears anywhere in the frame. {once}'


# The aligner ends a sung word when its consonants end: a held vowel ("tonight", "ooh", "yeah") looks like a short
# word followed by silence, and a slow word with a breath after it looks like one long phrase. The video model fills
# both with talking movements, so the timeline names every held word and every pause by its own seconds.
VOWEL_END = re.compile(r'(o+h*|a+h+|e+|y|ah|igh?t?|ay|ow|oo+h*|ea+h+)$')
PHRASE = 0.25        # words closer than this are one phrase
SLOW = 0.3           # a pause at least this long after a word: the mouth closes in it
HELD_GAP = 0.5       # a vowel word followed by this much silence is a held note, not a stop
PAUSE = 0.5          # a pause at least this long inside the singing is silent in the audio guide
MOST = 6             # the most held words and pauses one part names, the longest first


def _bare(text: str) -> str:
    return re.sub(r'[^a-z]', '', text.lower())


def word_timeline(words: list, start: float, length: float) -> str:
    """The mouth timeline of a sung part from the word timings: the held notes, the pauses between slow words and
    the silence after the last word. '' when the part has none of them."""
    return _timeline(words, start, length)[0]


def word_pauses(words: list, start: float, length: float) -> list[tuple[float, float]]:
    """The pauses inside the singing (seconds of the part) that the audio guide makes silent: with music in them the
    model keeps the lips talking whatever the prompt says."""
    return _timeline(words, start, length)[1]


def word_voice(words: list, start: float, length: float) -> tuple[list, list]:
    """(the stretches where words are sung, the stretches where one word is held long), seconds of the part."""
    return _timeline(words, start, length)[2:]


def _timeline(words: list, start: float, length: float) -> tuple[str, list[tuple[float, float]], list, list]:
    own = [w for w in words if w.type == 'word' and start <= w.start < start + length]
    if not own:
        return '', [], [], []
    marks, sung, quiet, held = [], [], [], []
    for k, w in enumerate(own):
        a, b = w.start - start, max(w.end - start, w.start - start)
        nxt = own[k + 1].start - start if k + 1 < len(own) else length
        if sung and a - sung[-1][1] < PHRASE:
            sung[-1][1] = b
        else:
            sung.append([a, b])
        gap = nxt - b
        # a comma before the gap is a breath, not a held note ("homo, ... homo night")
        if VOWEL_END.search(_bare(w.text)) and not w.text.rstrip().endswith(',') and gap >= HELD_GAP:
            hold = min(nxt - 0.2, a + 2.5, length)
            if hold - a >= 0.6:
                marks.append((hold - a, f'at about {a:.1f} seconds one word is held long: the mouth opens once into one '
                                        f'still open shape and keeps it, with no talking movement, until about '
                                        f'{hold:.1f} seconds, then closes'))
                sung[-1][1] = hold
                held.append((a, hold))
                if nxt - hold >= PAUSE:
                    quiet.append((hold + 0.04, nxt - 0.04))
                continue
        if gap >= SLOW and k + 1 < len(own) and b - a >= 0.1:
            marks.append((gap, f'after the word at about {a:.1f} to {b:.1f} seconds the mouth closes and stays closed '
                               f'until about {nxt:.1f} seconds'))
            if gap >= PAUSE:
                quiet.append((b + 0.04, nxt - 0.04))
    keep = sorted(sorted(marks, key=lambda m: -m[0])[:MOST], key=lambda m: float(re.search(r'[\d.]+', m[1])[0]))
    tail = sung[-1][1]
    parts = [m[1] for m in keep]
    if length - tail >= 0.5:
        parts.append(f'after about {tail:.1f} seconds the mouth stays closed and still to the end, no talking')
    if not parts:
        return '', quiet, sung, held
    spans = ', '.join(f'{a:.1f} to {b:.1f}' for a, b in sung)
    return (f'Mouth timing: the words are sung only at about {spans} seconds; ' + '; '.join(parts) + '.', quiet, sung,
            held)


def mouth_sentence(lines: int, lipsync: bool, few: list[float] = (), spans: list[tuple[float, float]] = ()) -> str:
    """The audio guide carries the whole song, so the model moves the mouths on the beat unless told when nobody
    sings; with the stretches of words known, the sentence names them so the silences between them stay silent."""
    if not lines:
        return QUIET
    if not lipsync:
        return OFF_SCREEN
    if few:
        return SPARSE.format(times=_seconds(list(few)))
    return TIMED.format(spans=_spans(list(spans))) if spans else BETWEEN


SINGING_NAME = re.compile(r'\b(singer|vocalist|crooner|chanteuse)\b', re.I)
SINGING_GENRE = re.compile(r'-musical\b|\bmusical (?=(film|movie|scene|number)\b)', re.I)
NOUN = {'male': 'Man', 'female': 'Woman'}
PLAIN = {'male': ('man', 'men'), 'female': ('woman', 'women')}


def unsung(text: str, cast: Cast) -> str:
    """A character named for singing ("Lead Singer") is named by a plain noun in the prompt ("Lead Man"), and a
    "horror-musical film" is a "horror film": those words alone make every face on screen sing."""
    for c in cast.characters:
        if SINGING_NAME.search(c.name):
            text = text.replace(c.name, SINGING_NAME.sub(NOUN.get(c.gender or '', 'Person'), c.name))
    # "the bearded singer" as a description: the plain noun of the cast's gender (all the same), else "person"
    genders = {c.gender for c in cast.characters if c.gender in NOUN}
    one, many = PLAIN.get(genders.pop() if len(genders) == 1 else '', ('person', 'people'))
    text = re.sub(r'\b(?:singer|vocalist|crooner)(s?)\b', lambda m: many if m[1] else one, text, flags=re.I)
    return SINGING_GENRE.sub('', text)


# The model follows what a shot says about its own mouth far more than a timeline in seconds at the end of the prompt:
# a shot that says "sings with clear lip movements" talks from its first frame to its last, through every pause.
SHOT_START = re.compile(r'(?=\bCut to shot \d+:)')
SING_HELD = ('sings one long held note: the mouth opens once into one still open shape and keeps it, with no talking '
             'movement')
SING_PARTLY = ('sings only the few words heard in this shot: the mouth moves on them and stays closed and still the '
               'rest of the shot')
SING_AND_HOLD = ('sings the words clearly and holds the long notes: on a long note the mouth stays in one open shape, '
                 'with no talking movement')
SILENT = 'stays silent, mouth closed and still'
HEARD = 0.25         # less sung time than this in a shot: nobody sings in it
MOSTLY = 0.6         # words over at least this share of a shot: it sings throughout


def _overlap(spans: list, a: float, b: float) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in spans)


HOLD = 1.2           # the voice goes on this long after a word starts with no new word: one held note


def heard_voice(words: list, voiced: list, start: float, length: float) -> tuple[list, list]:
    """(sung, held) of a part from where the voice is really heard (`voiced`, seconds of the song): sung is the heard
    stretches inside the part, held the stretches where one word goes on with no new word starting."""
    sung = [(round(max(a, start) - start, 3), round(min(b, start + length) - start, 3)) for a, b in voiced
            if b > start and a < start + length]
    starts = sorted(round(w.start - start, 3) for w in words if w.type == 'word' and start <= w.start < start + length)
    held = []
    for a, b in sung:
        inside = [t for t in starts if a - 0.3 <= t < b]
        for t, nxt in zip(inside, inside[1:] + [b]):
            if nxt - t >= HOLD:
                held.append((t, nxt))
    return sung, held


def voice_timeline(sung: list, held: list, length: float) -> str:
    """The mouth timeline of a sung part from where the voice is really heard (heard_voice): the held notes, the
    silent gaps and the silence after the last sound. '' when the part has none of them."""
    if not sung:
        return ''
    parts = [f'at about {a:.1f} seconds one word is held long: the mouth opens once into one still open shape and '
             f'keeps it, with no talking movement, until about {b:.1f} seconds, then closes' for a, b in held[:MOST]]
    parts += [f'from about {x[1]:.1f} to {y[0]:.1f} seconds nothing is heard: the mouth is closed and still'
              for x, y in zip(sung, sung[1:])]
    if length - sung[-1][1] >= 0.5:
        parts.append(f'after about {sung[-1][1]:.1f} seconds the mouth stays closed and still to the end, no talking')
    if not parts:
        return ''
    spans = ', '.join(f'{a:.1f} to {b:.1f}' for a, b in sung)
    return f'Mouth timing: the words are sung only at about {spans} seconds; ' + '; '.join(parts) + '.'


def shot_mouths(prompt: str, shots: list[tuple[float, float]], sung: list, held: list) -> str:
    """Each shot that says someone sings says it by what is heard in that shot's own seconds: words throughout, one
    held note, words with held notes, a few words, or nothing. A prompt whose shots do not match the table stays as it is."""
    pieces = SHOT_START.split(prompt)
    if len(pieces) != len(shots):
        return prompt
    out = []
    for piece, (a, b) in zip(pieces, shots):
        words, long = _overlap(sung, a, b), _overlap(held, a, b)
        if words < HEARD:
            state = SILENT
        elif long >= 0.6 and long >= 0.8 * words:
            state = SING_HELD
        elif long >= 0.6:
            state = SING_AND_HOLD
        elif words < MOSTLY * (b - a):
            state = SING_PARTLY
        else:
            state = SING
        out.append(piece.replace(SING, state))
    return ''.join(out)


def sparse_singing(prompt: str) -> str:
    """A part with a few short sung words: the singers sing only those words, not a whole line."""
    return prompt.replace(SING, SING_FEW)


def with_mouth(prompt: str, ending: str, mouth: str) -> str:
    """The mouth sentence just before the fixed ending (or at the end when the ending is not there)."""
    if ending and prompt.rstrip().endswith(ending):
        return f'{prompt.rstrip()[:-len(ending)].rstrip()} {mouth} {ending}'
    return f'{prompt.rstrip()} {mouth}'


def compose(part: ScriptPart, cast: Cast, style: dict, refs: RefSet) -> tuple[str, list[str]]:
    """(final prompt, image_labels). `style['prefix']` is used in the lineup modes when set (Script.style.prefix);
    otherwise the prefix is composed from the cast."""
    body = replace_tokens(part.writer_prompt, cast, refs)
    if part.engine == 't2v' or not refs.characters:
        prefix = marks_sentence([c for c in cast.characters if c.id in part.cast])
        return (prefix + body).strip(), []
    prefix = style.get('prefix') if refs.mode in LINEUP_MODES and style.get('prefix') else style_prefix(cast, refs)
    if refs.mode in LINEUP_MODES:
        return f'{prefix}{body} {STAMP_SUFFIX}'.strip(), ['characters']
    return f'{prefix}{body}'.strip(), list(refs.labels)


def prompt_hash(final_prompt: str, model: str | None, width: int, height: int, refs: RefSet, audio: str) -> str:
    """sha256 of the final prompt + model + size + reference hash + audio guide (its source here; the render package
    adds the piece content)."""
    text = '\n'.join([final_prompt, model or '', f'{width}x{height}', refs.hash, audio])
    return 'sha256:' + hashlib.sha256(text.encode()).hexdigest()


def refset(mode: str, characters: list[Character], labels: list[str] | None = None,
           heights: dict[str, int] | None = None) -> RefSet:
    """Planning RefSet: the content key is the image ids, heights and stamp names (never the cast names alone)."""
    key = '|'.join(f'{c.id}:{",".join(c.reference.image_ids)}:{c.reference.person_id or ""}:'
                   f'{(heights or {}).get(c.id, 1000)}:{c.name.upper()}' for c in characters)
    digest = hashlib.sha256(f'{mode}|{key}'.encode()).hexdigest()
    if mode in LINEUP_MODES:
        files = (f'refs/lineup_{digest[:12]}.png',)
        labels = ['characters']
    else:
        files = tuple(f'refs/face_{hashlib.sha256(f"{c.id}:{c.reference.image_ids}".encode()).hexdigest()[:12]}.png'
                      for c in characters)
        labels = list(labels or [noun(c) for c in characters])
    return RefSet(mode, tuple(c.id for c in characters), files, tuple(labels), 'sha256:' + digest)
