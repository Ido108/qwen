"""Code validation of a written part (design 11.2). Every rule has a number; a part with issues goes to fix."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from ..schemas import Cast, GridPart, Issue, PartTiming, ScriptPart
from . import policy
from .parts import referenced

MARKER = re.compile(r'(?:^|(?<=\s))(?:Shot 1|Cut to shot (\d+))(?:, [^:.]{1,60})?: ')
TOKEN = re.compile(r'\{(C\d+)\}')
LIPSYNC = re.compile(r'\b(sings?|singing|lip movements?|speaks?|speaking|talks?|talking|says)\b', re.I)
MOUTH_CLOSED = re.compile(r'\bmouths? (firmly )?closed\b', re.I)
PEOPLE = re.compile(r'\b(man|men|woman|women|person|people|crowd|group|guests?|friends?|couple|everyone|dancers?|'
                    r'fans?|hosts?|audience|family|parents?|mom|dad|mother|father|he|she|they|his|her|them)\b', re.I)
DASH = re.compile('[\u2013\u2014]')
RAW_IMAGE = re.compile(r'@?\bImage\s*\d+|@Image', re.I)
TRAP = re.compile(r'\b(from|of|in)\s+(the\s+[\w ]{1,30}\s+of\s+)?@Image\d', re.I)
BRANDS = ('pokemon', 'pokémon', 'pikachu', 'disney', 'pixar', 'marvel', 'dc comics', 'simpsons', 'spongebob',
          'sponge bob', 'family guy', 'futurama', 'south park', 'star wars', 'harry potter', 'batman', 'superman',
          'spider-man', 'spiderman', 'mickey mouse', 'hello kitty', 'nintendo', 'mario', 'sonic', 'barbie', 'lego',
          'nike', 'adidas', 'puma', 'coca-cola', 'coca cola', 'coke', 'pepsi', 'mcdonald', 'starbucks', 'apple logo',
          'iphone', 'samsung', 'google', 'youtube', 'instagram', 'tiktok', 'facebook', 'netflix', 'heineken',
          'budweiser', 'red bull', 'ferrari', 'gucci', 'louis vuitton')
# Rule 10: text-drawing risks that code rewrites before validating (clip3 build_script patches, made generic).
RISK_REWRITES = (
    (re.compile(r'(?<!unlabeled )\b(beer cans?|bottles?|cans? of)\b', re.I), lambda m: f'plain unlabeled {m[1]}'),
    (re.compile(r'\b(his|her|their) phones? glowing (blue )?on (his|her|their) faces?', re.I),
     lambda m: f'holding up a glowing phone, its light on {m[3]} face'),
    (re.compile(r'\b(?:\w+ )?players? (with|wearing) (the )?numbers?\b|\bnumbered (jerseys?|players?)', re.I),
     lambda m: 'adult athlete in a plain jersey'),
)


@dataclass
class PlanCtx:
    grid_part: GridPart
    timing: PartTiming
    cast: Cast
    words: tuple[int, int]                      # playbook word range of the writer prompt
    ending: str
    level: str = 'implied'
    quotes: frozenset = frozenset()             # 5-word runs of the transcript and the exact words (normalized)
    banned: tuple[str, ...] = ()                # show and brand names of this project, on top of BRANDS
    action_allowed: bool = False
    may_quote: bool = False                     # voice_mode model: a speaking part says its line
    risks: list[str] = field(default_factory=list)


def normal_words(text: str) -> list[str]:
    return re.sub(r'[^\w\s]', ' ', text.casefold()).split()


def five_grams(texts) -> frozenset:
    grams = set()
    for text in texts:
        words = normal_words(text)
        grams |= {tuple(words[i:i + 5]) for i in range(len(words) - 4)}
    return frozenset(grams)


def split_shots(prompt: str) -> list[tuple[int | None, str]]:
    """[(shot number, text)] by the markers; the number is None for text before the first marker."""
    marks = list(MARKER.finditer(prompt))
    out = [(None, prompt[:marks[0].start()])] if marks and marks[0].start() > 0 else ([] if marks else [(None, prompt)])
    for n, mark in enumerate(marks):
        end = marks[n + 1].start() if n + 1 < len(marks) else len(prompt)
        out.append((int(mark[1]) if mark[1] else 1, prompt[mark.end():end]))
    return out


def fix_text_risks(prompt: str) -> str:
    for pattern, replace in RISK_REWRITES:
        prompt = pattern.sub(replace, prompt)
    return prompt


def _name(character) -> re.Pattern:
    return re.compile(rf'\b{re.escape(character.name)}\b', re.I)


def cast_in(prompt: str, cast: Cast) -> list[str]:
    """Cast ids a prompt shows: by token or by name."""
    tokens = set(TOKEN.findall(prompt))
    return [c.id for c in cast.characters if c.id in tokens or (c.name and _name(c).search(TOKEN.sub('', prompt)))]


STRAY = 0.5          # a stretch of words shorter than this, apart from the others, is a breath or a noise, not singing


def heard_lines(lines: list) -> list:
    """The lines that are really sung: the transcript also marks short stray "words" over breaths and the
    instrumental, and a lone stretch under half a second makes the model sing where nobody sings."""
    groups: list[list] = []
    for line in sorted(lines, key=lambda l: l.at):
        if groups and line.at - max(l.at + l.dur for l in groups[-1]) < 0.6:
            groups[-1].append(line)
        else:
            groups.append([line])
    return [l for g in groups if max(l.at + l.dur for l in g) - g[0].at >= STRAY for l in g]


def policy_problems(text: str, part: ScriptPart, ctx: PlanCtx) -> list[str]:
    """Rule 8 on a text of the part: the part's cast and every cast member the text names count for the real-person
    rule."""
    by_id = {c.id: c for c in ctx.cast.characters}
    shown = set(part.cast) | set(cast_in(text, ctx.cast))
    real = any(by_id[c].kind == 'real_person' or by_id[c].reference.person_id for c in shown if c in by_id)
    return policy.problems(text, ctx.level, real_person=real, action_allowed=ctx.action_allowed)


def validate_script(parts: list[ScriptPart], grid_parts: list[GridPart]) -> list[Issue]:
    """Rule 1 for the whole script: the index set equals the grid."""
    want, have = {p.index for p in grid_parts}, [p.index for p in parts]
    issues = [Issue(rule=1, detail=f'part {i} is missing') for i in sorted(want - set(have))]
    issues += [Issue(rule=1, detail=f'part {i} is not in the grid') for i in sorted(set(have) - want)]
    issues += [Issue(rule=1, detail=f'part {i} is written twice') for i in sorted({i for i in have if have.count(i) > 1})]
    return issues


ENDING_START = 'Every person is an adult.'
STOCK_ENDING_WORDS = 22       # stepkit.REALISTIC


def current_ending(prompt: str, ending: str) -> str:
    """The prompt with its last fixed ending sentence replaced by the current one (the style changed after writing)."""
    at = prompt.rfind(ENDING_START)
    if at < 0 or prompt.rstrip().endswith(ending) or not prompt.rstrip().endswith('anywhere.'):
        return prompt
    return prompt[:at] + ending


def validate_part(part: ScriptPart, ctx: PlanCtx) -> list[Issue]:
    part.writer_prompt = current_ending(part.writer_prompt, ctx.ending)
    prompt = part.writer_prompt
    issues: list[Issue] = []
    add = lambda rule, detail: issues.append(Issue(rule=rule, detail=detail))
    if part.index != ctx.grid_part.index:
        add(1, f'the part index {part.index} is not grid part {ctx.grid_part.index}')
    if part.lipsync and ctx.grid_part.kind not in ('sung', 'speech'):
        add(1, f'a {ctx.grid_part.kind} part has no lip sync')
    elif part.lipsync and ctx.grid_part.lines and not heard_lines(ctx.grid_part.lines):
        add(1, 'Nobody sings in this part: the words found here are only short sounds. Write it without singing and '
               'with no lip sync, every mouth closed.')
    # 2: shot markers
    shots = split_shots(prompt)
    numbers = [n for n, _ in shots if n is not None]
    if not prompt.startswith('Shot 1') or (shots and shots[0][0] is None):
        add(2, 'the prompt must start with "Shot 1: "')
    if numbers != list(range(1, len(numbers) + 1)):
        add(2, f'the shot numbers are not 1 to {len(numbers)} in order')
    if len(numbers) != ctx.timing.shots:
        add(2, f'{len(numbers)} shots written, the part has {ctx.timing.shots}')
    if any(not text.strip() for n, text in shots if n is not None):
        add(2, 'a shot is empty')
    # 3: words
    # a user's own style ending counts as long as the realistic one, so a longer style sentence takes no words from the shots
    from .stepkit import ANIME, CARTOON, REALISTIC
    stock = ctx.ending in (ANIME, CARTOON, REALISTIC)
    count = len(prompt.replace(ctx.ending, '').split()) + (len(ctx.ending.split()) if stock else STOCK_ENDING_WORDS)
    low, high = ctx.words
    if not low <= count <= high:
        add(3, f'{count} words, the range is {low} to {high}')
    # 4: ending
    if not prompt.rstrip().endswith(ctx.ending):
        add(4, 'the prompt does not end with the fixed ending sentence')
    # 5: tokens and cast
    by_id = {c.id: c for c in ctx.cast.characters}
    tokens = TOKEN.findall(prompt)
    for cid in sorted(set(tokens) - set(part.cast)):
        add(5, f'{{{cid}}} is not in the cast of this part')
    for cid in part.cast:
        character = by_id.get(cid)
        if character is None:
            add(5, f'{cid} is not in the cast')
            continue
        if not referenced(character):
            continue
        token_at = prompt.find('{' + cid + '}')
        name = _name(character).search(prompt)
        if name and (token_at < 0 or name.start() < token_at):
            add(5, f'the first mention of {character.name} must be the token {{{cid}}}')
    if part.cast and not cast_in(prompt, ctx.cast):
        add(5, 'no character of the cast appears')
    # 6: lip sync words only in the lip-sync shot; every other shot with people says mouth closed
    singing = [n for n, text in shots if n is not None and LIPSYNC.search(text)]
    if not part.lipsync and singing:
        add(6, f'lip-sync words in shot {singing[0]} of a part without lip sync')
    expected = part.lipsync_shots or ([part.lipsync_shot] if part.lipsync_shot else [])
    if part.lipsync:
        if not singing or (expected and sorted(set(singing)) != sorted(expected)):
            add(6, f'lip-sync words must be in shots {expected or "one shot"}, found {sorted(set(singing))}')
    names = [_name(c) for c in ctx.cast.characters if c.name]
    for n, text in shots:
        if n is None or n in singing and part.lipsync:
            continue
        text = text.replace(ctx.ending, ' ')        # "Every person is an adult" is not a person in the shot
        shows = TOKEN.search(text) or PEOPLE.search(text) or any(p.search(text) for p in names)
        if shows and not MOUTH_CLOSED.search(text):
            add(6, f'shot {n} shows a person without "mouth closed"')
    # 7: dashes, raw image references, the label-eating trap
    if DASH.search(prompt):
        add(7, 'an em dash or en dash')
    if RAW_IMAGE.search(prompt):
        add(7, 'a raw Image or @Image reference; use the tokens')
    if TRAP.search(prompt):
        add(7, 'a "from/of/in @Image" phrase loses words in the backend')
    # 8: content policy
    for problem in policy_problems(prompt, part, ctx):
        add(8, problem)
    ctx.risks[:] = policy.risk_words(prompt)
    # 9: brand and show names
    lowered = prompt.casefold()
    allowed = {c.name.casefold() for c in ctx.cast.characters}
    for name in sorted({n.casefold() for n in (*BRANDS, *ctx.banned) if n} - allowed):
        if re.search(rf'(?<!\w){re.escape(name)}(?!\w)', lowered):
            add(9, f'the name "{name}" draws a logo; describe the look instead')
    # 11: no quoting
    if not ctx.may_quote and ctx.quotes:
        words = normal_words(TOKEN.sub(' ', prompt))
        for i in range(len(words) - 4):
            if tuple(words[i:i + 5]) in ctx.quotes:
                add(11, f'quotes the words "{" ".join(words[i:i + 5])}"')
                break
    return issues
