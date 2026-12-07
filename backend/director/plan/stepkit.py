"""Shared pieces of the planning steps: the step base class, the project's format and playbook, the fixed ending
sentence, the content level, LLM calls with the content-refusal retry, and the plan data that validation needs."""
from __future__ import annotations
import re
from dataclasses import dataclass
from functools import cached_property
from ...llm.api import LlmError
from ..schemas import Cast, Classify, Grid, Refs, Script, Speakers, Story, Timing, Words, llm_schema
from . import playbooks, policy, store
from .validators import PlanCtx, five_grams

REALISTIC = ('Every person is an adult. Cinematic realistic film look, natural light, shallow depth of field. '
             'No logos, no text, no letters anywhere.')
ANIME = ('Every person is an adult. Late-1990s Japanese pocket-monster TV anime series look: simple rounded character '
         'designs, thin clean outlines, flat bright colors with one soft shadow tone, soft painted backgrounds, speed '
         'lines. No logos, no text, no letters anywhere.')
CARTOON = ('Every person is an adult. Hand-drawn 2D cartoon look like the reference characters: clean outlines, flat '
           'colors, the same simple shapes and proportions for everyone in every shot. No logos, no text, no letters '
           'anywhere.')
ANIME_WORDS = re.compile(r'\b(anime|manga)\b|אנימה', re.I)
REAL_STYLE = re.compile(r'\b(photo\w*|realis\w*|real life|lifelike|live action)\b', re.I)
MUSIC_FORMATS = ('music_clip',)


class PlanStep:
    """A Step (steps/base.py) whose hash is the content of the files it reads plus the fields it names."""
    name = ''
    code_version = 1
    needs: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()

    def applies(self, p) -> bool:
        return True

    def extra_inputs(self, p) -> dict:
        return {}

    def inputs(self, p) -> dict:
        return {'files': store.hashes(p, self.reads), **self.extra_inputs(p)}


def format_of(p) -> str:
    """The format: the classify step's answer, or the user's choice before it ran; 'general' when nothing is known."""
    classify = store.load(p, 'analysis/classify.json', Classify)
    if classify:
        return classify.format
    chosen = store.input_of(p).format
    return chosen if chosen != 'auto' else 'general'


def playbook_of(p) -> playbooks.Playbook:
    return playbooks.load(format_of(p))


def is_music(p) -> bool:
    return format_of(p) in MUSIC_FORMATS


def level_of(p) -> str:
    data = store.input_of(p)
    return policy.effective_level(data.options.content_level, data.brief)


def action_allowed(p) -> bool:
    return bool(policy.ACTION.search(store.input_of(p).brief or ''))


def ending_of(p) -> str:
    """9.8: anime when the brief asks for it; the cartoon sentence for drawn, cartoon or designed characters; else the
    realistic sentence. With create_characters the film takes the style of the characters (anime by default)."""
    data = store.input_of(p)
    options = data.options
    style = options.character_style.strip().rstrip('.') if options.create_characters else ''
    if ANIME_WORDS.search(data.brief or '') or ANIME_WORDS.search(style):
        return ANIME
    if style:
        # a realistic style keeps its own words (era, light, film stock); the stock sentence says natural light
        return (f'Every person is an adult. {style}. No logos, no text, no letters anywhere.' if REAL_STYLE.search(style)
                else f'Every person is an adult. {style} look like the reference characters, the same for everyone '
                     'in every shot. No logos, no text, no letters anywhere.')
    pb = playbook_of(p)
    cast = store.cast_of(p)
    refs = store.load(p, 'analysis/refs.json', Refs) or Refs()
    drawn = any(image.kind == 'drawn_character' for image in refs.images)
    cartoon = cast and any(c.kind == 'cartoon' for c in cast.characters)
    if pb.config.get('style') == 'cartoon' or drawn or cartoon:
        return CARTOON
    return ANIME if options.create_characters else REALISTIC


def call(ctx, role: str, step: str, build, schema_name: str, level: str | None = None, attachments=()):
    """One LLM call. `build(level)` returns (system, user). A content refusal is retried once with the level lowered one
    step for this call only (design 17); every other error goes up (NOT_CONNECTED blocks the project)."""
    system, user = build(level)
    schema = llm_schema(schema_name)
    try:
        answer, result = ctx.llm.call_json(role, step, system, user, schema, tuple(attachments))
    except LlmError as error:
        if error.code != 'CONTENT_REFUSED' or not level or level == 'clean':
            raise
        lower = policy.LEVELS[policy.LEVELS.index(level) - 1]
        system, user = build(lower)
        system += '\n\nAn earlier answer was refused; stay well inside the content level.'
        answer, result = ctx.llm.call_json(role, step, system, user, schema, tuple(attachments))
    ctx.log({'type': 'llm', 'step': step, 'model': result.model, 'auth_mode': result.auth_mode})
    return answer


@dataclass
class PlanData:
    """What validation of a part needs, loaded once per step run."""
    p: object

    @cached_property
    def input(self):
        return store.input_of(self.p)

    @cached_property
    def playbook(self):
        return playbook_of(self.p)

    @cached_property
    def grid(self) -> Grid:
        return store.load(self.p, 'plan/grid.json', Grid)

    @cached_property
    def timing(self) -> dict:
        timing = store.load(self.p, 'plan/timing.json', Timing) or Timing()
        return {t.index: t for t in timing.parts}

    @cached_property
    def cast(self) -> Cast:
        return store.cast_of(self.p) or Cast()

    @cached_property
    def words(self) -> Words | None:
        return store.load(self.p, 'analysis/words.json', Words)

    @cached_property
    def speakers(self) -> Speakers | None:
        return speakers_of(self.p)

    @cached_property
    def ending(self) -> str:
        return ending_of(self.p)

    @cached_property
    def level(self) -> str:
        return level_of(self.p)

    @cached_property
    def quotes(self) -> frozenset:
        texts = []
        if self.words:
            texts.append(' '.join((w.spoken or w.text) for w in self.words.words if w.type == 'word'))
        if self.input.exact_words.kind != 'none' and self.input.exact_words.value:
            texts.append(self.input.exact_words.value)
        script_text = store.load(self.p, 'plan/script_text.json')
        if script_text:
            texts += [turn['text'] for turn in script_text.get('turns', [])]
        return five_grams(texts)

    @cached_property
    def banned(self) -> tuple[str, ...]:
        refs = store.load(self.p, 'analysis/refs.json', Refs) or Refs()
        return tuple(image.show for image in refs.images if image.show)

    def ctx_for(self, index: int) -> PlanCtx:
        part = next(p for p in self.grid.parts if p.index == index)
        words = self.playbook.config['words']
        model_speaking = self.input.audio is None and self.input.options.voice_mode == 'model' and part.kind == 'speech'
        return PlanCtx(grid_part=part, timing=self.timing[index], cast=self.cast, words=(words['min'], words['max']),
                       ending=self.ending, level=self.level, quotes=self.quotes, banned=self.banned,
                       action_allowed=action_allowed(self.p), may_quote=model_speaking)


def load_coverage(p) -> dict[int, dict]:
    coverage = store.load(p, 'plan/coverage.json') or {}
    return {part['index']: part for part in coverage.get('parts', [])}


def load_story(p) -> dict[int, dict]:
    story = store.load(p, 'plan/story.json', Story)
    return {part.index: part.model_dump() for part in story.parts} if story else {}


def load_script(p, rel: str) -> Script | None:
    return store.load(p, rel, Script)



FATAL = ('NOT_CONNECTED', 'OAUTH_RECONNECT_REQUIRED', 'USAGE_LIMIT')


def call_or_none(ctx, *args, **kwargs):
    """call() for steps with a deterministic fallback: an answer that never matched its schema or a provider failure
    gives None; a missing connection still stops the step (the project becomes blocked)."""
    try:
        return call(ctx, *args, **kwargs)
    except LlmError as error:
        if error.code in FATAL:
            raise
        ctx.log({'type': 'llm_failed', 'step': args[1], 'code': error.code, 'message': str(error)})
    except ValueError as error:
        ctx.log({'type': 'llm_failed', 'step': args[1], 'message': str(error)})
    return None


def timeline(p, edits: bool = False) -> list[dict]:
    """The timeline lines of the project (gridding.timeline_lines); the estimated turns without audio in voice_mode
    model."""
    from ..schemas import Speakers, Words
    from .gridding import timeline_lines
    words = store.load(p, 'analysis/words.json', Words)
    if words is None and store.exists(p, 'plan/script_text.json'):
        from ..steps.structure import estimated
        return estimated(p)
    return timeline_lines(words, speakers_of(p), is_music(p), store.edits_of(p).speakers if edits else None)


def speakers_of(p):
    """analysis/speakers.json with the duet step's singer of every song line (files.speakers_with_singers)."""
    from ..analysis.files import speakers_with_singers
    from ..schemas import Speakers
    data = speakers_with_singers(p)
    return Speakers.model_validate(data) if data else None
