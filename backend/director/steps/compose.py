"""compose (design 11.3): the final prompt, the reference choice and the prompt hash of every part. Ido's part edits
and the rewrites of fix.rewrite() are applied here and checked again, so an edit changes only its own part."""
from __future__ import annotations
from ..plan import composer, store
from ..plan.parts import reference_mode, referenced, with_pictures
from ..plan.stepkit import PlanData, PlanStep, load_script
from ..plan.validators import TOKEN, policy_problems, validate_part
from ..plan.writing import Writing
from ..render import pieces, voice_level, voice_track
from ..render.files import path
from ..schemas import Issue, PartReference, Refs, ScriptStyle, Validation
from .story import READS
from .write import edit_inputs

MAX_PICTURES = 4


def pictures(part, cast, mode: str) -> list:
    """The characters in the part's reference picture(s), in picture order."""
    by_id = {c.id: c for c in cast.characters}
    stamped = sorted((c for c in cast.characters if c.on_screen and referenced(c)),
                     key=lambda c: (c.reference.stamp or 99, c.id))
    own = [by_id[c] for c in part.cast if c in by_id and referenced(by_id[c])]
    if mode == 'leads_lineup':
        return stamped
    if mode == 'part_cast_lineup':
        return [c for c in stamped if c in own][:MAX_PICTURES]
    order = list(dict.fromkeys(TOKEN.findall(part.writer_prompt)))
    return sorted(own, key=lambda c: order.index(c.id) if c.id in order else 99)[:MAX_PICTURES]


def models_of(options) -> list:
    models = [options.ref_model, options.t2v_model]
    return models + [options.technique, options.image_model] if options.technique == 'keyframe' else models


class ComposeStep(PlanStep):
    name = 'compose'
    code_version = 4
    needs = ('fix',)
    reads = READS + ('plan/fixed.json', 'plan/rewrites.json', 'plan/designs.json', 'analysis/refs.json',
                     'analysis/words.json', 'plan/script_text.json')

    def extra_inputs(self, p) -> dict:
        edits = store.edits_of(p)
        return {**edit_inputs(p), 'cast_edits': {k: v.model_dump(exclude_unset=True) for k, v in edits.cast.items()},
                'part_edits': {k: v.model_dump(exclude_unset=True) for k, v in edits.parts.items()},
                'models': models_of(store.input_of(p).options)}

    def run(self, p, ctx):
        data = PlanData(p)
        w = Writing(p, data)
        script = load_script(p, 'plan/fixed.json')
        rewrites = store.load(p, 'plan/rewrites.json') or {}
        if any(part.lipsync for part in script.parts):
            voice_track.ensure(p, ctx.log)       # lip sync parts are written and rendered against the voice alone
        options = data.input.options
        cast = data.cast
        refs = store.load(p, 'analysis/refs.json', Refs) or Refs()
        real_photos = {image.image_id for image in refs.images if image.kind == 'real_photo'}
        labels = {r.image_id: r.label for r in data.input.references if r.label}
        leads = composer.refset('leads_lineup', pictures(script.parts[0], cast, 'leads_lineup')) if script.parts \
            else composer.RefSet('leads_lineup')
        prefix = composer.style_prefix(cast, leads)
        parts = []
        for part in script.parts:
            source = {**part.model_dump(), 'prompt': part.writer_prompt}
            if str(part.index) in rewrites and not part.locked:
                source.update(rewrites[str(part.index)], prompt=rewrites[str(part.index)]['writer_prompt'])
            new = w.script_part(part.index, source, part)
            plan_ctx = data.ctx_for(part.index)
            issues = validate_part(new, plan_ctx)
            new.validation = Validation(ok=not issues, issues=issues)
            new.needs_rewrite = bool(issues) and (part.needs_rewrite or new.writer_prompt != part.writer_prompt)
            mode = reference_mode(new.cast, cast, options.reference_mode, data.playbook.config['reference_mode'],
                                  real_photos)
            seen = with_pictures(cast, new.pictures)        # this part's own pictures of a character, if any
            chars = pictures(new, seen, mode) if new.engine == 'ref2va' else []
            refset = composer.refset(mode, chars, [labels.get((c.reference.image_ids or [''])[0]) or composer.noun(c)
                                                   for c in chars]) if chars else composer.RefSet(mode)
            heard = composer.heard_lines(plan_ctx.grid_part.lines)
            if new.validation.ok:
                spoken = new
                if new.audio_source != 'silence':     # the video model hears the music on every engine
                    part = plan_ctx.grid_part
                    sung = part.sung_seconds if len(heard) == len(part.lines) else sum(l.dur for l in heard)
                    few = composer.few_words(heard, part.end - part.start, sung) if new.lipsync else []
                    spans = composer.word_spans([l for l in heard if l.voice in ('lead', 'both')] or heard)
                    mouth = composer.mouth_sentence(len(heard), bool(new.lipsync), few, spans)
                    said = new.writer_prompt
                    if new.lipsync and heard:
                        words = data.words.words if data.words else []
                        voice = path(p, pieces.VOICE)
                        length = part.render / 24
                        # where the voice is really heard, from its level; the word timings when there is no voice file
                        level = composer.heard_voice(words, voice_level.voiced(voice), part.start, length)                             if voice.is_file() else None
                        timeline = composer.voice_timeline(*level, length) if level else                             composer.word_timeline(words, part.start, length)
                        mouth = f'{mouth} {timeline}'.strip()
                        if words:
                            table = [(t.from_, t.visible_to or t.to) for t in plan_ctx.timing.table]
                            said = composer.shot_mouths(said, table, *(level or composer.word_voice(words, part.start,
                                                                                                    length)))
                    said = composer.sparse_singing(said) if few else said
                    names = [c.name for c in cast.characters if c.id in new.cast and c.on_screen]
                    alone = composer.only_named(names, new.writer_prompt)
                    spoken = new.model_copy(update={'writer_prompt': composer.with_mouth(
                        said, data.ending, f'{mouth} {alone}'.strip())})
                own = composer.style_prefix(seen, refset) if new.pictures else prefix
                final, image_labels = composer.compose(spoken, seen, {'prefix': own if mode == 'leads_lineup'
                                                                      else ''}, refset)
                final = composer.unsung(final, cast)
                # the cast descriptions and the style prefix join the prompt here, so the policy runs again
                late = [Issue(rule=8, detail=d) for d in policy_problems(final, new, plan_ctx)]
                if late:
                    new.validation = Validation(ok=False, issues=late)
                    new.needs_rewrite = True
                    parts.append(new)
                    continue
                model = (f'{options.image_model}+{options.t2v_model}' if options.technique == 'keyframe'
                         else options.ref_model if new.engine == 'ref2va' else options.t2v_model)
                if new.first_frame:
                    model += f'|first:{new.first_frame}'   # another picture to open on is another take
                new.final_prompt = final
                new.final_prompt_hash = composer.prompt_hash(final, model, options.width, options.height, refset,
                                                             new.audio_source)
                new.reference = PartReference(mode=mode, files=list(refset.files), image_labels=image_labels) \
                    if chars else None
            parts.append(new)
        result = script.model_copy(update={'style': ScriptStyle(prefix=prefix, ending=data.ending), 'parts': parts})
        return {'plan/script.json': store.save(p, 'plan/script.json', result)}


STEP = ComposeStep()
