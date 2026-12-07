"""cast (design 4.8): who is who. The LLM decides from the brief, the voice traits and the references; code keeps the
map to known speakers and characters, real people from People as real_person, and numbers the lineup stamps."""
from __future__ import annotations
from ..plan import briefs, store
from ..plan.stepkit import PlanStep, call, playbook_of, speakers_of
from ..schemas import Cast, Character, Refs, Speaker, Speakers, VoiceTraits


def finish(characters: list[Character], speaker_map: dict, speakers: set[str], refs: Refs, references) -> Cast:
    """Keep only known speakers and characters in the map, the given reference images, real people as real_person,
    and stamp numbers for the on-screen referenced characters in id order."""
    by_image = {image.image_id: image for image in refs.images}
    given = {r.image_id: r for r in references}
    ids = {c.id for c in characters}
    for character in characters:
        character.reference.image_ids = [i for i in character.reference.image_ids if i in given]
        if character.reference.image_ids:
            character.on_screen = True      # a picture is given to be seen (a singer named "the narrator" too)
        for image_id in character.reference.image_ids:
            match = by_image.get(image_id) and by_image[image_id].person_match
            person = given[image_id].person_id or (match.person_id if match else None)
            if person:
                character.reference.person_id = person
        if character.reference.person_id:
            character.kind = 'real_person'
    stamp = 0
    for character in sorted(characters, key=lambda c: int(c.id[1:])):
        referenced = character.on_screen and (character.reference.image_ids or character.reference.person_id)
        stamp += 1 if referenced else 0
        character.reference.stamp = stamp if referenced else None
    clean_map = {k: v for k, v in speaker_map.items() if (k in speakers or k == 'choir') and (v in ids or v == 'group')}
    for character in characters:
        if character.voice.speaker and character.voice.speaker not in speakers:
            character.voice.speaker = None
    return Cast(characters=characters, speaker_map=clean_map)


class CastStep(PlanStep):
    name = 'cast'
    needs = ('structure',)
    reads = ('input.json', 'analysis/speakers.json', 'analysis/singers.json', 'analysis/voice_traits.json', 'analysis/refs.json',
             'analysis/classify.json', 'analysis/structure.json')

    def applies(self, p) -> bool:
        return store.has_audio(p)       # without audio the cast comes from script_write and voice_cast

    def run(self, p, ctx):
        pb = playbook_of(p)
        data = store.input_of(p)
        speakers = speakers_of(p) or Speakers()
        known = {s.id for s in speakers.speakers}
        speakers.speakers += [Speaker(id=sid) for sid in sorted({l.singer for l in speakers.song_lines if l.singer} - known)]
        traits = store.load(p, 'analysis/voice_traits.json', VoiceTraits)
        refs = store.load(p, 'analysis/refs.json', Refs) or Refs()
        facts = {
            'format': pb.name, 'brief': data.brief,
            'speakers': [{'id': s.id, 'seconds': s.seconds, 'turns': s.turns,
                          'first_lines': [t.text for t in speakers.turns if t.speaker == s.id][:3]}
                         for s in speakers.speakers],
            'voice_traits': [t.model_dump() for t in (traits.speakers if traits else [])],
            'has_choir': any(l.voice in ('choir', 'both') for l in speakers.song_lines),
            'references': [{'image_id': r.image_id, 'name': r.name, 'label': r.label, 'role_hint': r.role_hint,
                            'person_id': r.person_id,
                            **next((i.model_dump(include={'kind', 'look', 'wardrobe', 'show', 'gender', 'faces',
                                                          'person_match'})
                                    for i in refs.images if i.image_id == r.image_id), {})}
                           for r in data.references],
        }
        answer = call(ctx, 'plan', self.name, lambda level: briefs.cast(pb, facts), 'cast')
        cast = finish([Character.model_validate(c) for c in answer['characters']], answer['speaker_map'],
                      {s.id for s in speakers.speakers}, refs, data.references)
        return {'plan/cast.json': store.save(p, 'plan/cast.json', cast)}


STEP = CastStep()
