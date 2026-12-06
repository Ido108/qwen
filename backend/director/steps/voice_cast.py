"""voice_cast (design 8.9): without audio, every speaking character gets an ElevenLabs voice: a People record's saved
voice, else a voice of Ido's with the character's name, else the LLM's pick from the voices by gender, age and tone.
Writes plan/cast.json. Speaker ids follow the characters: S<k> is the voice of C<k> (the tts step labels them so)."""
from __future__ import annotations
from ..plan import briefs, playbooks, store
from ..plan.stepkit import PlanStep, call
from ..schemas import CharacterVoice, Refs, ScriptTextAnswer, TtsVoice
from .cast import finish

# ElevenLabs premade voice names (resolved to ids through GET /v1/voices at run time, never hard-coded ids).
PREMADE = {'male': ('Adam', 'Antoni', 'Arnold', 'Brian', 'Callum', 'Charlie', 'Chris', 'Daniel', 'Eric', 'George',
                    'Josh', 'Liam', 'Roger', 'Sam', 'Will'),
           'female': ('Alice', 'Bella', 'Charlotte', 'Domi', 'Elli', 'Jessica', 'Laura', 'Lily', 'Matilda', 'Rachel',
                      'Sarah'),
           'unknown': ('River',)}


def list_voices() -> list[dict]:
    """Ido's ElevenLabs voices [{voice_id, name}] (the analysis package's tts.list_voices with his own key)."""
    from ..analysis.tts import list_voices as voices
    return voices()


def people_voices() -> dict[str, dict]:
    """{person name lower case: voice} for People records with a saved voice."""
    from ... import people
    return {person['name'].casefold(): person['voice'] for person in people.load()
            if person.get('voice') and person.get('name')}


class VoiceCastStep(PlanStep):
    name = 'voice_cast'
    needs = ('script_write',)
    reads = ('input.json', 'plan/script_text.json')

    def applies(self, p) -> bool:
        return not store.has_audio(p)

    def run(self, p, ctx):
        data = store.input_of(p)
        script = store.load(p, 'plan/script_text.json', ScriptTextAnswer)
        characters = script.characters
        speaking = {t.speaker for t in script.turns} | ({script.narrator} if script.narrator else set())
        for c in characters:
            c.voice = CharacterVoice(speaker=f'S{c.id[1:]}' if c.id in speaking else None)
        if data.options.voice_mode == 'tts':
            self.voices(p, ctx, [c for c in characters if c.id in speaking])
        speaker_map = {c.voice.speaker: c.id for c in characters if c.voice.speaker}
        cast = finish(characters, speaker_map, set(speaker_map), store.load(p, 'analysis/refs.json', Refs) or Refs(),
                      data.references)
        return {'plan/cast.json': store.save(p, 'plan/cast.json', cast)}

    def voices(self, p, ctx, characters):
        available = {v['name'].casefold(): v for v in list_voices()}
        saved = people_voices()
        chosen = {}
        for c in characters:
            if c.name.casefold() in saved:
                chosen[c.id] = (saved[c.name.casefold()]['voice_id'], 'the voice saved for this person')
            elif c.name.casefold() in available:
                chosen[c.id] = (available[c.name.casefold()]['voice_id'], 'your voice with this name')
        rest = [c for c in characters if c.id not in chosen]
        if rest:
            names = sorted({v['name'] for v in available.values()} | {n for ns in PREMADE.values() for n in ns
                                                                       if n.casefold() in available})
            facts = {'characters': [c.model_dump(include={'id', 'name', 'gender', 'age', 'look'}) for c in rest],
                     'voice_names': names}
            answer = call(ctx, 'plan', self.name,
                          lambda level: briefs.voice_cast(playbooks.load('general'), facts), 'voice_cast')
            picks = {v['character']: v for v in answer['voices']}
            for c in rest:
                pick = picks.get(c.id)
                voice = available.get(pick['voice_name'].casefold()) if pick else None
                if voice is None:
                    voice = next((available[n.casefold()] for n in PREMADE.get(c.gender, ()) + PREMADE['unknown']
                                  if n.casefold() in available), None)
                if voice is None:
                    raise ValueError('No ElevenLabs voice is available for the characters.')
                chosen[c.id] = (voice['voice_id'], pick['why'] if pick else 'a stock voice of this gender')
        for c in characters:
            voice_id, why = chosen[c.id]
            c.voice.tts = TtsVoice(voice_id=voice_id)
            c.why = why


STEP = VoiceCastStep()
