"""tts (design 8.9, no audio and voice_mode tts): the written script spoken by ElevenLabs Text to Dialogue with each
character's voice; the alignment gives analysis/words.json and analysis/speakers.json directly, then the pipeline goes
on as for an audio project."""
from __future__ import annotations
from pathlib import Path
from ..analysis import tts
from ..analysis.audio_io import duration, to_wav
from ..analysis.files import file_hash, folder, read, read_input, write
from ..schemas import Speakers, Words
from .base import Ctx


class Tts:
    name = 'tts'
    code_version = 1
    needs = ('voice_cast',)

    def applies(self, p) -> bool:
        inp = read_input(p)
        return inp.audio is None and inp.options.voice_mode == 'tts'

    def inputs(self, p) -> dict:
        return {'script': file_hash(p, 'plan/script_text.json'), 'cast': file_hash(p, 'plan/cast.json')}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        root = folder(p)
        script = read(p, 'plan/script_text.json')
        cast = read(p, 'plan/cast.json')
        voices = {c['id']: c['voice']['tts']['voice_id'] for c in cast['characters']
                  if (c.get('voice') or {}).get('tts')}
        turns = [t for t in script['turns'] if t.get('text', '').strip()]
        for turn in turns:
            if turn['speaker'] not in voices:
                raise ValueError(f"Character {turn['speaker']} has no voice. Choose a voice in the cast table.")
        source, words, speakers = tts.dialogue(turns, voices, root / 'audio' / 'source.wav', root / 'work' / 'tts',
                                               ctx.ffmpeg)
        mix = to_wav(source, root / 'audio' / 'mix44.wav', ac=2, ar=44100, ffmpeg=ctx.ffmpeg)
        total = round(duration(source), 3)
        doc = Words(engine='elevenlabs_dialogue', source='tts', language=read_input(p).options.language, duration=total,
                    chunks=[{'start': 0.0, 'end': total}], words=words)
        return {'audio/source.wav': source, 'audio/mix44.wav': mix,
                'analysis/words.json': write(p, 'analysis/words.json', doc),
                'analysis/speakers.json': write(p, 'analysis/speakers.json', Speakers.model_validate(speakers))}


STEP = Tts()
