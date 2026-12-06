"""voice_traits (design 8.5): gender, age, role, tone, emotion, language, likely name and same_as per speaker from
short clips to an audio model, or from the transcript alone (text_only, confidence at most 0.5: the cast review gate
is forced on)."""
from __future__ import annotations
from pathlib import Path
from ..analysis.files import audio_kind, file_hash, folder, read, read_input, write
from ..analysis.voices import sample_clips, traits
from ..schemas import VoiceTraits
from .base import Ctx


class VoiceTraitsStep:
    name = 'voice_traits'
    code_version = 1
    needs = ('diarize',)

    def applies(self, p) -> bool:
        return read_input(p).audio is not None

    def inputs(self, p) -> dict:
        inp = read_input(p)
        return {'speakers': file_hash(p, 'analysis/speakers.json'), 'listen': file_hash(p, 'analysis/song_listen.json'),
                'vocals': file_hash(p, 'stems/vocals.wav'), 'source': file_hash(p, 'audio/source.wav'),
                'brief': inp.brief}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        root, inp = folder(p), read_input(p)
        speakers = read(p, 'analysis/speakers.json')
        vocals = root / 'stems' / 'vocals.wav'
        src = vocals if vocals.is_file() else root / 'audio' / 'source.wav'
        clips = sample_clips(speakers, src, root / 'work' / 'voice_clips', ctx.ffmpeg)
        song = audio_kind(inp, read(p, 'stems/stems.json')) == 'music'
        answer, result, text_only = traits(ctx.llm, clips, speakers, inp.brief, song)
        summary = None
        if song:
            heard = (read(p, 'analysis/song_listen.json') or {}).get('lead_singers')
            lead = heard if heard is not None else (answer.get('song') or {}).get('lead_singers')
            summary = {'lead_singers': lead} if lead is not None else None
        doc = VoiceTraits(model=result.model, auth_mode=result.auth_mode, song=summary,
                          speakers=answer['speakers']).model_dump(by_alias=True)
        doc['text_only'] = text_only
        if text_only:
            ctx.log({'type': 'note', 'step': self.name, 'message': 'No model could listen to the voices; the traits '
                     'come from the transcript.'})
        return {'analysis/voice_traits.json': write(p, 'analysis/voice_traits.json', doc)}


STEP = VoiceTraitsStep()
