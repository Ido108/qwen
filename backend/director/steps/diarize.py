"""diarize (design 8.4, no_stems.md): turns, cut candidates, speakers and merge suggestions from the Scribe speaker
labels; for songs the sung lines, with lead, choir or both from the listening pass on the full mix.
analysis/song_listen.json keeps the listening answer (lead_singers feeds the voice_traits and duet steps)."""
from __future__ import annotations
from pathlib import Path
from ..analysis import diarize as dz
from ..analysis.files import audio_kind, file_hash, folder, read, read_input, write
from ..analysis.voices import listen_song_lines
from ..schemas import Speakers
from .base import Ctx


class Diarize:
    name = 'diarize'
    code_version = 2
    needs = ('transcribe',)

    def applies(self, p) -> bool:
        return read_input(p).audio is not None

    def inputs(self, p) -> dict:
        inp = read_input(p)
        return {'words': file_hash(p, 'analysis/words.json'), 'source': file_hash(p, 'audio/source.wav'),
                'format': inp.format,
                'exact_words': inp.exact_words.kind if inp.exact_words.value.strip() else 'none'}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        root, inp = folder(p), read_input(p)
        words = read(p, 'analysis/words.json')['words']
        ids = dz.speaker_ids(words)
        turn_list = dz.turns(words, ids)
        speakers = dz.speakers_summary(turn_list, ids)
        doc = {'turns': turn_list, 'speakers': speakers, 'cut_candidates': dz.cut_candidates(words),
               'song_lines': [],
               'suggestions': {'speaker_merges': dz.merge_suggestions(speakers, turn_list)}}
        outputs = {}
        if audio_kind(p, inp) == 'music':
            heard = listen_song_lines(ctx.llm, root / 'audio' / 'source.wav', dz.lines(words),
                                      root / 'work' / 'listen', ctx.ffmpeg)
            if heard is None:
                ctx.log({'type': 'note', 'step': self.name, 'message': 'No model could listen to the song lines.'})
            doc.update(song_lines=dz.merge_listening(dz.song_lines(words), heard))
            outputs['analysis/song_listen.json'] = write(p, 'analysis/song_listen.json', {
                'lead_singers': heard['lead_singers'] if heard else None, 'lines': heard['lines'] if heard else []})
        outputs['analysis/speakers.json'] = write(p, 'analysis/speakers.json', Speakers.model_validate(doc))
        return outputs


STEP = Diarize()
