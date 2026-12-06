"""transcribe (design 8.3): ElevenLabs Scribe v3. Songs run on the vocal stem and on the mix and keep the better
answer; speech runs once (on the vocals when music plays under the voices). A squeezed answer is transcribed again in
overlapping chunks; known words (exact_words) are aligned and kept as `spoken`."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from ..analysis import scribe, squeeze
from ..analysis.audio_io import cut, decode, duration, rms_curve
from ..analysis.files import audio_kind, file_hash, folder, read, read_input, write
from ..schemas import Words
from .base import Ctx

TAIL_LOUD_DB = -35.0
SHORT_CLIP = 60.0           # seconds: a first answer in another language than the brief's is asked again
SCRIPTS = (('he', re.compile('[א-ת]')), ('ar', re.compile('[ء-ي]')), ('ru', re.compile('[а-яА-Я]')))
LETTERS = re.compile(r'[^\W\d_]')
THREE_LETTER = {'heb': 'he', 'ara': 'ar', 'rus': 'ru', 'eng': 'en'}
COUNTS = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
          'שני': 2, 'שתי': 2, 'שלושה': 3, 'שלוש': 3, 'ארבעה': 4, 'ארבע': 4}
SPEAKER_COUNT = re.compile(r'(?<!\w)(\d|' + '|'.join(COUNTS) + r')\s+(?:speakers|voices|people|דוברים|דוברות|קולות|'
                           r'אנשים)(?!\w)', re.I)


def plausible(words: list[dict]) -> int:
    return sum(1 for w in words if w['type'] == 'word' and 0.04 <= w['end'] - w['start'] <= 3.0)


def tail_loud(path: Path, words: list[dict]) -> bool:
    spoken = [w['end'] for w in words if w['type'] == 'word']
    if not spoken:
        return False
    curve = rms_curve(decode(path, 8000), 8000)
    tail = curve[int(max(spoken)) + 1:]
    return bool(tail.size) and float(np.median(tail)) > TAIL_LOUD_DB


def brief_language(brief: str) -> str | None:
    """The brief's language when its letters are mostly one non-Latin script (Hebrew, Arabic, Russian); a Latin brief
    names no single language."""
    letters = len(LETTERS.findall(brief or ''))
    for code, pattern in SCRIPTS:
        if letters and len(pattern.findall(brief)) / letters > 0.5:
            return code
    return None


def stated_speakers(brief: str) -> int | None:
    """The number of speakers the brief states ("two speakers", "3 voices"), sent to Scribe as num_speakers."""
    found = SPEAKER_COUNT.search(brief or '')
    if not found:
        return None
    value = found.group(1).lower()
    count = int(value) if value.isdigit() else COUNTS[value]
    return count if count >= 1 else None


def same_language(answer: str | None, wanted: str) -> bool:
    code = (answer or '').lower()
    return THREE_LETTER.get(code, code[:2]) == wanted


class Transcribe:
    name = 'transcribe'
    code_version = 2
    needs = ('stems',)

    def applies(self, p) -> bool:
        return read_input(p).audio is not None

    def inputs(self, p) -> dict:
        inp = read_input(p)
        return {'source': file_hash(p, 'audio/source.wav'), 'vocals': file_hash(p, 'stems/vocals.wav'),
                'stems': file_hash(p, 'stems/stems.json'), 'format': inp.format, 'language': inp.options.language,
                'exact_words': inp.exact_words.model_dump(), 'brief_language': brief_language(inp.brief),
                'speakers': stated_speakers(inp.brief)}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        root, inp = folder(p), read_input(p)
        key = scribe.elevenlabs_key()
        stems = read(p, 'stems/stems.json') or {}
        source = root / 'audio' / 'source.wav'
        vocals = root / 'stems' / 'vocals.wav'
        has_vocals = vocals.is_file()
        language = inp.options.language
        total = duration(source)
        if audio_kind(inp, stems) == 'music':
            tries = ([('vocals', vocals)] if has_vocals else []) + [('mix', source)]
            mode = 'song'
        else:
            tries = [('vocals', vocals)] if has_vocals and stems.get('music_bed') else [('mix', source)]
            mode = 'speech'
        speakers = stated_speakers(inp.brief) if mode == 'speech' else None
        wanted = None if language else brief_language(inp.brief)
        answers = []
        for order, (name, path) in enumerate(tries):
            asked = language
            answer = scribe.transcribe(path, mode, num_speakers=speakers, language=asked, key=key)
            if wanted and total <= SHORT_CLIP and answer.get('language') and not same_language(answer['language'], wanted):
                asked = wanted
                answer = scribe.transcribe(path, mode, num_speakers=speakers, language=asked, key=key)
                ctx.log({'type': 'note', 'step': self.name, 'message': f'Transcribed again in the language of the brief ({wanted}).'})
            squeezed = squeeze.looks_squeezed(answer['words'], total, tail_loud(path, answer['words']))
            answers.append((not squeezed, plausible(answer['words']), -order, name, path, answer, squeezed, asked))
        _, _, _, name, path, answer, squeezed, asked = max(answers, key=lambda a: a[:3])
        words = answer['words']
        chunks = [{'start': 0.0, 'end': round(total, 3)}]
        if squeezed:
            plan = squeeze.chunk_plan(total)
            results = []
            for n, (start, end) in enumerate(plan):
                piece = cut(path, start, end - start, root / 'work' / f'chunk_{n}.wav', ar=44100, ffmpeg=ctx.ffmpeg)
                results.append(scribe.transcribe(piece, mode, num_speakers=speakers, language=asked,
                                                 key=key)['words'])
            words = squeeze.merge_chunks(results, plan)
            chunks = [{'start': round(s, 3), 'end': round(e, 3)} for s, e in plan]
            ctx.log({'type': 'note', 'step': self.name, 'message': 'The transcript was squeezed; transcribed again in parts.'})
        words = [{**w, 'i': i} for i, w in enumerate(words)]
        aligned = False
        if inp.exact_words.kind != 'none' and inp.exact_words.value.strip():
            words = scribe.apply_alignment(words, scribe.forced_align(path, inp.exact_words.value, key=key))
            aligned = True
        doc = Words(engine=scribe.MODEL, source=name, language=answer.get('language'), duration=round(total, 3),
                    squeeze_repaired=squeezed, chunks=chunks, aligned_to_text=aligned, words=words)
        return {'analysis/words.json': write(p, 'analysis/words.json', doc)}


STEP = Transcribe()
