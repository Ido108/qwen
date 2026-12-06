"""structure (design 8.8): sections, story beats and hooks. Code checks the sections (contiguous, inside the audio,
labels of the format); a bad answer gets one repair call, then the deterministic fallback."""
from __future__ import annotations
import re
import wave
import numpy as np
from ..plan import briefs, gridding, store
from ..plan.stepkit import PlanStep, call, is_music, playbook_of
from ..schemas import Beats, Section, Speakers, Structure, Words

MUSIC_LABELS = ('intro', 'verse', 'pre_chorus', 'chorus', 'bridge', 'solo', 'instrumental', 'outro')
SNAP = 0.5


def loudness(p, step: float) -> str:
    """One digit 0 to 9 per step of audio/mix44.wav (RMS relative to the loudest step); '' when the file is missing."""
    file = store.path(p, 'audio/mix44.wav')
    if not file.is_file():
        return ''
    with wave.open(str(file)) as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if width != 2:
            return ''
        data = np.frombuffer(wav.readframes(wav.getnframes()), np.int16).astype(np.float32)
    mono = data.reshape(-1, channels).mean(axis=1)
    size = max(1, int(rate * step))
    rms = np.array([np.sqrt(np.mean(mono[i:i + size] ** 2)) for i in range(0, len(mono), size)])
    return ''.join(str(int(v)) for v in np.clip(np.round(9 * rms / (rms.max() or 1)), 0, 9))


def check(sections: list[Section], duration: float, labels: tuple[str, ...]) -> tuple[list[Section], list[str]]:
    """Snap small gaps (under 0.5 s), then report what is still wrong."""
    issues = []
    sections = sorted(sections, key=lambda s: s.start)
    if not sections:
        return [], ['no sections']
    fixed = []
    for n, s in enumerate(sections):
        start = 0.0 if n == 0 and s.start <= SNAP else (fixed[-1].end if fixed and abs(s.start - fixed[-1].end) <= SNAP
                                                        else s.start)
        end = duration if n == len(sections) - 1 and abs(s.end - duration) <= SNAP else s.end
        fixed.append(Section(label=s.label, start=round(start, 3), end=round(min(end, duration), 3)))
    if fixed[0].start != 0:
        issues.append('the first section must start at 0')
    if abs(fixed[-1].end - duration) > 1e-3:
        issues.append(f'the last section must end at {duration}')
    for a, b in zip(fixed, fixed[1:]):
        if abs(b.start - a.end) > 1e-3:
            issues.append(f'a gap or an overlap between {a.end} and {b.start}')
    issues += [f'{s.label} at {s.start} has no length' for s in fixed if s.end <= s.start]
    issues += [f'the label {s.label} is not one of {", ".join(labels)}' for s in fixed if s.label not in labels]
    return fixed, issues


def fallback(words: Words | None, speakers: Speakers | None, duration: float, fmt: str) -> list[Section]:
    """Music: instrumental where no word is sung for more than 4 s, verse elsewhere. Speech: one segment (or act) per
    60 s, cut at the nearest pause."""
    spoken = [w for w in (words.words if words else []) if w.type == 'word']
    if fmt == 'music_clip':
        spans, last = [], 0.0
        for w in spoken:
            if w.start - last > 4:
                spans.append(['instrumental', last, w.start])
            if spans and spans[-1][0] == 'verse':
                spans[-1][2] = w.end
            else:
                spans.append(['verse', w.start, w.end])
            last = w.end
        if duration - last > 4 or not spans:
            spans.append(['instrumental', last, duration])
        for a, b in zip(spans, spans[1:]):
            b[1] = a[2]
        spans[0][1], spans[-1][2] = 0.0, duration
        return [Section(label=label, start=round(a, 3), end=round(b, 3)) for label, a, b in spans]
    label = 'act' if fmt == 'story_ad' else 'segment'
    pauses = [c.t for c in (speakers.cut_candidates if speakers else [])]
    cuts, t = [0.0], 60.0
    while t < duration - 20:
        cuts.append(min(pauses, key=lambda c: abs(c - t)) if pauses else t)
        t = cuts[-1] + 60
    cuts = sorted(set(cuts))
    return [Section(label=label, start=a, end=b) for a, b in zip(cuts, cuts[1:] + [duration])]


class StructureStep(PlanStep):
    name = 'structure'
    needs = ('classify',)
    reads = ('input.json', 'analysis/words.json', 'analysis/speakers.json', 'analysis/beats.json',
             'analysis/classify.json', 'plan/script_text.json')

    def run(self, p, ctx):
        pb = playbook_of(p)
        words = store.load(p, 'analysis/words.json', Words)
        speakers = store.load(p, 'analysis/speakers.json', Speakers)
        beats = store.load(p, 'analysis/beats.json', Beats)
        data = store.input_of(p)
        music = is_music(p)
        duration = words.duration if words else round(sum(t['seconds'] for t in estimated(p)), 3)
        labels = MUSIC_LABELS if music else ('act',) if pb.name == 'story_ad' else ('segment',)
        lines = gridding.timeline_lines(words, speakers, music, store.edits_of(p).speakers)
        facts = {
            'format': pb.name, 'duration': duration, 'brief': data.brief,
            'lines': [{'id': l['id'], 'start': l['start'], 'end': l['end'], 'speaker': l['speaker'],
                       'voice': l['voice'], 'text': l['text']} for l in lines],
            'beat_grid': beats.model_dump(include={'bpm', 'phase', 'bar'}) if beats else None,
            'loudness': {'step_seconds': round(beats.beat, 4) if beats and music else 1.0,
                         'levels': loudness(p, beats.beat if beats and music else 1.0)},
            'lyric_tags': re.findall(r'\[[^\]]{1,40}\]', data.exact_words.value or '')
            if data.exact_words.kind == 'lyrics' else [],
        }
        sections, issues, answer = [], ['no answer'], None
        if words:
            for attempt in range(2):
                answer = call(ctx, 'plan', self.name, lambda level: briefs.structure(pb, facts, issues if attempt
                                                                                       else ()), 'structure')
                sections, issues = check([Section.model_validate(s) for s in answer['sections']], duration, labels)
                if not issues:
                    break
        if issues:
            ctx.log({'type': 'fallback', 'step': self.name, 'issues': issues})
            sections = fallback(words, speakers, duration, pb.name)
            answer = answer or {}
        result = Structure(sections=sections, story_beats=(answer or {}).get('story_beats', []),
                           hooks=(answer or {}).get('hooks', []))
        return {'analysis/structure.json': store.save(p, 'analysis/structure.json', result)}


def estimated(p) -> list[dict]:
    """voice_mode model without audio: the length of each turn from its text (Hebrew 13 characters per second, other
    languages 15) plus 0.6 s, design 8.9."""
    script = store.load(p, 'plan/script_text.json') or {}
    out, t = [], 0.0
    for n, turn in enumerate(script.get('turns', [])):
        rate = 13 if re.search(r'[\u0590-\u05ff]', turn['text']) else 15
        seconds = round(len(turn['text']) / rate + 0.6, 3)
        out.append({'id': f'L{n}', 'start': round(t, 3), 'end': round(t + seconds, 3), 'seconds': seconds,
                    'speaker': 'S' + turn['speaker'][1:], 'voice': None, 'singer': None, 'text': turn['text']})
        t += seconds
    return out


STEP = StructureStep()
