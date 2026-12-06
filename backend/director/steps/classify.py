"""classify (design 8.8): the format of the piece. The user's choice is copied without a call."""
from __future__ import annotations
from ..plan import briefs, playbooks, store
from ..plan.stepkit import PlanStep, call
from ..schemas import Beats, Classify, Refs, Speakers, VoiceTraits, Words


class ClassifyStep(PlanStep):
    name = 'classify'
    needs = ('refs_analysis',)
    reads = ('input.json', 'analysis/words.json', 'analysis/speakers.json', 'analysis/beats.json',
             'analysis/voice_traits.json', 'analysis/refs.json', 'plan/script_text.json')

    def run(self, p, ctx):
        data = store.input_of(p)
        if data.format != 'auto':
            result = Classify(format=data.format, confidence=1.0, why='chosen by the user',
                              language=data.options.language, user_forced=True)
            return {'analysis/classify.json': store.save(p, 'analysis/classify.json', result)}
        words = store.load(p, 'analysis/words.json', Words)
        speakers = store.load(p, 'analysis/speakers.json', Speakers) or Speakers()
        beats = store.load(p, 'analysis/beats.json', Beats)
        traits = store.load(p, 'analysis/voice_traits.json', VoiceTraits)
        refs = store.load(p, 'analysis/refs.json', Refs) or Refs()
        spoken = [w.text for w in (words.words if words else []) if w.type == 'word']
        facts = {
            'brief': data.brief, 'duration': words.duration if words else None,
            'words': ' '.join(spoken[:600]),
            'audio_events': sorted({w.text for w in (words.words if words else []) if w.type == 'audio_event'}),
            'speakers': [{'id': s.id, 'seconds': s.seconds, 'turns': s.turns} for s in speakers.speakers],
            'voice_traits': [t.model_dump(include={'id', 'gender', 'role', 'tone', 'is_character_voice'})
                             for t in (traits.speakers if traits else [])],
            'song_lines': {v: sum(l.voice == v for l in speakers.song_lines) for v in ('lead', 'choir', 'both')},
            'beats': beats.model_dump(include={'bpm', 'score', 'flux_mean', 'onbeat_ratio'}) if beats else None,
            'references': [r.model_dump(include={'kind', 'show', 'faces', 'look'}) for r in refs.images],
        }
        answer = call(ctx, 'plan', self.name, lambda level: briefs.classify(playbooks.load('general'), facts),
                      'classify')
        result = Classify(**answer, user_forced=False)
        return {'analysis/classify.json': store.save(p, 'analysis/classify.json', result)}


STEP = ClassifyStep()
