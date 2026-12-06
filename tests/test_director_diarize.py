import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from backend.director.analysis import diarize as dz
from backend.director.analysis.voices import TEXT_ONLY_CONFIDENCE
from backend.director.schemas import Speakers, VoiceTraits
from backend.director.steps.diarize import STEP as DIARIZE
from backend.director.steps.voice_traits import STEP as VOICE_TRAITS
from backend.llm.api import LlmError
from tests.director_fakes import FakeLlm
from tests.fixtures.director.wp2.helpers import make_ctx, make_project, read, synth


def w(i, text, start, end, speaker=None, kind='word'):
    return {'i': i, 'text': text, 'start': start, 'end': end, 'type': kind, 'speaker': speaker}


SPEECH = [w(0, '[music]', 0.0, 0.5, None, 'audio_event'), w(1, 'Hi', 0.5, 0.8, 'speaker_0'),
          w(2, 'Doron,', 1.0, 1.4, 'speaker_0'), w(3, 'how', 2.1, 2.3, 'speaker_0'), w(4, 'Fine', 2.5, 2.9, 'speaker_1'),
          w(5, 'thanks.', 2.95, 3.4, 'speaker_1'), w(6, 'Good', 3.5, 3.9, 'speaker_0'), w(7, 'yes', 4.0, 4.2, 'speaker_2')]


def song_words(spans):
    """Two words per (start, end) span, the second ending a line with a comma."""
    out = []
    for start, end in spans:
        middle = (start + end) / 2
        out += [w(len(out), 'la', start, middle - 0.05), w(len(out) + 1, 'la,', middle, end)]
    return out


class SpeechTests(unittest.TestCase):
    def test_speaker_ids_turns_and_candidates(self):
        ids = dz.speaker_ids(SPEECH)
        self.assertEqual(ids, {'speaker_0': 'S1', 'speaker_1': 'S2', 'speaker_2': 'S3'})
        turns = dz.turns(SPEECH, ids)
        self.assertEqual([(t['speaker'], t['words']) for t in turns],
                         [('S1', (1, 2)), ('S1', (3, 3)), ('S2', (4, 5)), ('S1', (6, 6)), ('S3', (7, 7))])
        self.assertEqual(turns[0]['text'], 'Hi Doron,')          # a gap of 0.7 s starts a new turn of the same speaker
        cands = dz.cut_candidates(SPEECH)
        self.assertEqual([(c['t'], c['speaker_change']) for c in cands],
                         [(0.9, False), (1.75, False), (2.4, True)])      # gaps of 0.1 s are no candidates
        self.assertTrue(all(c['gap'] >= 0.12 for c in cands))
        self.assertEqual(dz.speaker_ids([w(0, 'la', 0, 1)]), {None: 'S1'})

    def test_summary_and_merge_suggestion_for_a_short_voice(self):
        ids = dz.speaker_ids(SPEECH)
        turns = dz.turns(SPEECH, ids)
        speakers = dz.speakers_summary(turns, ids)
        self.assertEqual([(s['id'], s['labels'], s['turns']) for s in speakers],
                         [('S1', ['speaker_0'], 3), ('S2', ['speaker_1'], 1), ('S3', ['speaker_2'], 1)])
        merges = dz.merge_suggestions(speakers, turns)
        self.assertEqual([(m['from'], m['into']) for m in merges], [('S2', 'S1'), ('S3', 'S1')])
        self.assertIn('short voice', merges[0]['why'])

    def test_step_writes_speakers_json_for_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            project = make_project(folder, audio={'upload_id': 'a' * 32 + '.mp3'}, format='podcast_interview')
            (project / 'analysis').mkdir()
            (project / 'analysis' / 'words.json').write_text(json.dumps({'duration': 5.0, 'words': SPEECH}),
                                                           encoding='utf-8')
            llm = FakeLlm(answers={})
            outputs = DIARIZE.run(project, make_ctx(project, llm=llm))
            self.assertEqual(list(outputs), ['analysis/speakers.json'])
            speakers = Speakers.model_validate(read(project, 'analysis/speakers.json'))
            self.assertEqual(len(speakers.turns), 5)
            self.assertEqual(speakers.song_lines, [])
            self.assertEqual(speakers.suggestions.speaker_merges[0].from_, 'S2')
            self.assertEqual(llm.requests, [])                   # no listening pass for speech


class SongTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.words = song_words(synth.LEAD[:1] + synth.CHOIR[:1] + synth.LEAD[1:] + synth.CHOIR[1:])

    def tearDown(self):
        self.temp.cleanup()

    def test_lines_split_at_gaps_and_punctuation(self):
        lines = dz.lines([w(0, 'a', 0, 0.3), w(1, 'b', 0.4, 0.6), w(2, 'c', 1.2, 1.5), w(3, 'd!', 1.6, 1.8),
                          w(4, 'e', 1.9, 2.0), w(5, '[x]', 2.0, 2.5, kind='audio_event')])
        self.assertEqual([l['words'] for l in lines], [[0, 1], [2, 3], [4]])

    def test_mid_side_on_the_stereo_fixture(self):
        path = synth.write_wav(self.root / 'vocals.wav', synth.lead_choir_stereo(synth.LEAD, synth.CHOIR, 10.0), 44100)
        labelled, usable, wordless = dz.song_lines(path, self.words)
        self.assertTrue(usable)
        self.assertEqual([l['voice'] for l in labelled], ['lead', 'choir', 'lead', 'choir'])
        self.assertTrue(all(l['method'] == 'mid_side' for l in labelled))
        self.assertLess(labelled[0]['ratio'], 0.05)
        self.assertGreater(labelled[1]['ratio'], 0.33)
        self.assertIsInstance(wordless, list)

    def test_mono_file_makes_the_method_unusable(self):
        stereo = synth.lead_choir_stereo(synth.LEAD, synth.CHOIR, 10.0)
        mono = stereo.mean(axis=1)
        path = synth.write_wav(self.root / 'mono.wav', np.stack([mono, mono], 1), 44100)
        labelled, usable, _ = dz.song_lines(path, self.words)
        self.assertFalse(usable)
        self.assertEqual({l['voice'] for l in labelled}, {'lead'})

    def test_silent_lines_are_none(self):
        stereo = synth.lead_choir_stereo(synth.LEAD, [], 10.0)
        path = synth.write_wav(self.root / 'lead.wav', stereo, 44100)
        labelled, _, _ = dz.song_lines(path, self.words)
        self.assertEqual([l['voice'] for l in labelled], ['lead', 'none', 'lead', 'none'])

    def test_listening_pass_merge(self):
        labelled = [{'start': 0, 'end': 1, 'voice': v, 'ratio': 0.1, 'n_words': 1, 'method': 'mid_side', 'singer': None}
                    for v in ('lead', 'lead', 'choir')]
        heard = {'lead_singers': 1, 'lines': [{'line': 1, 'voice': 'choir', 'singer_gender': 'male', 'confidence': 0.6},
                                              {'line': 2, 'voice': 'both', 'singer_gender': 'male', 'confidence': 0.9},
                                              {'line': 3, 'voice': 'choir', 'singer_gender': 'male', 'confidence': 0.95}]}
        merged = dz.merge_listening(labelled, heard, usable=True)
        self.assertEqual([(l['voice'], l['method']) for l in merged],
                         [('lead', 'mid_side'), ('both', 'listen'), ('choir', 'mid_side')])
        merged = dz.merge_listening(labelled, heard, usable=False)
        self.assertEqual([l['voice'] for l in merged], ['choir', 'both', 'choir'])
        self.assertEqual(dz.merge_listening(labelled, None, usable=False), labelled)

    def song_project(self, name='song', llm_lines=None):
        project = make_project(self.root / name, audio={'upload_id': 'a' * 32 + '.mp3'}, format='music_clip')
        (project / 'stems').mkdir()
        synth.write_wav(project / 'stems' / 'vocals.wav', synth.lead_choir_stereo(synth.LEAD, synth.CHOIR, 10.0), 44100)
        (project / 'analysis').mkdir()
        (project / 'analysis' / 'words.json').write_text(json.dumps({'duration': 10.0, 'words': self.words}),
                                                       encoding='utf-8')
        return project

    def test_step_runs_the_listening_pass_for_songs(self):
        project = self.song_project()
        answer = {'lead_singers': 2, 'lines': [{'line': n, 'voice': v, 'singer_gender': 'female', 'confidence': 0.9}
                                               for n, v in ((1, 'lead'), (2, 'choir'), (3, 'both'), (4, 'choir'))]}
        llm = FakeLlm(answers={'song_lines': answer})
        outputs = DIARIZE.run(project, make_ctx(project, llm=llm))
        self.assertEqual(sorted(outputs), ['analysis/song_listen.json', 'analysis/speakers.json'])
        call = llm.calls('song_lines')[0]
        self.assertEqual(call['role'], 'analyze_audio')
        self.assertEqual(call['attachments'], ['Part 1 = 0:00.00 to 0:10.00'])
        self.assertIn('4 0:08.00-0:09.50: la la,', call['user'])
        speakers = Speakers.model_validate(read(project, 'analysis/speakers.json'))
        self.assertEqual([l.voice for l in speakers.song_lines], ['lead', 'choir', 'both', 'choir'])
        self.assertEqual(speakers.song_lines[2].method, 'listen')
        self.assertEqual(read(project, 'analysis/song_listen.json')['lead_singers'], 2)

    def test_no_audio_model_keeps_mid_side(self):
        project = self.song_project('deaf')
        events = []
        llm = FakeLlm(answers={'song_lines': LlmError('UNSUPPORTED_ATTACHMENT')})
        DIARIZE.run(project, make_ctx(project, llm=llm, events=events))
        speakers = read(project, 'analysis/speakers.json')
        self.assertEqual([l['voice'] for l in speakers['song_lines']], ['lead', 'choir', 'lead', 'choir'])
        self.assertIsNone(read(project, 'analysis/song_listen.json')['lead_singers'])
        self.assertTrue(events)
        with self.assertRaises(LlmError):           # any other model error stops the step
            DIARIZE.run(project, make_ctx(project, llm=FakeLlm(answers={'song_lines': LlmError('PROVIDER_ERROR')})))


TRAITS = {'speakers': [
    {'id': 'S1', 'gender': 'male', 'age_range': '30-40', 'role': 'host', 'tone': 'dry', 'emotion_by_turn': {'T0': 'calm'},
     'language': 'en', 'is_character_voice': False, 'likely_name': None, 'name_evidence': None, 'same_as': None,
     'confidence': 0.8},
    {'id': 'S2', 'gender': 'female', 'age_range': '20-30', 'role': 'guest', 'confidence': 0.9}]}


class VoiceTraitsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = make_project(self.temp.name, audio={'upload_id': 'a' * 32 + '.mp3'}, format='podcast_interview',
                                    brief='A talk with Doron')
        speech = synth.speech_bursts(synth.SPEECH, 15.0)
        (self.project / 'audio').mkdir()
        synth.write_wav(self.project / 'audio' / 'source.wav', speech, 16000)
        words = []
        for n, (start, end, f0) in enumerate(synth.SPEECH):
            words.append(w(n, f'word{n}', start, end, 'speaker_0' if f0 == 120 else 'speaker_1'))
        ids = dz.speaker_ids(words)
        turns = dz.turns(words, ids)
        (self.project / 'analysis').mkdir()
        (self.project / 'analysis' / 'speakers.json').write_text(json.dumps(
            {'turns': turns, 'speakers': dz.speakers_summary(turns, ids)}), encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def test_clips_of_every_speaker_go_to_the_audio_model(self):
        llm = FakeLlm(answers={'voice_traits': TRAITS})
        outputs = VOICE_TRAITS.run(self.project, make_ctx(self.project, llm=llm))
        self.assertEqual(list(outputs), ['analysis/voice_traits.json'])
        call = llm.calls('voice_traits')[0]
        self.assertEqual(call['role'], 'analyze_audio')
        self.assertEqual(len(call['attachments']), 5)          # every turn is under 20 s: all of them, longest first
        self.assertTrue(call['attachments'][0].startswith('Clip 1 = speaker S1, turn T2, 3.5 s'))
        self.assertIn('A talk with Doron', call['user'])
        doc = read(self.project, 'analysis/voice_traits.json')
        VoiceTraits.model_validate(doc)
        self.assertEqual((doc['model'], doc['text_only'], doc['song']), ('fake', False, None))
        self.assertEqual(doc['speakers'][1]['gender'], 'female')

    def test_text_only_fallback_caps_confidence(self):
        llm = FakeLlm(answers={'voice_traits': TRAITS}, connected={'analyze_audio': False, 'plan': True,
                                                                     'write': True, 'check': True})
        VOICE_TRAITS.run(self.project, make_ctx(self.project, llm=llm))
        calls = llm.calls('voice_traits')
        self.assertEqual([c['role'] for c in calls], ['analyze_audio', 'plan'])
        self.assertEqual(calls[1]['attachments'], [])
        doc = read(self.project, 'analysis/voice_traits.json')
        self.assertTrue(doc['text_only'])
        self.assertTrue(all(s['confidence'] <= TEXT_ONLY_CONFIDENCE for s in doc['speakers']))

    def test_nothing_connected_raises_not_connected(self):
        llm = FakeLlm(answers={'voice_traits': TRAITS}, connected={'analyze_audio': False, 'plan': False,
                                                                     'write': False, 'check': False})
        with self.assertRaises(LlmError) as error:
            VOICE_TRAITS.run(self.project, make_ctx(self.project, llm=llm))
        self.assertEqual(error.exception.code, 'NOT_CONNECTED')

    def test_song_takes_lead_singers_from_the_listening_pass(self):
        data = json.loads((self.project / 'input.json').read_text(encoding='utf-8'))
        data['format'] = 'music_clip'
        (self.project / 'input.json').write_text(json.dumps(data), encoding='utf-8')
        (self.project / 'analysis' / 'song_listen.json').write_text('{"lead_singers": 2, "lines": []}', encoding='utf-8')
        VOICE_TRAITS.run(self.project, make_ctx(self.project, llm=FakeLlm(answers={'voice_traits': TRAITS})))
        self.assertEqual(read(self.project, 'analysis/voice_traits.json')['song'], {'lead_singers': 2})


if __name__ == '__main__':
    unittest.main()
