import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx
import numpy as np
from backend.director import settings
from backend.director.analysis import scribe, squeeze
from backend.director.analysis.files import StepBlocked
from backend.director.schemas import Words
from backend.director.steps.duet import STEP as DUET
from backend.director.steps.transcribe import STEP as TRANSCRIBE
from tests.fixtures.director.wp2.helpers import (Router, form, http, make_ctx, make_project, own_key, read,
                                                 scribe_answer, synth)

WORDS = [('Hello', 0.5, 0.9, 'speaker_0'), ('there,', 1.0, 1.4, 'speaker_0'), ('[laughs]', 1.5, 2.0, None, 'audio_event'),
         ('Hi', 3.0, 3.3, 'speaker_1')]


def wav(path: Path, seconds: float = 4.0, stereo: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = synth.speech_bursts([(0.5, 1.5, 140), (3.0, 3.4, 220)], seconds, sr=16000)
    return synth.write_wav(path, np.stack([samples, samples], 1) if stereo else samples, 16000)


class FieldTests(unittest.TestCase):
    def test_speech_and_song_fields(self):
        self.assertEqual(scribe.fields('speech'), {'timestamps_granularity': 'word', 'diarize': 'true',
                                                   'tag_audio_events': 'true', 'numbers_format': 'words'})
        song = scribe.fields('song')
        self.assertEqual(song['diarize'], 'false')              # F4: songs never diarize in the first pass
        self.assertEqual(song['temperature'], '0')
        self.assertNotIn('language_code', song)
        self.assertEqual(scribe.fields('song', diarize=True, num_speakers=2)['num_speakers'], '2')
        self.assertNotIn('num_speakers', scribe.fields('song', num_speakers=2))     # only with diarize
        self.assertEqual(scribe.fields('speech', language='he')['language_code'], 'he')

    def test_parse_drops_spacing_and_keeps_audio_events(self):
        answer = scribe.parse(scribe_answer(WORDS).json())
        self.assertEqual([w['text'] for w in answer['words']], ['Hello', 'there,', '[laughs]', 'Hi'])
        self.assertEqual(answer['words'][2]['type'], 'audio_event')
        self.assertEqual(answer['words'][3]['speaker'], 'speaker_1')
        self.assertEqual(answer['language'], 'eng')


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.audio = wav(Path(self.temp.name) / 'a.wav')

    def tearDown(self):
        self.temp.cleanup()

    def test_request_shape(self):
        with http(Router([('POST', '/speech-to-text', scribe_answer(WORDS))])) as router:
            answer = scribe.transcribe(self.audio, 'song', key='k1')
        request = router.requests[0]
        self.assertEqual(str(request.url), 'https://api.elevenlabs.io/v1/speech-to-text')
        self.assertEqual(request.headers['xi-api-key'], 'k1')
        fields = form(request)
        self.assertEqual(fields['model_id'], 'scribe_v3')
        self.assertEqual(fields['diarize'], 'false')
        self.assertIn(b'filename="a.wav"', request.read())
        self.assertEqual(len(answer['words']), 4)

    def test_retries_twice_on_busy_answers_then_succeeds(self):
        waits = []
        router = Router([('POST', '/speech-to-text', [httpx.Response(503), httpx.Response(429), scribe_answer(WORDS)])])
        with http(router), patch.object(scribe, '_sleep', waits.append):
            scribe.transcribe(self.audio, 'speech', key='k')
        self.assertEqual(len(router.requests), 3)
        self.assertEqual(waits, [1.5, 3.0])

    def test_gives_up_after_three_tries_and_never_retries_a_client_error(self):
        with http(Router([('POST', '/speech-to-text', [httpx.Response(502)])])) as router:
            with self.assertRaises(scribe.ScribeError):
                scribe.transcribe(self.audio, 'speech', key='k')
        self.assertEqual(len(router.requests), 3)
        with http(Router([('POST', '/speech-to-text', httpx.Response(400, json={'detail': 'bad'}))])) as router:
            with self.assertRaises(scribe.ScribeError):
                scribe.transcribe(self.audio, 'speech', key='k')
        self.assertEqual(len(router.requests), 1)

    def test_timeout_is_not_retried(self):
        with http(Router([('POST', '/speech-to-text', httpx.ReadTimeout('slow'))])) as router:
            with self.assertRaises(scribe.ScribeError):
                scribe.transcribe(self.audio, 'speech', key='k')
        self.assertEqual(len(router.requests), 1)

    def test_empty_answer_with_an_id_reads_the_kept_transcript(self):
        router = Router([('POST', '/speech-to-text', scribe_answer([], transcription_id='abc')),
                         ('GET', '/speech-to-text/transcripts/abc', scribe_answer(WORDS))])
        with http(router):
            answer = scribe.transcribe(self.audio, 'speech', key='k')
        self.assertEqual(len(answer['words']), 4)
        self.assertEqual(answer['transcription_id'], 'abc')

    def test_forced_alignment(self):
        router = Router([('POST', '/forced-alignment', httpx.Response(200, json={'words': [
            {'text': 'Hello', 'start': 0.5, 'end': 0.9}, {'text': 'there', 'start': 1.0, 'end': 1.4}]}))])
        with http(router):
            aligned = scribe.forced_align(self.audio, 'Hello there', key='k')
        self.assertEqual(form(router.requests[0]), {'text': 'Hello there'})
        words = scribe.apply_alignment([{'text': 'Helo', 'start': 0.45, 'end': 0.85, 'type': 'word'},
                                        {'text': '[music]', 'start': 0.0, 'end': 3.0, 'type': 'audio_event'},
                                        {'text': 'dare', 'start': 1.05, 'end': 1.5, 'type': 'word'},
                                        {'text': 'extra', 'start': 5.0, 'end': 5.5, 'type': 'word'}], aligned)
        self.assertEqual([w['spoken'] for w in words], ['Hello', None, 'there', None])


class SqueezeTests(unittest.TestCase):
    def word(self, start, length=0.2):
        return {'text': 'x', 'start': start, 'end': start + length, 'type': 'word'}

    def test_detection(self):
        normal = [self.word(t) for t in np.arange(0, 95, 0.5)]
        self.assertFalse(squeeze.looks_squeezed(normal, 100.0))
        crammed = [self.word(t) for t in np.arange(0, 80, 0.5)] + [self.word(90 + k * 0.01, 0.01) for k in range(5)]
        self.assertTrue(squeeze.looks_squeezed(crammed, 100.0))         # tiny words in the last 15% (and 5 in 1 s)
        burst = [self.word(t) for t in np.arange(0, 50, 0.5)] + [self.word(60 + k * 0.1, 0.08) for k in range(9)]
        self.assertTrue(squeeze.looks_squeezed(burst, 100.0))           # 9 words start inside 1 s
        early = [self.word(t) for t in np.arange(0, 60, 0.5)]
        self.assertFalse(squeeze.looks_squeezed(early, 100.0, tail_loud=False))
        self.assertTrue(squeeze.looks_squeezed(early, 100.0, tail_loud=True))

    def test_chunk_plan_and_merge(self):
        self.assertEqual(squeeze.chunk_plan(100.0), [(0.0, 100.0)])
        self.assertEqual(squeeze.chunk_plan(400.0), [(0.0, 150.0), (140.0, 290.0), (280.0, 400.0)])
        plan = [(0.0, 150.0), (140.0, 260.0)]
        first = [self.word(t) for t in (10.0, 143.0, 144.6, 146.0, 149.5)]
        second = [self.word(t) for t in (3.0, 4.6, 6.0, 9.5, 50.0)]      # 143, 144.6, 146, 149.5, 190 in song time
        merged = squeeze.merge_chunks([first, second], plan)
        self.assertEqual([round(w['start'], 2) for w in merged], [10.0, 143.0, 144.6, 146.0, 149.5, 190.0])
        self.assertEqual([w['i'] for w in merged], list(range(6)))


class KeyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patches = [patch.object(settings, 'KEY_FILE', root / 'elevenlabs.dpapi'),
                        patch.object(settings, 'SETTINGS_FILE', root / 'director-settings.json'),
                        patch.dict(os.environ, {}, clear=False)]
        for item in self.patches:
            item.start()
        os.environ.pop('ELEVENLABS_API_KEY', None)
        scribe._moise_cache.clear()
        self.moise = {'MOISE_SERVER_URL': 'https://moise.example', 'MOISE_RELAY_TOKEN': 'relay-token'}

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        scribe._moise_cache.clear()
        self.temp.cleanup()

    def relay(self, key='moise-el-key'):
        return Router([('GET', '/api/download-file', httpx.Response(200, json={'ELEVENLABS_API_KEY': key}))])

    def test_own_saved_key_first_then_env(self):
        with patch('backend.moise_remote.setting', side_effect=lambda n: self.moise.get(n, '')), http(self.relay()) as router:
            os.environ['ELEVENLABS_API_KEY'] = 'env-key'
            self.assertEqual(scribe.elevenlabs_key(), 'env-key')
            settings.save_elevenlabs_key('saved-key')
            self.assertTrue(settings.KEY_FILE.is_file())
            self.assertNotIn(b'saved-key', settings.KEY_FILE.read_bytes())     # DPAPI, never plain text
            self.assertEqual(scribe.elevenlabs_key(), 'saved-key')
            settings.save_elevenlabs_key('')
            self.assertFalse(settings.KEY_FILE.exists())
        self.assertEqual(router.requests, [])                  # Moise is never asked while the own source is set

    def test_moise_only_when_enabled_and_the_key_never_logged(self):
        with patch('backend.moise_remote.setting', side_effect=lambda n: self.moise.get(n, '')):
            with http(self.relay()) as router:
                with self.assertRaises(StepBlocked) as blocked:
                    scribe.elevenlabs_key()
                self.assertEqual(blocked.exception.reason, 'elevenlabs_key')
                self.assertEqual(router.requests, [])
            settings.set_elevenlabs_source('moise')
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            root = logging.getLogger()
            level = root.level
            root.addHandler(handler)
            root.setLevel(logging.DEBUG)
            try:
                with http(self.relay()) as router:
                    self.assertEqual(scribe.elevenlabs_key(), 'moise-el-key')
                    self.assertEqual(scribe.elevenlabs_key(), 'moise-el-key')     # kept in memory
            finally:
                root.removeHandler(handler)
                root.setLevel(level)
            self.assertEqual(len(router.requests), 1)
            request = router.requests[0]
            self.assertEqual(request.headers['authorization'], 'Bearer relay-token')
            self.assertEqual(request.url.params['file'], 'api_keys_override.json')
            self.assertIn('key found', stream.getvalue())
            self.assertNotIn('moise-el-key', stream.getvalue())
            self.assertNotIn('relay-token', stream.getvalue())

    def test_relay_token_is_never_sent_to_a_plain_http_address(self):
        self.moise['MOISE_SERVER_URL'] = 'http://moise.example'
        with patch('backend.moise_remote.setting', side_effect=lambda n: self.moise.get(n, '')):
            settings.set_elevenlabs_source('moise')
            self.assertFalse(settings.status()['moise_available'])
            with http(self.relay()) as router, self.assertRaises(StepBlocked):
                scribe.elevenlabs_key()
            self.assertEqual(router.requests, [])

    def test_status_and_save(self):
        with patch('backend.moise_remote.setting', return_value=''):
            self.assertEqual(settings.status(), {'elevenlabs_saved': False, 'elevenlabs_source': 'own',
                                                 'moise_available': False})
            self.assertEqual(settings.save({'elevenlabs_key': 'abc', 'elevenlabs_source': 'moise'}),
                             {'elevenlabs_saved': True, 'elevenlabs_source': 'moise', 'moise_available': False})
            self.assertEqual(settings.save({'elevenlabs_key': ''})['elevenlabs_saved'], False)
            with self.assertRaises(ValueError):
                settings.save({'elevenlabs_source': 'other'})


def by_file(answers: dict):
    """A Scribe rule that answers by the uploaded file name."""
    def answer(request):
        body = request.read()
        for name, response in answers.items():
            if f'filename="{name}"'.encode() in body:
                return response
        return httpx.Response(500)
    return answer


class TranscribeStepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def project(self, fmt, stems=None, vocals=True, **fields):
        folder = make_project(self.root / fmt, audio={'upload_id': 'b' * 32 + '.mp3'}, format=fmt, **fields)
        wav(folder / 'audio' / 'source.wav', stereo=True)
        if vocals:
            wav(folder / 'stems' / 'vocals.wav', stereo=True)
        (folder / 'stems').mkdir(exist_ok=True)
        (folder / 'stems' / 'stems.json').write_text(json.dumps(stems or {}), encoding='utf-8')
        return folder

    def test_song_runs_on_vocals_and_mix_and_keeps_the_more_plausible(self):
        folder = self.project('music_clip')
        few = scribe_answer([('la', 0.5, 0.9)])
        many = scribe_answer([('la', 0.5, 0.9), ('li', 1.0, 1.3), ('lo', 3.0, 3.3)])
        with own_key(), http(Router([('POST', '/speech-to-text', by_file({'vocals.wav': few, 'source.wav': many}))])) as router:
            TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertEqual([form(r)['diarize'] for r in router.requests], ['false', 'false'])
        words = Words.model_validate(read(folder, 'analysis/words.json'))
        self.assertEqual(words.source, 'mix')
        self.assertEqual(len(words.words), 3)
        self.assertEqual(words.engine, 'scribe_v3')
        same = scribe_answer([('la', 0.5, 0.9)])
        with own_key(), http(Router([('POST', '/speech-to-text', same)])):
            TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertEqual(read(folder, 'analysis/words.json')['source'], 'vocals')        # a tie goes to the vocals

    def test_speech_runs_once_with_diarize_on_the_mix_without_a_music_bed(self):
        folder = self.project('podcast_interview', stems={'music_bed': False})
        with own_key(), http(Router([('POST', '/speech-to-text', scribe_answer(WORDS))])) as router:
            outputs = TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertEqual(list(outputs), ['analysis/words.json'])
        self.assertEqual(len(router.requests), 1)
        self.assertEqual(form(router.requests[0])['diarize'], 'true')
        self.assertIn(b'filename="source.wav"', router.requests[0].read())
        words = read(folder, 'analysis/words.json')
        self.assertEqual([w['i'] for w in words['words']], [0, 1, 2, 3])
        self.assertEqual(words['chunks'], [{'start': 0.0, 'end': 4.0}])
        folder = self.project('dialogue_scene', stems={'music_bed': True})
        with own_key(), http(Router([('POST', '/speech-to-text', scribe_answer(WORDS))])) as router:
            TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertIn(b'filename="vocals.wav"', router.requests[0].read())

    def test_squeezed_answer_is_transcribed_again_in_chunks(self):
        folder = self.project('podcast_interview', vocals=False)
        crammed = scribe_answer([('w', 0.5 + k * 0.05, 0.53 + k * 0.05) for k in range(12)])
        events = []
        chunk_answers = [scribe_answer([('a', 0.5, 0.9)]), scribe_answer([('b', 1.0, 1.5)])]
        router = Router([('POST', '/speech-to-text', [crammed] + chunk_answers)])
        with own_key(), http(router), patch.object(squeeze, 'chunk_plan', lambda d: [(0.0, 3.0), (2.0, d)]):
            TRANSCRIBE.run(folder, make_ctx(folder, events=events))
        words = read(folder, 'analysis/words.json')
        self.assertTrue(words['squeeze_repaired'])
        self.assertEqual(words['chunks'], [{'start': 0.0, 'end': 3.0}, {'start': 2.0, 'end': 4.0}])
        self.assertEqual([(w['text'], w['start']) for w in words['words']], [('a', 0.5), ('b', 3.0)])
        self.assertEqual(len(router.requests), 3)
        self.assertTrue(events)

    def test_exact_words_are_aligned(self):
        folder = self.project('podcast_interview', vocals=False, exact_words={'kind': 'script', 'value': 'Hello there. Hi'})
        router = Router([('POST', '/speech-to-text', scribe_answer(WORDS)),
                         ('POST', '/forced-alignment', httpx.Response(200, json={'words': [
                             {'text': 'Hello', 'start': 0.5, 'end': 0.9}, {'text': 'there.', 'start': 1.0, 'end': 1.4},
                             {'text': 'Hi', 'start': 3.0, 'end': 3.3}]}))])
        with own_key(), http(router):
            TRANSCRIBE.run(folder, make_ctx(folder))
        words = read(folder, 'analysis/words.json')
        self.assertTrue(words['aligned_to_text'])
        self.assertEqual([w['spoken'] for w in words['words']], ['Hello', 'there.', None, 'Hi'])

    def test_brief_states_the_speakers_and_its_language_is_asked_again(self):
        folder = self.project('podcast_interview', stems={'music_bed': False}, brief='שיחה בין שני דוברים על מוזיקה')
        events = []
        router = Router([('POST', '/speech-to-text', [scribe_answer(WORDS, language='eng'),
                                                      scribe_answer(WORDS, language='heb')])])
        with own_key(), http(router):
            TRANSCRIBE.run(folder, make_ctx(folder, events=events))
        sent = [form(r) for r in router.requests]
        self.assertEqual([f.get('num_speakers') for f in sent], ['2', '2'])
        self.assertEqual([f.get('language_code') for f in sent], [None, 'he'])
        self.assertEqual(read(folder, 'analysis/words.json')['language'], 'heb')
        self.assertTrue(events)
        folder = self.project('dialogue_scene', stems={'music_bed': False}, brief='שיחה קצרה')
        with own_key(), http(Router([('POST', '/speech-to-text', scribe_answer(WORDS, language='heb'))])) as router:
            TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertEqual(len(router.requests), 1)                   # the right language: asked once
        self.assertNotIn('num_speakers', form(router.requests[0]))

    def test_squeeze_repair_keeps_the_language_of_the_retry(self):
        folder = self.project('podcast_interview', stems={'music_bed': False}, brief='שיחה בין שני דוברים')
        crammed = [('w', 0.5 + k * 0.05, 0.53 + k * 0.05) for k in range(12)]
        router = Router([('POST', '/speech-to-text', [scribe_answer(crammed, language='eng'),
                                                      scribe_answer(crammed, language='heb'),
                                                      scribe_answer([('a', 0.5, 0.9)], language='heb'),
                                                      scribe_answer([('b', 1.0, 1.5)], language='heb')])])
        with own_key(), http(router), patch.object(squeeze, 'chunk_plan', lambda d: [(0.0, 3.0), (2.0, d)]):
            TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertEqual([form(r).get('language_code') for r in router.requests], [None, 'he', 'he', 'he'])
        self.assertTrue(read(folder, 'analysis/words.json')['squeeze_repaired'])

    def test_brief_helpers(self):
        from backend.director.steps.transcribe import brief_language, same_language, stated_speakers
        self.assertEqual(brief_language('קליפ לשיר על הים'), 'he')
        self.assertIsNone(brief_language('A clip about the sea'))
        self.assertIsNone(brief_language(''))
        self.assertEqual(stated_speakers('An interview, 3 speakers'), 3)
        self.assertEqual(stated_speakers('Two voices talk'), 2)
        self.assertIsNone(stated_speakers('two of them'))
        self.assertTrue(same_language('heb', 'he'))
        self.assertTrue(same_language('he', 'he'))
        self.assertFalse(same_language('eng', 'he'))

    def test_no_key_blocks(self):
        folder = self.project('podcast_interview')
        with patch('backend.director.settings.own_key', return_value=''), \
                patch('backend.director.settings.elevenlabs_source', return_value='own'):
            with self.assertRaises(StepBlocked) as blocked:
                TRANSCRIBE.run(folder, make_ctx(folder))
        self.assertEqual(blocked.exception.reason, 'elevenlabs_key')

    def test_inputs_follow_the_audio_and_the_words(self):
        folder = self.project('podcast_interview')
        before = TRANSCRIBE.inputs(folder)
        self.assertEqual(before, TRANSCRIBE.inputs(folder))
        wav(folder / 'audio' / 'source.wav', seconds=5.0)
        self.assertNotEqual(before['source'], TRANSCRIBE.inputs(folder)['source'])


LINES = [  # lead lines 1 and 3 by one voice, 2 and 4 by another, 5 is the choir
    {'start': 1.0, 'end': 2.0, 'voice': 'lead', 'ratio': 0.0, 'n_words': 2, 'method': 'mid_side', 'singer': None},
    {'start': 3.0, 'end': 4.0, 'voice': 'lead', 'ratio': 0.0, 'n_words': 2, 'method': 'mid_side', 'singer': None},
    {'start': 5.0, 'end': 6.0, 'voice': 'lead', 'ratio': 0.0, 'n_words': 2, 'method': 'mid_side', 'singer': None},
    {'start': 7.0, 'end': 8.0, 'voice': 'lead', 'ratio': 0.0, 'n_words': 2, 'method': 'mid_side', 'singer': None},
    {'start': 9.0, 'end': 10.0, 'voice': 'choir', 'ratio': 0.9, 'n_words': 2, 'method': 'mid_side', 'singer': None}]
HEARD = [{'line': n, 'voice': 'lead', 'singer_gender': g, 'confidence': 0.9}
         for n, g in ((1, 'male'), (2, 'female'), (3, 'male'), (4, 'female'))]


class DuetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def project(self, name, brief='', lead_singers=1, heard=HEARD, references=()):
        folder = make_project(self.root / name, audio={'upload_id': 'c' * 32 + '.mp3'}, format='music_clip',
                              brief=brief, references=list(references))
        wav(folder / 'stems' / 'vocals.wav', 11.0, stereo=True)
        wav(folder / 'audio' / 'source.wav', 11.0, stereo=True)
        (folder / 'stems' / 'stems.json').write_text('{"song_like": true}', encoding='utf-8')
        (folder / 'analysis').mkdir()
        (folder / 'analysis' / 'speakers.json').write_text(json.dumps({'song_lines': LINES, 'turns': [], 'speakers': []}),
                                                         encoding='utf-8')
        (folder / 'analysis' / 'song_listen.json').write_text(json.dumps(
            {'mid_side_usable': True, 'lead_singers': lead_singers, 'lines': heard}), encoding='utf-8')
        return folder

    def test_applies_only_with_two_singers(self):
        self.assertFalse(DUET.applies(self.project('one', heard=[h | {'singer_gender': 'male'} for h in HEARD])))
        self.assertTrue(DUET.applies(self.project('listen', lead_singers=2, heard=[])))
        self.assertTrue(DUET.applies(self.project('brief', brief='A duet about summer', heard=[])))
        refs = [{'image_id': f'{n}' * 32 + '.png', 'role_hint': 'lead singer'} for n in (1, 2)]
        self.assertTrue(DUET.applies(self.project('refs', references=refs, heard=[])))
        self.assertTrue(DUET.applies(self.project('switch')))       # male then female lead lines, confident
        speech = make_project(self.root / 'speech', audio={'upload_id': 'c' * 32 + '.mp3'}, format='podcast_interview')
        self.assertFalse(DUET.applies(speech))

    def sung(self, speakers):
        words = []
        for (start, _), speaker in zip(((1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)), speakers):
            words += [('la', start + 0.1, start + 0.4, speaker), ('la', start + 0.5, start + 0.9, speaker)]
        return scribe_answer(words)

    def test_trusted_split_sends_diarize_on_the_vocals(self):
        folder = self.project('trusted', lead_singers=2)
        router = Router([('POST', '/speech-to-text', self.sung(['speaker_0', 'speaker_1', 'speaker_0', 'speaker_1']))])
        with own_key(), http(router):
            outputs = DUET.run(folder, make_ctx(folder))
        self.assertEqual(list(outputs), ['analysis/singers.json'])
        fields = form(router.requests[0])
        self.assertEqual((fields['diarize'], fields['num_speakers']), ('true', '2'))
        self.assertIn(b'filename="vocals.wav"', router.requests[0].read())
        singers = read(folder, 'analysis/singers.json')
        self.assertEqual(singers['method'], 'scribe')
        self.assertFalse(singers['check'])
        self.assertEqual([l['singer'] for l in singers['lines']], ['S1', 'S2', 'S1', 'S2'])
        self.assertEqual({s['id']: s['gender'] for s in singers['singers']}, {'S1': 'male', 'S2': 'female'})
        from backend.director.analysis.files import speakers_with_singers
        merged = speakers_with_singers(folder)
        self.assertEqual([l['singer'] for l in merged['song_lines']], ['S1', 'S2', 'S1', 'S2', None])

    def test_split_failing_the_checks_falls_back_to_the_heard_genders(self):
        folder = self.project('one_voice', lead_singers=2)
        events = []
        with own_key(), http(Router([('POST', '/speech-to-text', self.sung(['speaker_0'] * 4))])):
            DUET.run(folder, make_ctx(folder, events=events))
        singers = read(folder, 'analysis/singers.json')
        self.assertEqual(singers['method'], 'listen')
        self.assertTrue(singers['check'])
        self.assertEqual([l['singer'] for l in singers['lines']], ['S1', 'S2', 'S1', 'S2'])
        self.assertTrue(events)
        folder = self.project('wrong_genders', lead_singers=2)       # a 50/50 split that disagrees with the voices
        with own_key(), http(Router([('POST', '/speech-to-text',
                                      self.sung(['speaker_0', 'speaker_0', 'speaker_1', 'speaker_1']))])):
            DUET.run(folder, make_ctx(folder))
        self.assertEqual(read(folder, 'analysis/singers.json')['method'], 'listen')


if __name__ == '__main__':
    unittest.main()
