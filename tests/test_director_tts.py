import base64
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx
import numpy as np
from backend.director.analysis import audio_io, tts
from backend.director.analysis.audio_io import ffmpeg_exe, read_wav
from backend.director.steps.tts import STEP as TTS
from tests.fixtures.director.wp2.helpers import Router, http, make_ctx, make_project, own_key, read, synth

LEVELS = {'v-dana': -32.0, 'v-avi': -12.0}       # the two voices come back far apart; the step levels both
SECONDS = 1.5


def spoken(request: httpx.Request, scratch: Path, cut_tags=True) -> httpx.Response:
    """A Text to Dialogue answer: each input is SECONDS of a tone at its voice's level, as a real MP3, with the
    character alignment spread over its span."""
    body = json.loads(request.content)
    sr = 44100
    pieces, chars, starts, ends, segments = [], [], [], [], []
    for n, item in enumerate(body['inputs']):
        t = np.arange(int(SECONDS * sr)) / sr
        pieces.append(np.sin(2 * np.pi * (200 + 80 * n) * t) * np.sqrt(2) * 10 ** (LEVELS[item['voice_id']] / 20))
        text = item['text'] + (' ' if n < len(body['inputs']) - 1 else '')
        first = len(chars)
        step = (SECONDS - 0.2) / len(text)
        for k, c in enumerate(text):
            chars.append(c)
            starts.append(round(n * SECONDS + 0.1 + k * step, 3))
            ends.append(round(n * SECONDS + 0.1 + (k + 1) * step, 3))
        segments.append({'voice_id': item['voice_id'], 'start_time_seconds': n * SECONDS,
                         'end_time_seconds': (n + 1) * SECONDS, 'character_start_index': first,
                         'character_end_index': len(chars), 'dialogue_input_index': n})
    wav = synth.write_wav(scratch / 'answer.wav', np.concatenate(pieces).astype(np.float32), sr)
    mp3 = scratch / 'answer.mp3'
    subprocess.run([ffmpeg_exe(), '-y', '-v', 'error', '-i', str(wav), '-c:a', 'libmp3lame', '-b:a', '128k', str(mp3)],
                   check=True, creationflags=audio_io.NO_WINDOW)
    return httpx.Response(200, json={'audio_base64': base64.b64encode(mp3.read_bytes()).decode(),
                                     'alignment': {'characters': chars, 'character_start_times_seconds': starts,
                                                   'character_end_times_seconds': ends},
                                     'voice_segments': segments})


class TtsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        self.turns = [{'speaker': 'C1', 'text': 'Hello there friend.', 'acting': 'warm'},
                      {'speaker': 'C2', 'text': 'Good to see you!'},
                      {'speaker': 'C1', 'text': 'Shall we start?', 'sound_tag': 'laughs'}]
        self.voices = {'C1': 'v-dana', 'C2': 'v-avi'}

    def tearDown(self):
        self.temp.cleanup()

    def test_text_and_batches(self):
        self.assertEqual(tts.turn_text(self.turns[0]), '[warm] Hello there friend.')
        self.assertEqual(tts.turn_text(self.turns[2]), '[laughs] Shall we start?')
        self.assertEqual(tts.batches(self.turns, self.voices), [[0, 1, 2]])
        many = [{'speaker': f'C{n}', 'text': 'Hi.'} for n in range(1, 13)]
        voices = {t['speaker']: f'v{n}' for n, t in enumerate(many)}
        self.assertEqual([len(b) for b in tts.batches(many, voices)], [10, 2])
        long = [{'speaker': 'C1', 'text': 'x' * 1500}, {'speaker': 'C1', 'text': 'y' * 600}, {'speaker': 'C1', 'text': 'z' * 2500}]
        self.assertEqual(tts.batches(long, {'C1': 'v'}), [[0], [1], [2]])

    def test_alignment_words_skip_tags_and_keep_the_input(self):
        text = '[warm] Hi, Dana. <break time="1s"/> שָׁלוֹם'
        answer = {'alignment': {'characters': list(text), 'character_start_times_seconds': [i * 0.1 for i in range(len(text))],
                                'character_end_times_seconds': [i * 0.1 + 0.1 for i in range(len(text))]},
                  'voice_segments': [{'character_start_index': 0, 'character_end_index': 16, 'dialogue_input_index': 0},
                                     {'character_start_index': 16, 'character_end_index': len(text), 'dialogue_input_index': 1}]}
        words = tts.alignment_words(answer, offset=10.0)
        self.assertEqual([w['text'] for w in words], ['Hi', 'Dana', 'שלום'])
        self.assertEqual([w['input'] for w in words], [0, 0, 1])
        self.assertAlmostEqual(words[0]['start'], 10.7)
        self.assertAlmostEqual(words[1]['end'], 11.6)

    def test_dialogue_levels_speakers_and_maps_words(self):
        router = Router([('POST', 'text-to-dialogue', lambda r: spoken(r, self.scratch))])
        with http(router), patch.object(tts, 'MAX_CHARS', 45):
            out, words, speakers = tts.dialogue(self.turns, self.voices, self.root / 'out' / 'source.wav',
                                                self.root / 'work', key='el-test-key')
        self.assertEqual(len(router.calls('text-to-dialogue')), 2)             # 45 characters per request
        first = json.loads(router.requests[0].content)
        self.assertEqual(first['model_id'], 'eleven_v4')
        self.assertEqual(first['inputs'], [{'text': '[warm] Hello there friend.', 'voice_id': 'v-dana'},
                                           {'text': 'Good to see you!', 'voice_id': 'v-avi'}])
        self.assertEqual(router.requests[0].headers['xi-api-key'], 'el-test-key')
        self.assertEqual([w['text'] for w in words], ['Hello', 'there', 'friend', 'Good', 'to', 'see', 'you', 'Shall', 'we', 'start'])
        self.assertEqual([w['i'] for w in words], list(range(10)))
        self.assertEqual({w['speaker'] for w in words[:3]} | {w['speaker'] for w in words[7:]}, {'C1'})
        self.assertGreater(words[7]['start'], 2 * SECONDS)                      # the second request starts after the first
        samples, rate = read_wav(out)
        self.assertEqual((rate, samples.shape[1]), (44100, 2))
        self.assertAlmostEqual(len(samples) / rate, 3 * SECONDS, delta=0.15)  # MP3 padding
        self.assertEqual([s['id'] for s in speakers['speakers']], ['S1', 'S2'])
        self.assertEqual([t['speaker'] for t in speakers['turns']], ['S1', 'S2', 'S1'])
        for turn in speakers['turns']:
            piece = audio_io.write_wav(self.root / f"check_{turn['start']}.wav",
                                       samples[int(turn['start'] * rate):int(turn['end'] * rate)], rate)
            self.assertAlmostEqual(tts.loudness(piece), -18.0, delta=1.0)

    def test_v4_unknown_falls_back_to_v3_and_errors_surface(self):
        router = Router([('POST', 'text-to-dialogue', [httpx.Response(422, json={'detail': 'model'}),
                                                      lambda r: spoken(r, self.scratch)])])
        with http(router):
            tts.dialogue(self.turns[:1], self.voices, self.root / 'a.wav', self.root / 'work', key='k')
        self.assertEqual([json.loads(r.content)['model_id'] for r in router.requests], ['eleven_v4', 'eleven_v3'])
        router = Router([('POST', 'text-to-dialogue', [httpx.Response(503), httpx.Response(503), lambda r: spoken(r, self.scratch)])])
        with http(router):
            tts.dialogue(self.turns[:1], self.voices, self.root / 'b.wav', self.root / 'work', key='k')
        self.assertEqual(len(router.requests), 3)
        router = Router([('POST', 'text-to-dialogue', httpx.Response(401, text='invalid api key'))])
        with http(router), self.assertRaisesRegex(tts.ScribeError, '401'):
            tts.dialogue(self.turns[:1], self.voices, self.root / 'c.wav', self.root / 'work', key='k')
        self.assertEqual(len(router.requests), 1)

    def test_list_voices(self):
        router = Router([('GET', '/v1/voices', httpx.Response(200, json={'voices': [
            {'voice_id': 'v1', 'name': 'Rachel', 'category': 'premade', 'labels': {'gender': 'female'}},
            {'voice_id': 'v2', 'name': 'Mine', 'category': 'cloned', 'labels': None}]}))])
        with http(router):
            voices = tts.list_voices('k')
        self.assertEqual(voices, [{'voice_id': 'v1', 'name': 'Rachel', 'category': 'premade', 'labels': {'gender': 'female'}},
                                  {'voice_id': 'v2', 'name': 'Mine', 'category': 'cloned', 'labels': {}}])

    def write_plan(self, project, voices=None):
        (project / 'plan').mkdir()
        (project / 'plan' / 'script_text.json').write_text(json.dumps({'turns': self.turns + [{'speaker': 'C2', 'text': ' '}]}),
                                                           encoding='utf-8')
        cast = {'characters': [{'id': c, 'name': c, 'kind': 'human', 'voice': {'tts': {'voice_id': v}} if v else {}}
                               for c, v in (voices or self.voices).items()]}
        (project / 'plan' / 'cast.json').write_text(json.dumps(cast), encoding='utf-8')

    def test_step(self):
        project = make_project(self.root / 'p', options={'voice_mode': 'tts', 'language': 'en'})
        self.assertTrue(TTS.applies(project))
        self.assertFalse(TTS.applies(make_project(self.root / 'audio', audio={'upload_id': 'd' * 32 + '.wav'})))
        self.assertFalse(TTS.applies(make_project(self.root / 'model', options={'voice_mode': 'model'})))
        self.write_plan(project)
        before = TTS.inputs(project)
        router = Router([('POST', 'text-to-dialogue', lambda r: spoken(r, self.scratch))])
        with http(router), own_key():
            outputs = TTS.run(project, make_ctx(project))
        self.assertEqual(sorted(outputs), ['analysis/speakers.json', 'analysis/words.json', 'audio/mix44.wav', 'audio/source.wav'])
        doc = read(project, 'analysis/words.json')
        self.assertEqual((doc['engine'], doc['source'], doc['language']), ('elevenlabs_dialogue', 'tts', 'en'))
        self.assertEqual(len(doc['words']), 10)
        self.assertEqual(len(read(project, 'analysis/speakers.json')['turns']), 3)
        (project / 'plan' / 'script_text.json').write_text('{"turns": []}', encoding='utf-8')
        self.assertNotEqual(TTS.inputs(project), before)

    def test_a_character_without_a_voice_stops_the_step(self):
        project = make_project(self.root / 'nv', options={'voice_mode': 'tts'})
        self.write_plan(project, {'C1': 'v-dana', 'C2': None})
        with self.assertRaisesRegex(ValueError, 'Character C2 has no voice'):
            TTS.run(project, make_ctx(project))


if __name__ == '__main__':
    unittest.main()
