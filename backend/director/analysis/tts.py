"""Speech when there is no audio (design 8.9): ElevenLabs Text to Dialogue with timestamps, voices per character, each
speaker leveled to -18 LUFS, and the character alignment turned into words and speakers (moise generateDialogAudio and
lib/sceneVideo/wordTimeline.js)."""
from __future__ import annotations
import base64
import json
import re
import subprocess
from pathlib import Path
import numpy as np
from .audio_io import NO_WINDOW, ffmpeg_exe, read_wav, to_wav, write_wav
from .diarize import cut_candidates, speakers_summary, turns as make_turns
from . import scribe
from .scribe import RETRY_STATUS, ScribeError, elevenlabs_key

API = 'https://api.elevenlabs.io/v1'
DIALOGUE_URL = f'{API}/text-to-dialogue/with-timestamps'
VOICES_URL = f'{API}/voices'
MODEL = 'eleven_v4'
FALLBACK_MODEL = 'eleven_v3'
MAX_VOICES = 10
MAX_CHARS = 2000
TARGET_LUFS = -18.0
RATE = 44100
EDGE = re.compile(r'^[\s"\'“”„׳״.,!?;:()\-…]+|[\s"\'“”„׳״.,!?;:()\-…]+$')
NIKUD = re.compile('[\u0591-\u05c7]')


def list_voices(key: str | None = None) -> list[dict]:
    """The ElevenLabs voices of the key: [{voice_id, name, category, labels}] (GET /v1/voices)."""
    key = key or elevenlabs_key()
    with scribe._client(60) as client:
        response = client.get(VOICES_URL, headers={'xi-api-key': key})
    if response.status_code != 200:
        raise ScribeError(f'ElevenLabs answered {response.status_code}: {response.text[:300]}')
    return [{'voice_id': v['voice_id'], 'name': v.get('name', ''), 'category': v.get('category'),
             'labels': v.get('labels') or {}} for v in response.json().get('voices', [])]


def turn_text(turn: dict) -> str:
    tags = ''.join(f'[{t}] ' for t in (turn.get('acting'), turn.get('sound_tag')) if t)
    return (tags + turn['text']).strip()


def batches(turns: list[dict], voices: dict[str, str]) -> list[list[int]]:
    """Consecutive turns per request: at most 10 voices and about 2000 characters (a single longer turn goes alone)."""
    out: list[list[int]] = []
    chars, used = 0, set()
    for n, turn in enumerate(turns):
        length, voice = len(turn_text(turn)), voices[turn['speaker']]
        if out and (chars + length > MAX_CHARS or (voice not in used and len(used) >= MAX_VOICES)):
            out.append([])
            chars, used = 0, set()
        if not out:
            out.append([])
        out[-1].append(n)
        chars += length
        used.add(voice)
    return out


def _request(inputs: list[dict], key: str) -> dict:
    for model in (MODEL, FALLBACK_MODEL):
        for attempt in range(3):
            with scribe._client(300) as client:
                response = client.post(DIALOGUE_URL, headers={'xi-api-key': key},
                                       json={'inputs': inputs, 'model_id': model})
            if response.status_code in RETRY_STATUS and attempt < 2:
                scribe._sleep(1.5 * (attempt + 1))
                continue
            break
        if response.status_code == 200:
            return {**response.json(), 'model': model}
        if response.status_code not in (400, 404, 422) or model == FALLBACK_MODEL:
            raise ScribeError(f'ElevenLabs answered {response.status_code}: {response.text[:300]}')
    raise ScribeError('ElevenLabs did not answer.')


def plain_word(text: str) -> str:
    return EDGE.sub('', NIKUD.sub('', re.sub(r'\[[^\]]*\]|<[^>]*>', '', text)))


def alignment_words(answer: dict, offset: float) -> list[dict]:
    """Words of one request: a run of characters between spaces, tags in [..] or <..> left out; each word keeps the
    dialogue input index its characters belong to (voice_segments)."""
    alignment = answer.get('alignment') or {}
    chars = alignment.get('characters') or []
    starts = alignment.get('character_start_times_seconds') or []
    ends = alignment.get('character_end_times_seconds') or []
    input_at = [-1] * len(chars)
    for segment in answer.get('voice_segments') or []:
        for i in range(max(0, segment['character_start_index']), min(len(chars), segment['character_end_index'])):
            input_at[i] = segment['dialogue_input_index']
    words, current, depth = [], None, 0

    def flush():
        nonlocal current
        if current and plain_word(current['spoken']):
            words.append({**current, 'text': plain_word(current['spoken'])})
        current = None

    for i, entry in enumerate(chars):
        for c in str(entry):
            if c in '[<':
                flush()
                depth += 1
                continue
            if c in ']>':
                depth = max(0, depth - 1)
                continue
            if depth:
                continue
            if c.isspace():
                flush()
                continue
            if current and current['input'] != input_at[i]:
                flush()
            if not current:
                current = {'spoken': '', 'start': offset + starts[i], 'end': offset + ends[i], 'input': input_at[i]}
            current['spoken'] += c
            current['end'] = max(current['end'], offset + ends[i])
    flush()
    return [w for w in words if w['input'] >= 0]


def loudness(path: Path, ffmpeg: str | None = None) -> float | None:
    """Integrated loudness (LUFS) by the first pass of ffmpeg loudnorm; None for silence."""
    result = subprocess.run([ffmpeg_exe(ffmpeg), '-nostdin', '-hide_banner', '-i', str(path), '-af',
                             'loudnorm=print_format=json', '-f', 'null', '-'], capture_output=True, timeout=300,
                            creationflags=NO_WINDOW)
    text = result.stderr.decode(errors='replace')
    try:
        value = float(json.loads(text[text.rindex('{'):text.rindex('}') + 1])['input_i'])
    except (ValueError, KeyError):
        return None
    return value if value > -70 else None


def level_speakers(samples: np.ndarray, spans: dict[str, list[tuple[float, float]]], work: Path,
                   ffmpeg: str | None = None) -> np.ndarray:
    """One fixed gain per speaker so its own turns measure -18 LUFS (measured on the speaker's turn spans alone)."""
    out = samples.copy()
    for speaker, own in spans.items():
        pieces = [samples[int(a * RATE):int(b * RATE)] for a, b in own if b > a]
        if not pieces:
            continue
        probe = write_wav(work / f'level_{speaker}.wav', np.concatenate(pieces), RATE)
        measured = loudness(probe, ffmpeg)
        if measured is None:
            continue
        gain = 10 ** ((TARGET_LUFS - measured) / 20)
        for a, b in own:
            out[int(a * RATE):int(b * RATE)] *= gain
    return np.clip(out, -1, 1)


def dialogue(turns: list[dict], voices: dict[str, str], out: Path, work: Path, ffmpeg: str | None = None,
             key: str | None = None) -> tuple[Path, list[dict], dict]:
    """turns: [{speaker: 'C1', text, acting?, sound_tag?}], voices: {character id: voice id}. Writes `out` (stereo
    44.1 kHz WAV) and returns (out, words for words.json, speakers.json dict). Speaker labels are the character ids."""
    key = key or elevenlabs_key()
    work.mkdir(parents=True, exist_ok=True)
    audio, words, offset = [], [], 0.0
    for n, group in enumerate(batches(turns, voices)):
        inputs = [{'text': turn_text(turns[i]), 'voice_id': voices[turns[i]['speaker']]} for i in group]
        answer = _request(inputs, key)
        encoded = work / f'part_{n}.mp3'
        encoded.write_bytes(base64.b64decode(answer.get('audio_base64') or ''))
        samples, _ = read_wav(to_wav(encoded, work / f'part_{n}.wav', ac=2, ar=RATE, ffmpeg=ffmpeg))
        for word in alignment_words(answer, offset):
            turn = turns[group[word['input']]]
            words.append({'text': word['text'], 'start': round(word['start'], 3), 'end': round(word['end'], 3),
                          'type': 'word', 'speaker': turn['speaker'], 'turn': group[word['input']]})
        audio.append(samples)
        offset += len(samples) / RATE
    joined = np.concatenate(audio) if audio else np.zeros((0, 2), np.float32)
    words.sort(key=lambda w: (w['start'], w['end']))
    by_turn: dict[int, list[dict]] = {}
    for w in words:
        by_turn.setdefault(w['turn'], []).append(w)
    spans: dict[str, list[tuple[float, float]]] = {}
    for own in by_turn.values():
        spans.setdefault(own[0]['speaker'], []).append((own[0]['start'], max(w['end'] for w in own)))
    write_wav(out, level_speakers(joined, spans, work, ffmpeg), RATE)
    words = [{'i': i, 'text': w['text'], 'start': w['start'], 'end': w['end'], 'type': 'word', 'speaker': w['speaker'],
              'spoken': None} for i, w in enumerate(words)]
    ids = {}
    for w in words:
        ids.setdefault(w['speaker'], f'S{len(ids) + 1}')
    turn_list = make_turns(words, ids)
    speakers = {'turns': turn_list, 'speakers': speakers_summary(turn_list, ids),
                'cut_candidates': cut_candidates(words), 'song_lines': [], 'wordless_voice': [],
                'suggestions': {'speaker_merges': []}}
    return Path(out), words, speakers
