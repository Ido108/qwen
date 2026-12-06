"""ElevenLabs Scribe v3 over REST, never Whisper (design 8.3; moise lib/elevenlabsScribe.js), forced alignment, and
the ElevenLabs key. Keys and tokens are never logged or written: the log says only "key found"."""
from __future__ import annotations
import logging
import threading
import time
from pathlib import Path
import httpx
from .files import StepBlocked

API = 'https://api.elevenlabs.io/v1'
STT_URL = f'{API}/speech-to-text'
ALIGN_URL = f'{API}/forced-alignment'
MODEL = 'scribe_v3'
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
RETRIES = 2                     # extra tries after the first, 1.5 s x attempt apart
TIMEOUT = 600.0
MOISE_BACKOFF = (2, 8, 30)      # design 17: ElevenLabs and Moise network errors
MOISE_KEY_SECONDS = 600
SPEECH_FIELDS = {'timestamps_granularity': 'word', 'diarize': True, 'tag_audio_events': True, 'numbers_format': 'words'}
SONG_FIELDS = {'timestamps_granularity': 'word', 'temperature': 0, 'tag_audio_events': True, 'numbers_format': 'words',
               'diarize': False}
NO_KEY = ('Add an ElevenLabs key on the Director page (Settings, ElevenLabs key) to transcribe the audio, '
          'or turn on "Use the Moise key".')

log = logging.getLogger('director.scribe')
_sleep = time.sleep
_moise_lock = threading.Lock()
_moise_cache: dict = {}


class ScribeError(RuntimeError):
    pass


def _client(timeout: float) -> httpx.Client:
    """The one place the HTTP client is made (tests put a MockTransport here)."""
    return httpx.Client(timeout=timeout)


def fields(mode: str, diarize: bool | None = None, num_speakers: int | None = None,
           language: str | None = None) -> dict[str, str]:
    """The multipart fields besides model_id and file: 'speech' or 'song' (design 8.3, F4)."""
    values = dict(SONG_FIELDS if mode == 'song' else SPEECH_FIELDS)
    if diarize is not None:
        values['diarize'] = diarize
    if num_speakers and values['diarize']:
        values['num_speakers'] = num_speakers
    if language:
        values['language_code'] = language
    return {k: ('true' if v is True else 'false' if v is False else str(v)) for k, v in values.items()}


def _moise_key() -> str:
    from ..settings import elevenlabs_source
    if elevenlabs_source() != 'moise':
        return ''
    with _moise_lock:
        if _moise_cache.get('key') and _moise_cache['until'] > time.time():
            return _moise_cache['key']
        from ...moise_remote import server_url, setting
        # server_url() answers only https (or a local http) address, so the relay token never travels in clear text.
        url, token = server_url(), setting('MOISE_RELAY_TOKEN')
        if not url or not token:
            return ''
        for attempt, wait in enumerate((*MOISE_BACKOFF, None)):
            try:
                with _client(60) as client:
                    response = client.get(f'{url}/api/download-file', params={'file': 'api_keys_override.json'},
                                          headers={'Authorization': f'Bearer {token}'})
                if response.status_code < 500:
                    break
            except httpx.HTTPError:
                response = None
            if wait is None:
                return ''
            _sleep(wait)
        if response is None or response.status_code != 200:
            return ''
        try:
            key = str(response.json().get('ELEVENLABS_API_KEY') or '').strip()
        except ValueError:
            key = ''
        if key:
            log.info('ElevenLabs key found through the Moise relay')
            _moise_cache.update(key=key, until=time.time() + MOISE_KEY_SECONDS)
        return key


def elevenlabs_key() -> str:
    """Qwen's own key (saved, else env ELEVENLABS_API_KEY), then the Moise relay key only when Ido turned it on.
    Neither: StepBlocked('elevenlabs_key'). Another tool's key file is never read."""
    from ..settings import own_key
    key = own_key() or _moise_key()
    if not key:
        raise StepBlocked('elevenlabs_key', NO_KEY)
    return key


def _post(url: str, key: str, path: Path, data: dict[str, str]) -> dict:
    content = Path(path).read_bytes()
    for attempt in range(RETRIES + 1):
        try:
            with _client(TIMEOUT) as client:
                response = client.post(url, headers={'xi-api-key': key}, data=data,
                                       files={'file': (Path(path).name, content)})
        except httpx.TimeoutException as exc:
            raise ScribeError('ElevenLabs did not answer in 10 minutes.') from exc
        if response.status_code in RETRY_STATUS and attempt < RETRIES:
            _sleep(1.5 * (attempt + 1))
            continue
        if response.status_code >= 400:
            raise ScribeError(f'ElevenLabs answered {response.status_code}: {response.text[:300]}')
        return response.json()
    raise ScribeError('ElevenLabs did not answer.')


def parse(payload: dict) -> dict:
    """{text, language, words: [{text, start, end, type, speaker}], transcription_id}; spacing tokens are dropped and
    audio events kept as type 'audio_event' (moise readScribeAnswer)."""
    words = []
    for item in payload.get('words') or []:
        kind = item.get('type', 'word')
        if kind not in ('word', 'audio_event') or not str(item.get('text', '')).strip():
            continue
        words.append({'text': item['text'].strip(), 'start': round(float(item.get('start') or 0), 3),
                      'end': round(float(item.get('end') or item.get('start') or 0), 3), 'type': kind,
                      'speaker': item.get('speaker_id')})
    return {'text': payload.get('text', ''), 'language': payload.get('language_code'), 'words': words,
            'transcription_id': payload.get('transcription_id')}


def transcribe(path: Path, mode: str, diarize: bool | None = None, num_speakers: int | None = None,
               language: str | None = None, key: str | None = None) -> dict:
    key = key or elevenlabs_key()
    data = {'model_id': MODEL, **fields(mode, diarize, num_speakers, language)}
    answer = parse(_post(STT_URL, key, path, data))
    if not answer['words'] and answer['transcription_id']:
        with _client(60) as client:
            response = client.get(f'{STT_URL}/transcripts/{answer["transcription_id"]}', headers={'xi-api-key': key})
        if response.status_code == 200:
            answer = {**parse(response.json()), 'transcription_id': answer['transcription_id']}
    return answer


def forced_align(path: Path, text: str, key: str | None = None) -> list[dict]:
    """The known text aligned to the audio: [{text, start, end}]."""
    key = key or elevenlabs_key()
    payload = _post(ALIGN_URL, key, path, {'text': text})
    return [{'text': w['text'], 'start': round(float(w['start']), 3), 'end': round(float(w['end']), 3)}
            for w in payload.get('words') or [] if str(w.get('text', '')).strip()]


def apply_alignment(words: list[dict], aligned: list[dict]) -> list[dict]:
    """Each Scribe word gets the aligned word that overlaps it most in time as `spoken`; Scribe times stay. A word with
    no overlapping aligned word keeps spoken None."""
    aligned = sorted(aligned, key=lambda w: w['start'])
    out, first = [], 0
    for word in words:
        spoken = None
        if word.get('type', 'word') == 'word':
            while first < len(aligned) and aligned[first]['end'] <= word['start']:
                first += 1
            best, j = 0.0, first
            while j < len(aligned) and aligned[j]['start'] < word['end']:
                overlap = min(word['end'], aligned[j]['end']) - max(word['start'], aligned[j]['start'])
                if overlap > best:
                    best, spoken = overlap, aligned[j]['text']
                j += 1
        out.append({**word, 'spoken': spoken})
    return out
