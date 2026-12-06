"""The Kie.ai API (paid video models): key, balance, file upload, create task and task state. The key is the env var
KIE_API_KEY or one saved in Settings (Windows DPAPI, current user only). It never goes into a log, a job or an error."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import httpx

from .common import DATA_DIR, read_json, write_json
from .secure_store import AUTH_DIR, _crypt

KEY_FILE = AUTH_DIR / 'kie.dpapi'
UPLOADS_FILE = DATA_DIR / 'kie-uploads.json'
UPLOAD_LIFETIME = 20 * 3600  # Kie deletes uploads after 24 hours
TRANSPORT: httpx.BaseTransport | None = None  # tests put an httpx.MockTransport here
GENERIC = 'Kie.ai could not make this video. Try again.'
OFFLINE = 'Could not reach Kie.ai. Check the internet connection and try again.'


class KieError(ValueError):
    """A message for the person, about their task."""


def key() -> str:
    value = os.environ.get('KIE_API_KEY')
    if value:
        return value.strip()
    try:
        return _crypt(KEY_FILE.read_bytes(), decrypt=True).decode().strip()
    except (FileNotFoundError, RuntimeError):
        return ''


def save_key(value: str | None) -> None:
    if not value:
        KEY_FILE.unlink(missing_ok=True)
        return
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    temporary = KEY_FILE.with_suffix('.tmp')
    temporary.write_bytes(_crypt(value.strip().encode()))
    temporary.replace(KEY_FILE)


def api_base() -> str:
    return os.environ.get('KIE_API_BASE', 'https://api.kie.ai').rstrip('/')


def upload_base() -> str:
    return os.environ.get('KIE_UPLOAD_BASE', 'https://kieai.redpandaai.co').rstrip('/')


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def check(body) -> object:
    """The data of a Kie answer. HTTP is 200 even for errors: the body's code tells."""
    if not isinstance(body, dict):
        raise KieError(GENERIC)
    code = body.get('code')
    if code == 200:
        return body.get('data')
    message = str(body.get('msg') or '').strip()
    if code == 401:
        raise KieError('The Kie.ai key was not accepted. Check it in Settings.')
    if code == 402:
        raise KieError('Not enough Kie.ai credits.')
    if code in (410, 422, 433) and message:
        raise KieError(message)
    raise KieError(GENERIC)


def _request(method: str, url: str, **kwargs):
    api_key = key()
    if not api_key:
        raise KieError('Add your Kie.ai API key in Settings.')
    headers = {'Authorization': f'Bearer {api_key}'}
    for attempt in range(6):
        try:
            with httpx.Client(timeout=120, transport=TRANSPORT) as client:
                response = client.request(method, url, headers=headers, **kwargs)
        except httpx.HTTPError:
            raise KieError(OFFLINE) from None
        if response.status_code == 401:
            raise KieError('The Kie.ai key was not accepted. Check it in Settings.')
        try:
            body = response.json()
        except ValueError:
            raise KieError(GENERIC) from None
        # Over 20 new tasks in 10 seconds: Kie refuses the request and does not queue it, so wait and send it again.
        if isinstance(body, dict) and body.get('code') == 429 and attempt < 5:
            _sleep(2 ** attempt)
            continue
        if isinstance(body, dict) and body.get('code') == 429:
            raise KieError('Kie.ai is busy. Try again in a minute.')
        return check(body)


def balance() -> float:
    return float(_request('GET', f'{api_base()}/api/v1/chat/credit') or 0)


def _uploads() -> dict:
    try:
        return read_json(UPLOADS_FILE)
    except (OSError, ValueError):
        return {}


def upload(path: Path) -> str:
    """A public URL of a local file (Kie File Upload API). The same file is sent once per 20 hours."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            digest.update(chunk)
    sha = digest.hexdigest()
    cached = _uploads().get(sha)
    if cached and time.time() - cached.get('at', 0) < UPLOAD_LIFETIME:
        return cached['url']
    name = sha[:16] + path.suffix.lower()
    data = _request('POST', f'{upload_base()}/api/file-stream-upload', files={'file': (name, path.read_bytes())},
                    data={'uploadPath': 'qwen', 'fileName': name})
    url = (data or {}).get('downloadUrl') if isinstance(data, dict) else None
    if not url:
        raise KieError('Could not send the input files to Kie.ai. Try again.')
    saved = {sha: item for sha, item in _uploads().items() if time.time() - item.get('at', 0) < UPLOAD_LIFETIME}
    saved[sha] = {'url': url, 'at': time.time()}
    write_json(UPLOADS_FILE, saved)
    return url


# Models whose createTask refuses a request without callBackUrl (docs: required). Qwen polls recordInfo instead, so
# the callback goes to a reserved example domain that nobody answers.
NEEDS_CALLBACK = {'kling-3.0/motion-control'}
PLACEHOLDER_CALLBACK = 'https://example.com/qwen-kie-callback'


def create(model: str, values: dict) -> str:
    body = {'model': model, 'input': values, **({'callBackUrl': PLACEHOLDER_CALLBACK} if model in NEEDS_CALLBACK else {})}
    data = _request('POST', f'{api_base()}/api/v1/jobs/createTask', json=body)
    task = (data or {}).get('taskId') if isinstance(data, dict) else None
    if not task:
        raise KieError(GENERIC)
    return str(task)


def record(task_id: str) -> dict:
    data = _request('GET', f'{api_base()}/api/v1/jobs/recordInfo', params={'taskId': task_id})
    return data if isinstance(data, dict) else {}


def result_url(data: dict) -> str:
    result = data.get('response') if isinstance(data.get('response'), dict) else None
    if result is None:
        try:
            result = json.loads(data.get('resultJson') or '{}')
        except (TypeError, ValueError):
            result = {}
    urls = result.get('resultUrls') or []
    if not urls or not str(urls[0]).startswith(('http://', 'https://')):
        raise KieError(GENERIC)
    return str(urls[0])


def download(url: str, destination: Path) -> None:
    """The finished file (no key: the result address is public)."""
    temporary = destination.with_name(destination.name + '.part')
    try:
        with httpx.Client(timeout=300, transport=TRANSPORT, follow_redirects=True) as client:
            with client.stream('GET', url) as response:
                if response.status_code != 200:
                    raise KieError('Could not download the finished video from Kie.ai.')
                with temporary.open('wb') as target:
                    for chunk in response.iter_bytes():
                        target.write(chunk)
        temporary.replace(destination)
    except httpx.HTTPError:
        raise KieError('Could not download the finished video from Kie.ai.') from None
    finally:
        temporary.unlink(missing_ok=True)
