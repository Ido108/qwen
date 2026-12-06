"""Shared pieces of the analysis tests: a project folder with input.json, a Ctx with the stand-ins, an httpx
MockTransport router for ElevenLabs and Moise, and the synthetic audio module."""
from __future__ import annotations
import contextlib
import importlib.util
import json
import re
from pathlib import Path
from unittest.mock import patch
import httpx
from backend.director.analysis import scribe
from backend.director.schemas import Input
from backend.director.steps.base import Ctx
from tests.director_fakes import FIXTURES, FakeJobApi, FakeLlm, FakeStems

_spec = importlib.util.spec_from_file_location('synth_audio', FIXTURES / 'synth_audio.py')
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

PROJECT_ID = 'd20261206-153012-ab12cd'
FIELD = re.compile(rb'name="([^"]+)"\r\n\r\n(.*?)\r\n--', re.S)


def make_project(root: Path, **fields) -> Path:
    folder = Path(root) / PROJECT_ID
    folder.mkdir(parents=True, exist_ok=True)
    data = Input.model_validate({'id': PROJECT_ID, 'created_at': 1765029000.0, 'title': 'Test', **fields})
    (folder / 'input.json').write_text(data.model_dump_json(by_alias=True), encoding='utf-8')
    return folder


def make_ctx(folder: Path, llm=None, stems=None, events: list | None = None, cancelled=lambda: False) -> Ctx:
    log = events.append if events is not None else (lambda event: None)
    silent = Path(folder) / '_fake_stems'
    return Ctx(llm=llm or FakeLlm(answers={}), jobs=FakeJobApi(Path(folder) / '_jobs'),
               stems=stems or FakeStems(silent / 'vocals.wav', silent / 'music.wav'), log=log, cancelled=cancelled)


def form(request: httpx.Request) -> dict[str, str]:
    """The plain multipart fields of a request (the file part is left out)."""
    return {k.decode(): v.decode() for k, v in FIELD.findall(request.read())}


class Router:
    """Answers requests from a list of (method, url part, response or callable) rules, first match wins; a rule with
    a list of responses answers them in order. Every request is kept in `requests`."""

    def __init__(self, rules: list):
        self.rules = [[method, part, list(answer) if isinstance(answer, list) else answer] for method, part, answer in rules]
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        for method, part, answer in self.rules:
            if request.method == method and part in str(request.url):
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if callable(answer):
                    answer = answer(request)
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return httpx.Response(404, json={'detail': 'no rule'})

    def calls(self, part: str) -> list[httpx.Request]:
        return [r for r in self.requests if part in str(r.url)]


def _no_network(self, request):
    raise AssertionError(f'A test tried the real network: {request.url}')


@contextlib.contextmanager
def http(router: Router):
    transport = httpx.MockTransport(router)
    with patch.object(scribe, '_client', lambda timeout: httpx.Client(transport=transport, timeout=timeout)), \
            patch.object(scribe, '_sleep', lambda seconds: None), \
            patch.object(httpx.HTTPTransport, 'handle_request', _no_network):
        yield router


def scribe_answer(words: list[tuple], language: str = 'eng', transcription_id: str | None = 'tr1') -> httpx.Response:
    """words: (text, start, end[, speaker_id[, type]]) tuples; spacing tokens are added between them as Scribe does."""
    items = []
    for n, word in enumerate(words):
        text, start, end = word[:3]
        speaker = word[3] if len(word) > 3 else None
        kind = word[4] if len(word) > 4 else 'word'
        if n:
            items.append({'text': ' ', 'start': start, 'end': start, 'type': 'spacing', 'speaker_id': speaker})
        items.append({'text': text, 'start': start, 'end': end, 'type': kind, 'speaker_id': speaker})
    return httpx.Response(200, json={'language_code': language, 'text': ' '.join(w[0] for w in words), 'words': items,
                                     'transcription_id': transcription_id})


def own_key(value: str = 'el-test-key'):
    """Qwen's own ElevenLabs key for a test (no DPAPI file, no Moise)."""
    return patch('backend.director.settings.own_key', return_value=value)


def read(folder: Path, rel: str) -> dict:
    return json.loads((Path(folder) / rel).read_text(encoding='utf-8'))
