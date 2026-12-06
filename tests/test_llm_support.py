"""Shared setup of the LLM tests (no tests here): an isolated AUTH_DIR, a fake clock, an httpx MockTransport router,
no background threads and no 1455 listener unless a test turns it on. Nothing reaches a real provider."""
from __future__ import annotations
import base64
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def _scratch() -> Path:
    """<repo>/.engine-tests/director-llm-tests, the scratch folder of the project (never the app's data folder)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / '.engine-tests').is_dir():
            folder = parent / '.engine-tests' / 'director-llm-tests'
            folder.mkdir(parents=True, exist_ok=True)
            return folder
    return Path(tempfile.gettempdir())


SCRATCH = _scratch()
# The app's data folder is read at the first backend import; these tests never touch the real one.
os.environ.setdefault('QWEN_DATA_DIR', str(SCRATCH / 'data'))

import httpx  # noqa: E402
from backend import secure_store  # noqa: E402
from backend.llm import callback_server, config, flows, identity, transport  # noqa: E402
from backend.llm.providers import antigravity, gemini, xai  # noqa: E402

T0 = 1_800_000_000_000


def jwt(payload: dict) -> str:
    part = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip('=')
    return f'eyJhbGciOiJub25lIn0.{part}.sig'


def sse(*events, raw: str = '') -> httpx.Response:
    body = ''.join(f'data: {json.dumps(e)}\n\n' for e in events) + raw
    return httpx.Response(200, content=body.encode(), headers={'content-type': 'text/event-stream'})


def gemini_sse(text: str, finish: str = 'STOP', wrap: bool = False) -> httpx.Response:
    payload = {'candidates': [{'content': {'parts': [{'text': 'thinking...', 'thought': True}, {'text': text}]},
                               'finishReason': finish}], 'usageMetadata': {'totalTokenCount': 7}}
    return sse({'response': payload} if wrap else payload)


class Wire:
    """The fake internet: routes by method and a URL fragment; a route answers its responses in order and repeats the
    last one. A response can be a callable taking the request. Unmatched requests answer 599 and are recorded."""

    def __init__(self):
        self.routes: list[list] = []
        self.requests: list[httpx.Request] = []

    def on(self, method: str, fragment: str, *responses) -> None:
        self.routes.append([method.upper(), fragment, list(responses)])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        for method, fragment, responses in self.routes:
            if request.method == method and fragment in str(request.url):
                answer = responses.pop(0) if len(responses) > 1 else responses[0]
                return answer(request) if callable(answer) else answer
        return httpx.Response(599, text=f'no route for {request.method} {request.url}')

    def sent(self, fragment: str) -> list[httpx.Request]:
        return [r for r in self.requests if fragment in str(r.url)]

    @staticmethod
    def json(request: httpx.Request) -> dict:
        return json.loads(request.content or b'{}')

    @staticmethod
    def form(request: httpx.Request) -> dict:
        from urllib.parse import parse_qsl
        return dict(parse_qsl(request.content.decode()))


class LlmTestCase(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='llm-', dir=SCRATCH))
        self.now = [T0]
        self.wire = Wire()
        self.slept: list[float] = []
        for target in (patch.object(secure_store, 'AUTH_DIR', self.folder),
                       patch.object(config, 'now_ms', lambda: self.now[0]),
                       patch.object(transport, 'TRANSPORT', httpx.MockTransport(self.wire)),
                       patch.object(transport, 'sleep', self.slept.append),
                       patch.object(flows, 'BACKGROUND', False),
                       patch.dict(os.environ, {'QWEN_OAUTH_CALLBACK': '0'})):
            target.start()
            self.addCleanup(target.stop)
        flows.reset()
        identity._xai_discovery = None
        antigravity.reset_for_tests()
        gemini._no_license.clear()
        xai.client_version = xai.GROK_CLI_CLIENT_VERSION
        self.addCleanup(self._clean)

    def _clean(self):
        callback_server.stop()
        flows.reset()
        shutil.rmtree(self.folder, ignore_errors=True)

    def advance(self, ms: int) -> None:
        self.now[0] += ms

    def save_token(self, key: str, **fields) -> dict:
        from backend.llm import token_store
        record = {'accessToken': f'{key}-access', 'refreshToken': f'{key}-refresh', 'expiresAt': self.now[0] + 3600_000, **fields}
        token_store.set_token(key, record)
        return record
