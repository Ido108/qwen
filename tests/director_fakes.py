"""Stand-ins for the Director tests (design 18.1): no GPU, no network.

FakeLlm answers by (step, call index) from a dict, a callable or fixture files; FakeJobApi keeps uploads and jobs in
memory and checks payloads with the real request models; FakeStems returns fixture WAVs.
Skeletons from the contract commit: the synthetic MP4 of a succeeded job and the failure injections are filled in by
the render package (the owner of this file after WP0).
"""
from __future__ import annotations
import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Callable
from backend.director.schemas import validate
from backend.llm.api import Attachment, LlmError, TextResult

FIXTURES = Path(__file__).parent / 'fixtures' / 'director'


class FakeLlm:
    """LlmClient. An answer is looked up in this order: `handler(step, index, request)`, `answers[(step, index)]`,
    `answers[step]`, `<fixtures>/<step>/<index>.json`, `<fixtures>/<step>.json`. An answer that is an LlmError is
    raised. Every answer is checked against the schema of the call, so a wrong fixture fails loudly."""

    def __init__(self, answers: dict | None = None, handler: Callable | None = None, fixtures: Path = FIXTURES / 'llm',
                 connected: dict[str, bool] | None = None):
        self.answers = answers or {}
        self.handler = handler
        self.fixtures = fixtures
        self._connected = connected or {role: True for role in ('analyze_audio', 'plan', 'write', 'check')}
        self.requests: list[dict] = []

    def connected(self) -> dict[str, bool]:
        return dict(self._connected)

    def calls(self, step: str) -> list[dict]:
        return [r for r in self.requests if r['step'] == step]

    def call_json(self, role, step: str, system: str, user: str, schema: dict,
                  attachments: tuple[Attachment, ...] = (), repairs: int = 2) -> tuple[dict, TextResult]:
        index = len(self.calls(step))
        request = {'role': role, 'step': step, 'index': index, 'system': system, 'user': user,
                   'attachments': [a.name for a in attachments], 'schema': schema}
        self.requests.append(request)
        if not self._connected.get(role, False):
            raise LlmError('NOT_CONNECTED', provider=None)
        answer = self._answer(step, index, request)
        if isinstance(answer, LlmError):
            raise answer
        errors = validate(answer, schema)
        if errors:
            raise AssertionError(f'FakeLlm answer for {step}/{index} does not match its schema: {errors}')
        return answer, TextResult(text=json.dumps(answer), provider='fake', model='fake', auth_mode='fake',
                                  wire_model=None, usage={}, attempts=[], fallback=None)

    def _answer(self, step: str, index: int, request: dict):
        if self.handler:
            return self.handler(step, index, request)
        for key in ((step, index), step):
            if key in self.answers:
                return self.answers[key]
        for path in (self.fixtures / step / f'{index}.json', self.fixtures / f'{step}.json'):
            if path.is_file():
                return json.loads(path.read_text(encoding='utf-8'))
        raise AssertionError(f'FakeLlm has no answer for {step}/{index}')


class FakeJobApi:
    """JobApi in memory. submit_* checks the payload with the app's own request models (and the H3 17n+5 rule for
    video kinds); jobs move queued -> running -> succeeded on tick()."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.uploads: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.cancelled: list[str] = []
        self.write_video: Callable[[dict, Path], None] | None = None    # the render package adds the synthetic MP4

    def _upload(self, path: Path, name: str, url: str) -> dict:
        data = Path(path).read_bytes()
        upload_id = hashlib.sha256(data).hexdigest()[:32] + Path(path).suffix.lower()
        record = {'id': upload_id, 'name': name, 'url': f'{url}/{upload_id}'}
        self.uploads[upload_id] = {**record, 'bytes': len(data)}
        return record

    def upload_image(self, path: Path) -> dict:
        return self._upload(path, Path(path).name, '/api/uploads')

    def upload_audio(self, path: Path, name: str) -> dict:
        return self._upload(path, name, '/api/audio-uploads')

    def _submit(self, kind: str, request: dict, frames: int | None) -> str:
        if frames is not None and frames % 17 != 5:
            raise ValueError('Choose a supported video duration.')
        job_id = uuid.uuid4().hex
        self.jobs[job_id] = {'id': job_id, 'kind': kind, 'status': 'queued', 'stage': 'queued',
                             'message': 'Waiting in queue', 'seed': request.get('seed', 0), 'request': request,
                             'step': 0, 'total_steps': request.get('steps') or 8}
        self.order.append(job_id)
        return job_id

    def submit_reference(self, payload: dict) -> str:
        from backend.ltx_settings import MultiReferenceRequest
        request = MultiReferenceRequest(**payload).model_dump()
        return self._submit('multi-reference', request, request['frames'])

    def submit_video(self, payload: dict) -> str:
        from backend.common import VideoRequest
        request = VideoRequest(**payload).model_dump()
        return self._submit('video', request, request['frames'])

    def submit_image(self, payload: dict) -> str:
        from backend.common import GenerationRequest
        return self._submit('image', GenerationRequest(**payload).model_dump(), None)

    def tick(self) -> None:
        """Moves every job one state on: queued -> running -> succeeded."""
        for job in self.jobs.values():
            if job['status'] == 'queued':
                job.update(status='running', stage='generating', message='Generating')
            elif job['status'] == 'running':
                job.update(status='succeeded', stage='done', message='Done')
                if self.write_video and job['kind'] != 'image':
                    self.write_video(job, self.video_path(job))

    def job(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return {k: v for k, v in self.jobs[job_id].items() if k != 'output_path'}

    def cancel(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job and job['status'] in ('queued', 'running'):
            job.update(status='cancelled', stage='cancelled', message='Cancelled')
            self.cancelled.append(job_id)

    def cancel_by_user(self, job_id: str) -> None:
        """Ido pressed cancel in the Queue: the job is cancelled without a Director record."""
        self.jobs[job_id].update(status='cancelled', stage='cancelled', message='Cancelled')

    def video_path(self, job: dict) -> Path:
        return self.folder / f'{job["id"]}.mp4'

    def models(self) -> dict:
        return {'models': []}

    def retry(self, job_id: str) -> str:
        old = self.jobs[job_id]
        return self._submit(old['kind'], dict(old['request']), None)

    def queue(self) -> dict:
        active = [self.job(i) for i in self.order if self.jobs[i]['status'] == 'running']
        pending = [self.job(i) | {'position': n + 1}
                   for n, i in enumerate(i for i in self.order if self.jobs[i]['status'] == 'queued')]
        recent = [self.job(i) for i in self.order if self.jobs[i]['status'] in ('succeeded', 'failed', 'cancelled')]
        return {'paused': False, 'active': active[0] if active else None, 'pending': pending, 'recent': recent}

    def history(self, kind: str) -> list[dict]:
        return [self.job(i) for i in reversed(self.order)
                if self.jobs[i]['kind'] == kind and self.jobs[i]['status'] == 'succeeded'][:100]


class FakeStems:
    """StemsRunner: copies fixture WAVs (vocals.wav, music.wav) into out_dir, at once or on tick()."""

    def __init__(self, vocals: Path, music: Path, instant: bool = True):
        self.vocals, self.music, self.instant = Path(vocals), Path(music), instant
        self.jobs: dict[str, dict] = {}

    def separate(self, source: Path, out_dir: Path, cache_key: str) -> str:
        job_id = uuid.uuid4().hex
        self.jobs[job_id] = {'id': job_id, 'kind': 'audio-stems', 'status': 'queued', 'out_dir': Path(out_dir),
                             'cache_key': cache_key, 'source': str(source)}
        if self.instant:
            self._finish(job_id)
        return job_id

    def _finish(self, job_id: str) -> None:
        job = self.jobs[job_id]
        job['out_dir'].mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.vocals, job['out_dir'] / 'vocals.wav')
        shutil.copyfile(self.music, job['out_dir'] / 'music.wav')
        job['status'] = 'succeeded'

    def tick(self) -> None:
        for job_id, job in self.jobs.items():
            if job['status'] == 'queued':
                self._finish(job_id)

    def cancel(self, job_id: str) -> None:
        if self.jobs[job_id]['status'] == 'queued':
            self.jobs[job_id]['status'] = 'cancelled'

    def status(self, job_id: str) -> dict:
        job = self.jobs[job_id]
        return {'id': job_id, 'kind': 'audio-stems', 'status': job['status'], 'cache_key': job['cache_key']}
