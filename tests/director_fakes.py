"""Stand-ins for the Director tests (design 18.1): no GPU, no network.

FakeLlm answers by (step, call index) from a dict, a callable or fixture files; FakeJobApi keeps uploads and jobs in
memory and checks payloads with the real request models; FakeStems returns fixture WAVs.
FakeJobApi(videos=True) writes a synthetic MP4 for every succeeded video job (exact frames, hard cuts where the prompt
plans its shots) and can inject failures; FakeProject and write_render_project give the render package a project
folder without the orchestrator.
"""
from __future__ import annotations
import hashlib
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Callable
import numpy as np
from backend.director.schemas import validate
from backend.director.steps.base import canonical_json, sha256_bytes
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

    APP_CLOSED = 'The app closed before this generation finished. Use Retry to run it again.'

    def __init__(self, folder: Path, videos: bool = False):
        self.folder = Path(folder)
        self.uploads: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.cancelled: list[str] = []
        self.now = 1000.0
        # write_video(job, path): the synthetic MP4 of a succeeded job (videos=True), or None for no file.
        self.write_video: Callable[[dict, Path], None] | None = self.synthetic if videos else None
        self.inject: list[str | None] = []      # per submission in order: None, failed, app_closed, frozen, frames
        self.cuts_for: Callable[[dict], list[int]] | None = None    # override the planned cuts of a job
        self.on_submit: Callable[[dict], None] | None = None        # runs at the POST, before the job exists
        self.unavailable: str | None = None     # a 503 detail: the cloud endpoint is not ready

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

    def _submit(self, kind: str, request: dict, frames: int | None, fault: str | None = None) -> str:
        if frames is not None and frames % 17 != 5:
            raise ValueError('Choose a supported video duration.')
        if self.unavailable:
            from backend.director.job_api import JobApiError
            raise JobApiError(503, self.unavailable)
        if self.on_submit:
            self.on_submit(request)
        job_id = uuid.uuid4().hex
        self.jobs[job_id] = {'id': job_id, 'kind': kind, 'status': 'queued', 'stage': 'queued',
                             'message': 'Waiting in queue', 'seed': request.get('seed', 0), 'request': request,
                             'step': 0, 'total_steps': request.get('steps') or 8, 'created_at': self.now,
                             'fault': self.inject.pop(0) if fault is None and self.inject else fault}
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

    def tick(self, *_) -> None:
        """Moves every job one state on: queued -> running -> succeeded (or the injected failure). 100 s pass."""
        self.now += 100
        for job in self.jobs.values():
            if job['status'] == 'queued':
                job.update(status='running', stage='generating', message='Generating', started_at=self.now)
            elif job['status'] == 'running':
                fault = job.get('fault')
                if fault in ('failed', 'app_closed'):
                    job.update(status='failed', stage='failed', finished_at=self.now,
                               message=self.APP_CLOSED if fault == 'app_closed' else 'Out of memory.')
                    continue
                job.update(status='succeeded', stage='done', message='Done', finished_at=self.now,
                           frames=job['request'].get('frames'))
                if self.write_video and job['kind'] != 'image':
                    self.write_video(job, self.video_path(job))

    def fail(self, job_id: str, fault: str) -> None:
        self.jobs[job_id]['fault'] = fault

    def planned_cuts(self, job: dict) -> list[int]:
        """Cuts spread evenly over the render, one per "Cut to shot" of the prompt (as the model places them)."""
        if self.cuts_for:
            return self.cuts_for(job)
        request = job['request']
        shots = 1 + len(re.findall(r'Cut to shot \d+', request.get('prompt', '')))
        return [round(k * request['frames'] / shots) for k in range(1, shots)]

    def synthetic(self, job: dict, path: Path) -> None:
        request, fault = job['request'], job.get('fault')
        frames = request['frames'] - 17 if fault == 'frames' else request['frames']
        synthetic_video(path, frames, request['width'], request['height'], self.planned_cuts(job),
                        frozen=fault == 'frozen')

    def job(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return {k: v for k, v in self.jobs[job_id].items() if k not in ('output_path', 'fault')}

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
        """The server's retry: the same request and seed in a new job (a fault set on the old job is not repeated
        unless injected again)."""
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


PALETTE = [(220, 40, 40), (40, 160, 230), (250, 210, 40), (40, 180, 90), (170, 60, 200), (240, 130, 30),
           (30, 60, 140), (230, 230, 230)]


def synthetic_video(path: Path, frames: int, width: int, height: int, cuts: list[int], frozen: bool = False,
                    audio: bool = True, ffmpeg: str | None = None) -> Path:
    """An MP4 of exactly `frames` frames: one flat color per shot with a moving square, a hard cut at every frame of
    `cuts`, a tone as its sound. `frozen` gives one still picture."""
    from backend.director.render.ffmpeg import NO_WINDOW, exe
    shot = np.searchsorted(sorted(cuts), np.arange(frames), side='right')
    video = np.empty((frames, height, width, 3), np.uint8)
    side = max(16, min(width, height) // 6)
    for n in range(frames):
        video[n] = PALETTE[0] if frozen else PALETTE[shot[n] % len(PALETTE)]
        if not frozen:
            x = (n * 5) % (width - side)
            video[n, height // 3:height // 3 + side, x:x + side] = (255, 255, 255) if shot[n] % 8 != 7 else (0, 0, 0)
    args = [exe(ffmpeg), '-nostdin', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
            '-r', '24', '-i', '-']
    if audio:
        args += ['-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={frames / 24:.6f}',
                 '-map', '0:v', '-map', '1:a', '-c:a', 'aac']
    args += ['-frames:v', str(frames), '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '18', '-pix_fmt', 'yuv420p',
             str(path)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(args, input=video.tobytes(), check=True, capture_output=True, creationflags=NO_WINDOW)
    return Path(path)


def write_wav(path: Path, seconds: float, frequency: float = 220.0, rate: int = 48000, level: float = 0.3) -> Path:
    from scipy.io import wavfile
    t = np.arange(round(seconds * rate)) / rate
    tone = (np.sin(2 * np.pi * frequency * t) * level * 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, np.stack([tone, tone], axis=1))
    return Path(path)


def gate_speakers(piece_wav: Path, spans: list, db: float = -30, fade: float = 0.03) -> Path:
    """Copy of the analysis package's audio_io.gate_speakers until it is merged: the piece times a gain curve that is
    `db` inside every span with linear fades of `fade` seconds at each edge (inside the span), 0 dB elsewhere."""
    from scipy.io import wavfile
    rate, data = wavfile.read(piece_wav)
    t = np.arange(len(data)) / rate
    low = 10 ** (db / 20)
    gain = np.ones(len(data))
    for start, end in spans:
        ramp = np.clip(np.minimum((t - start) / fade, (end - t) / fade), 0, 1)
        gain = np.minimum(gain, 1 - (1 - low) * ramp)
    shaped = data.astype(np.float64) * (gain[:, None] if data.ndim == 2 else gain)
    wavfile.write(piece_wav, rate, shaped.round().astype(data.dtype))
    return Path(piece_wav)


class FakeProject:
    """What the render package needs of backend.director.project.Project: the folder, the id and bump()."""

    def __init__(self, root: Path, project_id: str = 'd20261206-153012-ab12cd'):
        self.root, self.id, self.revision = Path(root), project_id, 0
        self.root.mkdir(parents=True, exist_ok=True)

    def bump(self) -> None:
        self.revision += 1


def write_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')


def write_render_project(root: Path, parts: list[dict], options: dict | None = None, audio: bool = True,
                         title: str = 'Rooftop song') -> FakeProject:
    """A project folder ready for the render step: input.json, the sound files, plan/grid.json, plan/script.json,
    plan/cast.json and plan/timing.json. Each part dict: keep, shots, and optionally engine, kind, section, lipsync,
    audio_source, locked, pinned_take, validation_ok. Ref2VA parts use one prepared lineup in refs/."""
    from PIL import Image
    p = FakeProject(root)
    options = {'width': 256, 'height': 256, 'seed_base': 20261206, **(options or {})}
    total = sum(part['keep'] for part in parts)
    write_json(p.root / 'input.json', {
        'id': p.id, 'created_at': 1765029000.0, 'title': title, 'brief': 'Two friends sing on a rooftop.',
        'audio': {'upload_id': '0f3c' + '0' * 26 + 'e9.wav', 'name': 'song.wav', 'start': 0.0, 'end': None}
        if audio else None, 'references': [], 'format': 'music_clip', 'options': options})
    if audio:
        write_wav(p.root / 'audio' / 'source.wav', total / 24, 220.0)
        write_wav(p.root / 'audio' / 'mix44.wav', total / 24, 220.0)
        write_wav(p.root / 'stems' / 'music.wav', total / 24, 330.0, level=0.1)
    lineup = p.root / 'refs' / 'lineup_test.png'
    lineup.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (700, 600), (250, 250, 250)).save(lineup)
    grid, script, timing, first = [], [], [], 0
    for index, part in enumerate(parts):
        keep, shots = part['keep'], part.get('shots', 2)
        render = 5 + 17 * -(-max(0, keep + 4 - 5) // 17)
        grid.append({'index': index, 'start': round(first / 24, 3), 'end': round((first + keep) / 24, 3),
                     'first_frame': first, 'keep': keep, 'render': render, 'kind': part.get('kind', 'sung'),
                     'section': part.get('section', 'verse'), 'cut_reason': 'start' if index == 0 else 'line'})
        prompt = 'Shot 1: Kai walks on the roof, mouth closed.' + ''.join(
            f' Cut to shot {k}: Kai looks at the city, mouth closed.' for k in range(2, shots + 1))
        final = 'STYLE. ' + prompt + part.get('suffix', '')
        engine = part.get('engine', 'ref2va')
        script.append({'index': index, 'engine': engine, 'cast': ['C1'] if engine == 'ref2va' else [],
                       'lipsync': part.get('lipsync'), 'audio_source': part.get('audio_source', 'music'),
                       'shots': shots, 'setting': 'a rooftop at sunset', 'line_plan': ['lead: Kai alone'],
                       'writer_prompt': prompt, 'final_prompt': final,
                       'final_prompt_hash': sha256_bytes(canonical_json([final, engine]).encode()),
                       'reference': {'mode': 'leads_lineup', 'files': ['refs/lineup_test.png'],
                                     'image_labels': ['characters']} if engine == 'ref2va' else None,
                       'locked': part.get('locked', False), 'pinned_take': part.get('pinned_take'),
                       'validation': {'ok': part.get('validation_ok', True), 'issues': []}})
        timing.append({'index': index, 'render': render, 'keep': keep, 'shots': shots, 'shots_requested': shots,
                       'table': [{'shot': k + 1, 'from_frame': round(k * render / shots),
                                  'to_frame': round((k + 1) * render / shots), 'from': round(k * render / shots / 24, 3),
                                  'to': round((k + 1) * render / shots / 24, 3)} for k in range(shots)],
                       'lipsync_shot': None})
        first += keep
    write_json(p.root / 'plan' / 'grid.json', {'parts': grid})
    write_json(p.root / 'plan' / 'script.json', {'playbook': 'music_clip', 'playbook_version': 1,
                                                  'style': {'prefix': 'STYLE. ', 'ending': ''}, 'parts': script})
    write_json(p.root / 'plan' / 'timing.json', {'parts': timing})
    write_json(p.root / 'plan' / 'cast.json', {'characters': [
        {'id': 'C1', 'name': 'Kai', 'kind': 'cartoon', 'gender': 'male', 'age': 'about 30, adult',
         'identity_marks': ['thick dark brown beard'], 'reference': {'image_ids': ['a' * 32 + '.png'], 'stamp': 1}}],
        'speaker_map': {'S1': 'C1'}})
    return p


def set_prompt(p: FakeProject, index: int, final_prompt: str) -> None:
    """A new composed prompt for one part (what validate and compose write after an edit)."""
    path = p.root / 'plan' / 'script.json'
    script = json.loads(path.read_text(encoding='utf-8'))
    part = script['parts'][index]
    part['final_prompt'] = final_prompt
    part['final_prompt_hash'] = sha256_bytes(canonical_json([final_prompt, part['engine']]).encode())
    write_json(path, script)
