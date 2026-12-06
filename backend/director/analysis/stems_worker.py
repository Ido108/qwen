"""The queue kind 'audio-stems' (design 8.2, F2): the worker side (run) and the Director side (ProductionStems).

The job runs in its own worker process like every audio kind; it spawns the demucs runtime's Python without a window,
so cancelling the job (taskkill /T of the worker) stops the separation too."""
from __future__ import annotations
import json
import os
import subprocess
import time
from pathlib import Path
from ...common import write_json
from . import stems_runtime

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
NOT_INSTALLED = 'Voice separation is not installed. Install it on the Director page.'


def run(request: dict, job: dict, directory: Path, update) -> None:
    python = stems_runtime.python()
    if not python:
        raise RuntimeError(NOT_INSTALLED)
    source, out_dir = Path(request['source']), Path(request['out_dir'])
    if not source.is_file():
        raise ValueError('The audio to separate was not found. Run the Director project again.')
    out_dir.mkdir(parents=True, exist_ok=True)
    script = Path(directory) / 'separate.py'
    script.write_text(stems_runtime.SEPARATE_SCRIPT, encoding='utf-8')
    update(stage='loading', message='Loading the voice separation model...', step=0, total_steps=0)
    env = {**os.environ, 'TORCH_HOME': str(stems_runtime.ROOT / 'models'), 'PYTHONUNBUFFERED': '1'}
    tail: list[str] = []
    done: dict = {}
    with subprocess.Popen([python, str(script), str(source), str(out_dir)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=env, creationflags=NO_WINDOW, text=True,
                          encoding='utf-8', errors='replace') as process:
        for line in process.stdout:
            line = line.strip()
            try:
                event = json.loads(line)
            except ValueError:
                tail = (tail + [line])[-20:]
                continue
            if event.get('stage') == 'done':
                done = event
            elif event.get('stage'):
                update(stage=event['stage'], message=event.get('message', ''))
        code = process.wait()
    if code or not all((out_dir / name).is_file() for name in ('vocals.wav', 'music.wav')):
        raise RuntimeError('Voice separation failed: ' + ' '.join(tail)[-400:])
    write_json(out_dir / 'stems.json', {'engine': 'htdemucs', 'seconds': done.get('seconds'),
                                        'cache_key': request.get('cache_key'), 'device': done.get('device'),
                                        'files': {'vocals': 'vocals.wav', 'music': 'music.wav'}})
    finished = time.time()
    update(status='succeeded', stage='complete', message='Voice and music separated.',
           output_path=str(out_dir / 'vocals.wav'), audio_url=f'/api/jobs/{job["id"]}/audio', finished_at=finished,
           elapsed_seconds=round(finished - job.get('started_at', finished), 1),
           duration_seconds=round(done.get('seconds') or 0, 3))


class ProductionStems:
    """StemsRunner over the app's own queue: an internal 'audio-stems' job, serial with the GPU, visible in the Queue
    as "Separate voice and music", cancellable and retryable."""

    def separate(self, source: Path, out_dir: Path, cache_key: str) -> str:
        from ... import server
        job = server.enqueue_internal('audio-stems', {'source': str(Path(source).resolve()),
                                                      'out_dir': str(Path(out_dir).resolve()), 'cache_key': cache_key})
        return job['id']

    def status(self, job_id: str) -> dict:
        """KeyError when the job is gone (deleted from the Queue), so the stems step submits a new one."""
        from fastapi import HTTPException
        from ... import server
        try:
            job = server.read_job(job_id)
        except HTTPException as exc:
            if exc.status_code == 404:
                raise KeyError(job_id) from None
            raise
        return server.public_job(job)
