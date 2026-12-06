"""Kie.ai video jobs. Each one runs at once in its own thread, beside the GPU queue: it does not wait for the GPU and
the GPU does not wait for it. The job record and the saved video are the same as a local video job's."""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from . import kie, kie_catalog
from .common import read_json, resolve_video, write_json
from .portrait_worker import finish_video

SLOTS = threading.BoundedSemaphore(6)  # Kie takes 20 new tasks per 10 s; 6 sending at once stays far below
POLL_FIRST, POLL_MAX = 3.0, 10.0
OFFLINE_POLLS = 60  # about 10 minutes without an answer before the job fails
lock = threading.Lock()
cancelled: set[str] = set()
running: set[str] = set()


class Stopped(Exception):
    pass


def update(directory: Path, **values) -> dict:
    with lock:
        job = read_json(directory / 'status.json')
        if job.get('status') == 'cancelled' and values.get('status') != 'cancelled':
            raise Stopped
        if values.get('stage') and values['stage'] != job.get('stage'):
            values.setdefault('stage_started_at', time.time())
        job.update(values)
        write_json(directory / 'status.json', job)
        return job


def start(job_id: str, jobs_dir: Path, finished=lambda job_id: None) -> None:
    running.add(job_id)
    threading.Thread(target=run, args=(job_id, jobs_dir, finished), name=f'kie-{job_id[:8]}', daemon=True).start()


def cancel(job_id: str, jobs_dir: Path) -> None:
    cancelled.add(job_id)
    update(jobs_dir / job_id, status='cancelled', stage='cancelled', message='Generation cancelled.', finished_at=time.time())


def _wait(job_id: str, seconds: float) -> None:
    end = time.monotonic() + seconds
    while job_id not in cancelled and time.monotonic() < end:
        time.sleep(min(0.5, max(0.0, end - time.monotonic())))
    if job_id in cancelled:
        raise Stopped


def poll(job_id: str, task_id: str, directory: Path) -> dict:
    delay, offline, shown = POLL_FIRST, 0, None
    while True:
        if job_id in cancelled:
            raise Stopped
        try:
            data = kie.record(task_id)
            offline = 0
        except kie.KieError as exc:
            if str(exc) != kie.OFFLINE or offline >= OFFLINE_POLLS:
                raise
            offline, data = offline + 1, {}
        state = data.get('state')
        if state == 'success':
            return data
        if state == 'fail':
            raise kie.KieError(str(data.get('failMsg') or '').strip() or kie.GENERIC)
        stage = 'generating' if state == 'generating' else 'waiting' if state in ('waiting', 'queuing') else None
        if stage and stage != shown:
            update(directory, stage=stage, message='Generating' if stage == 'generating' else 'Waiting at Kie.ai')
            shown = stage
        _wait(job_id, delay)
        delay = min(POLL_MAX, delay * 1.25)


def mux(video: Path, audio: Path, destination: Path) -> None:
    """The source video with the new sound (video copied, sound as AAC), so the result plays like any video."""
    import imageio_ffmpeg
    temporary = destination.with_name(destination.stem + '.muxing.mp4')
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                             '-i', str(video), '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy',
                             '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(temporary)],
                            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if result.returncode:
        temporary.unlink(missing_ok=True)
        logging.error('Kie audio mux failed: %s', result.stderr.decode(errors='replace')[-500:])
        raise ValueError('Could not add the new sound to the video.')
    temporary.replace(destination)


def run(job_id: str, jobs_dir: Path, finished=lambda job_id: None) -> None:
    directory = jobs_dir / job_id
    try:
        request = read_json(directory / 'request.json')
        item = kie_catalog.entry(request['model_id'])
        task_id = read_json(directory / 'status.json').get('remote_id')
        if not task_id:
            with SLOTS:
                update(directory, stage='uploading', message='Sending the inputs to Kie.ai')
                values = kie_catalog.build_input(item, request['values'], kie.upload)
                if job_id in cancelled:
                    raise Stopped
                task_id = kie.create(item['model'], values)
            update(directory, remote_id=task_id, stage='waiting', message='Waiting at Kie.ai')
        data = poll(job_id, task_id, directory)
        update(directory, stage='saving', message='Saving the result…')
        url = kie.result_url(data)
        base = Path(request['output_dir']) / (time.strftime('%Y-%m-%d_%H-%M-%S') + '_' + job_id[:8])
        details = {'credits': data.get('creditsConsumed')}
        destination = base.with_suffix('.mp4')
        if item.get('output') == 'audio':
            suffix = Path(urlparse(url).path).suffix.lower()
            audio = base.with_suffix(suffix if suffix in ('.mp3', '.wav', '.m4a', '.aac', '.ogg') else '.mp3')
            kie.download(url, audio)
            source = next(path for kind, path in kie_catalog.local_media(item, request['values']) if kind == 'video')
            mux(source, audio, destination)
            details['audio_path'] = str(audio)
        else:
            kie.download(url, destination)
        job = read_json(directory / 'status.json')
        finish_video(job, directory, destination, lambda **values: update(directory, **values), details)
        write_json(destination.with_suffix('.json'), read_json(directory / 'status.json'))
    except Stopped:
        pass
    except Exception as exc:
        if not isinstance(exc, ValueError):
            logging.exception('Kie.ai job %s failed', job_id)
        try:
            update(directory, status='failed', stage='failed', finished_at=time.time(),
                   message=str(exc) if isinstance(exc, ValueError) else kie.GENERIC)
        except Stopped:
            pass
    finally:
        cancelled.discard(job_id)
        running.discard(job_id)
        finished(job_id)


def resume(job: dict, jobs_dir: Path, finished) -> None:
    """At start: a Kie job that has its Kie task id goes on following it; one without it never reached Kie."""
    if job.get('remote_id'):
        start(job['id'], jobs_dir, finished)
    else:
        update(jobs_dir / job['id'], status='failed', stage='failed', message='Stopped when Qwen closed.',
               finished_at=time.time())
