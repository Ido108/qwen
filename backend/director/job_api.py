"""The seam between the Director and the app's own job system (design 12.1). Production talks HTTP to its own server
(LoopbackJobApi, below the protocol), so every validation, default and queue rule stays identical to the pages."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Protocol


class JobApi(Protocol):
    def upload_image(self, path: Path) -> dict: ...            # POST /api/uploads (multipart field "files") -> first item
    def upload_audio(self, path: Path, name: str) -> dict: ... # POST /api/audio-uploads (multipart field "file") -> {id, name, url}
    def submit_reference(self, payload: dict) -> str: ...      # POST /api/multi-reference/generate -> job id
    def submit_video(self, payload: dict) -> str: ...          # POST /api/video/generate -> job id
    def submit_image(self, payload: dict) -> str: ...          # POST /api/generate -> job id (design step)
    def job(self, job_id: str) -> dict: ...                    # GET /api/jobs/{id} (public_job)
    def cancel(self, job_id: str) -> None: ...                 # POST /api/jobs/{id}/cancel (409 ignored)
    def video_path(self, job: dict) -> Path: ...               # from the job's request.output_dir + name, or the
                                                               # GET /api/jobs/{id}/video download into renders/
    def models(self) -> dict: ...                              # GET /api/models (ready check before approval)
    def retry(self, job_id: str) -> str: ...                   # POST /api/jobs/{id}/retry -> the new job id
    def queue(self) -> dict: ...                               # GET /api/queue {paused, active, pending, recent}
    def history(self, kind: str) -> list[dict]: ...            # GET /api/history?kind= (last 100 succeeded)


# ---- WP4 (render): the production JobApi --------------------------------------------------------------------------

class JobApiError(RuntimeError):
    """An answer of the app's own server that is not 2xx: `status` and the server's `detail` text."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


_MIME = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp',
         '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.m4a': 'audio/mp4', '.flac': 'audio/flac', '.ogg': 'audio/ogg'}


class LoopbackJobApi:
    """JobApi over HTTP to the app's own server (base_url from QWEN_SERVER_PORT, token = SESSION_TOKEN), so every
    validation, default and queue rule is the one the pages get. A video whose output folder is not readable is
    downloaded into `download_dir`."""

    def __init__(self, base_url: str, token: str, download_dir: Path | None = None, client=None):
        import httpx
        self.client = client or httpx.Client(base_url=base_url.rstrip('/'), timeout=60)
        self.client.headers['X-Studio-Token'] = token
        self.download_dir = Path(download_dir) if download_dir else None

    def _call(self, method: str, url: str, **kwargs):
        # A busy server can drop a loopback connection; a read is asked again (a POST is not: it could submit twice).
        for attempt in range(3 if method == 'GET' else 1):
            try:
                response = self.client.request(method, url, **kwargs)
                break
            except Exception as error:
                import httpx
                if not isinstance(error, httpx.TransportError):
                    raise
                if method != 'GET' or attempt == 2:
                    raise
                time.sleep(1 + attempt)
        if response.status_code >= 400:
            try:
                detail = response.json().get('detail', response.text)
            except ValueError:
                detail = response.text
            raise JobApiError(response.status_code, detail if isinstance(detail, str) else str(detail))
        return response

    def _file(self, path: Path, name: str) -> tuple:
        return (name, Path(path).read_bytes(), _MIME.get(Path(name).suffix.lower(), 'application/octet-stream'))

    def upload_image(self, path: Path) -> dict:
        return self._call('POST', '/api/uploads', files=[('files', self._file(path, Path(path).name))]).json()[0]

    def upload_audio(self, path: Path, name: str) -> dict:
        return self._call('POST', '/api/audio-uploads', files={'file': self._file(path, name)}).json()

    def submit_reference(self, payload: dict) -> str:
        return self._call('POST', '/api/multi-reference/generate', json=payload).json()['id']

    def submit_video(self, payload: dict) -> str:
        return self._call('POST', '/api/video/generate', json=payload).json()['id']

    def submit_image(self, payload: dict) -> str:
        return self._call('POST', '/api/generate', json=payload).json()['id']

    def job(self, job_id: str) -> dict:
        return self._call('GET', f'/api/jobs/{job_id}').json()

    def cancel(self, job_id: str) -> None:
        try:
            self._call('POST', f'/api/jobs/{job_id}/cancel')
        except JobApiError as error:
            if error.status != 409:     # 409: the generation is no longer running
                raise

    def video_path(self, job: dict) -> Path:
        folder = (job.get('request') or {}).get('output_dir')
        try:
            found = sorted(f for f in Path(folder).glob(f'*_{job["id"][:8]}.mp4')
                           if not f.name.endswith('.video.mp4')) if folder else []
        except OSError:
            found = []
        if found:
            return found[-1]
        if self.download_dir is None:
            from ..common import DATA_DIR
            self.download_dir = DATA_DIR / 'director' / '.downloads'
        target = self.download_dir / f'{job["id"]}.mp4'
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix('.part')
            with self.client.stream('GET', f'/api/jobs/{job["id"]}/video') as response:
                if response.status_code >= 400:
                    raise JobApiError(response.status_code, 'Saved video not found.')
                with open(temp, 'wb') as out:
                    for chunk in response.iter_bytes():
                        out.write(chunk)
            temp.replace(target)
        return target

    def models(self) -> dict:
        return self._call('GET', '/api/models').json()

    def retry(self, job_id: str) -> str:
        return self._call('POST', f'/api/jobs/{job_id}/retry').json()['id']

    def queue(self) -> dict:
        return self._call('GET', '/api/queue').json()

    def history(self, kind: str) -> list[dict]:
        return self._call('GET', '/api/history', params={'kind': kind}).json()
