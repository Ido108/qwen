"""The seam between the Director and the app's own job system (design 12.1). Production talks HTTP to its own server
(LoopbackJobApi, below the protocol), so every validation, default and queue rule stays identical to the pages."""
from __future__ import annotations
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
