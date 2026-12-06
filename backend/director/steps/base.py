"""The step contract: what every Director step exposes, what it gets to run (Ctx), and the hashes that decide whether a
step is skipped (design 3.2).

`Project` is backend.director.project.Project (paths, artifacts, manifest, bump(), events, chat, edits, view()).
"""
from __future__ import annotations
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol
from ..job_api import JobApi
from ..llm_client import LlmClient
from ..schemas import STEP_NAMES  # noqa: F401  (re-exported: the manifest keys in graph order)


class StemsRunner(Protocol):
    """Voice and music separation: the audio-stems queue kind in production, fixture WAVs in tests."""
    def separate(self, source: Path, out_dir: Path, cache_key: str) -> str: ...   # job id
    def status(self, job_id: str) -> dict: ...    # the job (public_job shape): status, message, output_path stays out


@dataclass
class Ctx:
    llm: LlmClient
    jobs: JobApi
    stems: StemsRunner
    ffmpeg: str = 'ffmpeg'
    clock: Callable[[], float] = time.time
    log: Callable[[dict], None] = lambda event: None            # one events.jsonl line
    cancelled: Callable[[], bool] = lambda: False                # pause or cancel asked: stop at the next safe point


class Step(Protocol):
    name: str
    code_version: int                 # bump when the step's logic changes; forces a re-run
    needs: tuple[str, ...]            # upstream step names

    def applies(self, p: 'Project') -> bool: ...          # e.g. beats only for music
    def inputs(self, p: 'Project') -> dict: ...           # canonical dict: upstream output hashes, input.json fields,
                                                          # playbook version, relevant edits
    def run(self, p: 'Project', ctx: Ctx) -> dict[str, Path]: ...   # writes outputs, returns {relpath: path}


def canonical_json(value) -> str:
    """One text per value: sorted keys, no spaces, UTF-8 kept, floats as Python writes them."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return 'sha256:' + digest.hexdigest()


def input_hash(step: Step, project: 'Project') -> str:
    return sha256_bytes(canonical_json({'inputs': step.inputs(project), 'code': step.code_version}).encode())
