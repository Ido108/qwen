"""Render time: learned seconds per frame per model, quality and size (design 12.6)."""
from __future__ import annotations
import threading
from pathlib import Path
from ..schemas import Grid, Options

PRIOR = {'standard': 1.7, 'turbo': 0.7}    # Ref2VA profiles at 1344x768 (158 frames took 268 to 280 s, RTX 5090)
PRIOR_PIXELS = 1344 * 768
_lock = threading.Lock()


def speed_file() -> Path:
    from ...common import DATA_DIR
    return DATA_DIR / 'director' / '.speed.json'


def key(model: str, quality: str | None, width: int, height: int) -> str:
    return f'{model}|{quality or "default"}|{width}x{height}'


def _load(file: Path) -> dict:
    from ...common import read_json
    return read_json(file) if file.is_file() else {}


def seconds_per_frame(model: str, quality: str | None, width: int, height: int, file: Path | None = None) -> float:
    known = _load(file or speed_file()).get(key(model, quality, width, height))
    if known:
        return float(known['spf'])
    turbo = quality == 'turbo' or 'turbo' in model
    return PRIOR['turbo' if turbo else 'standard'] * width * height / PRIOR_PIXELS


def learn(take: dict, job: dict, file: Path | None = None) -> float | None:
    """EMA of the measured seconds per frame (worker start to finish, so queue waiting is not counted)."""
    started, finished, frames = job.get('started_at'), job.get('finished_at'), take.get('frames') or job.get('frames')
    if not (started and finished and frames and finished > started):
        return None
    payload = take.get('payload', {})
    k = key(payload.get('model_id', ''), payload.get('quality'), payload.get('width', 0), payload.get('height', 0))
    measured = (finished - started) / frames
    from ...common import write_json
    file = file or speed_file()
    with _lock:
        data = _load(file)
        old = data.get(k)
        data[k] = ({'spf': round(0.7 * old['spf'] + 0.3 * measured, 4), 'n': old['n'] + 1} if old
                   else {'spf': round(measured, 4), 'n': 1})
        file.parent.mkdir(parents=True, exist_ok=True)
        write_json(file, data)
    return data[k]['spf']


def estimate(grid: Grid, options: Options, file: Path | None = None) -> dict:
    frames = sum(part.render for part in grid.parts)
    model = options.t2v_model if options.technique == 'keyframe' else options.ref_model or options.t2v_model
    spf = seconds_per_frame(model or '', options.quality, options.width, options.height, file)
    return {'render_frames': frames, 'gpu_seconds': round(frames * spf)}
