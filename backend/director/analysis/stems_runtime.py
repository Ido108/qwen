"""The demucs runtime (design 8.2, F5): its own venv under QWEN_RUNTIME_DIR/tools/demucs (never in the app venv or
requirements/lock.txt), installed only when Ido presses the button that shows the size. status() never downloads."""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from ...common import DATA_DIR, write_json

ROOT = Path(os.environ.get('QWEN_RUNTIME_DIR') or DATA_DIR) / 'tools' / 'demucs'
TORCH = ['torch==2.11.0']
TORCH_INDEX = 'https://download.pytorch.org/whl/cu130'
PACKAGES = ['demucs==4.1.0', 'soundfile==0.14.0']
MODEL = 'htdemucs'
# Measured size of the pinned wheels plus the htdemucs weights; refresh when the pins change.
STAGE_BYTES = {'downloading': 2_950_000_000, 'installing': 170_000_000, 'weights': 80_000_000}
INSTALL_BYTES = sum(STAGE_BYTES.values())
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

_lock = threading.Lock()
_state: dict = {'installing': False, 'progress': None, 'error': None}


def _venv_python() -> Path:
    return ROOT / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def python() -> str | None:
    """The demucs interpreter: env QWEN_DEMUCS_PYTHON (development shortcut), else the installed runtime."""
    shortcut = os.environ.get('QWEN_DEMUCS_PYTHON', '').strip()
    if shortcut and Path(shortcut).is_file():
        return shortcut
    if (ROOT / 'ready.json').is_file() and _venv_python().is_file():
        return str(_venv_python())
    return None


def status() -> dict:
    """The GET /api/director/audio-tools answer (schemas.AudioTools). Reads files only; never downloads."""
    with _lock:
        state = dict(_state)
    return {'ready': python() is not None, 'python': python(), 'install_bytes': INSTALL_BYTES,
            'installing': state['installing'], 'progress': state['progress'], 'error': state['error']}


def _uv() -> str | None:
    found = shutil.which('uv')
    local = Path(os.environ.get('QWEN_RUNTIME_DIR') or DATA_DIR) / 'tools' / 'uv' / ('uv.exe' if os.name == 'nt' else 'uv')
    return found or (str(local) if local.is_file() else None)


def _progress(stage: str) -> None:
    done = 0
    for name, size in STAGE_BYTES.items():
        if name == stage:
            break
        done += size
    with _lock:
        _state['progress'] = {'stage': stage, 'done_bytes': done if stage != 'ready' else INSTALL_BYTES,
                              'total_bytes': INSTALL_BYTES}


def _run(command: list[str], log, env: dict | None = None) -> None:
    log.write(f'\n$ {" ".join(command)}\n')
    log.flush()
    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})},
                            creationflags=NO_WINDOW)
    if result.returncode:
        raise RuntimeError(f'Installing voice separation failed (code {result.returncode}). See {ROOT / "install.log"}.')


def _install() -> None:
    try:
        ROOT.mkdir(parents=True, exist_ok=True)
        env = {'UV_LINK_MODE': 'copy', 'UV_CACHE_DIR': str(ROOT / 'uv-cache'), 'TORCH_HOME': str(ROOT / 'models')}
        with (ROOT / 'install.log').open('a', encoding='utf-8') as log:
            uv = _uv()
            base = getattr(sys, '_base_executable', None) or sys.executable
            _progress('downloading')
            if not _venv_python().is_file():
                _run([uv, 'venv', '--python', base, str(ROOT / 'venv')] if uv else [base, '-m', 'venv', str(ROOT / 'venv')],
                     log, env)
            pip = [uv, 'pip', 'install', '--python', str(_venv_python())] if uv else [str(_venv_python()), '-m', 'pip', 'install']
            _run(pip + TORCH + ['--index-url', TORCH_INDEX], log, env)
            _progress('installing')
            _run(pip + PACKAGES, log, env)
            _progress('weights')
            _run([str(_venv_python()), '-c', f'from demucs.pretrained import get_model; get_model({MODEL!r})'], log, env)
        write_json(ROOT / 'ready.json', {'torch': TORCH, 'packages': PACKAGES, 'model': MODEL, 'at': time.time()})
        _progress('ready')
    except Exception as exc:
        with _lock:
            _state['error'] = str(exc)
    finally:
        with _lock:
            _state['installing'] = False


def install() -> None:
    """Starts the install in a background thread (POST /api/director/audio-tools/install only)."""
    with _lock:
        if _state['installing'] or python():
            return
        _state.update(installing=True, error=None, progress={'stage': 'downloading', 'done_bytes': 0,
                                                             'total_bytes': INSTALL_BYTES})
    threading.Thread(target=_install, name='demucs-install', daemon=True).start()


# The separation itself, run by stems_worker with the runtime's Python (a port of .engine-tests/clip/separate.py).
# Prints one JSON line per stage; writes through temp names so a stopped job leaves no half stems.
SEPARATE_SCRIPT = r'''
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
from demucs.pretrained import get_model
from demucs.apply import apply_model

def stage(name, message):
    print(json.dumps({'stage': name, 'message': message}), flush=True)

source, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
stage('loading', 'Loading the voice separation model...')
data, rate = sf.read(source, dtype='float32', always_2d=True)
if data.shape[1] == 1:
    data = np.repeat(data, 2, axis=1)
model = get_model('htdemucs')
mix = torch.from_numpy(data.T.copy())
ref = mix.mean(0)
mean, std = ref.mean(), ref.std()
stage('separating', 'Separating voice and music...')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
with torch.no_grad():
    sources = apply_model(model, ((mix - mean) / (std + 1e-8))[None], device=device, shifts=1, split=True,
                          overlap=0.25, progress=False)[0]
sources = sources * std + mean
names = model.sources
vocals = sources[names.index('vocals')].numpy().T
music = (sources.sum(0) - sources[names.index('vocals')]).numpy().T
stage('saving', 'Saving voice and music...')
for name, samples in (('vocals', vocals), ('music', music)):
    temporary = out / f'.{name}.tmp.wav'
    sf.write(temporary, samples, rate, subtype='PCM_16')
    temporary.replace(out / f'{name}.wav')
print(json.dumps({'stage': 'done', 'seconds': len(data) / rate, 'sources': names, 'device': device}), flush=True)
'''
