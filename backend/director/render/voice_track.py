"""audio/lead_voice.wav: the lead voice of the song alone, without the music and without the backing voices (a karaoke
model splits it from the full mix in one pass). It is the audio guide of every lip sync part (pieces.audio_piece) and
the source of the mouth timing (voice_level). Backing voices in the guide make the singer's mouth move in the pauses
of the lead line. With the music in the guide the video model keeps the lips moving on the
beat and misses the syllables; with the voice alone the lips follow the words. The film itself always keeps the
original song. Made once per project by the audio-separator tool when this computer has it (QWEN_VOICE_SEPARATOR, set
from voice_separator in local-settings.json, or audio-separator next to the running Python); without the tool lip sync
parts hear the full mix."""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from ...common import MODELS_DIR
from .ffmpeg import NO_WINDOW
from .files import path
from .pieces import MIX, VOICE

MODEL = 'mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt'
TIMEOUT = 1800


def tool() -> Path | None:
    name = 'audio-separator.exe' if os.name == 'nt' else 'audio-separator'
    for candidate in (os.environ.get('QWEN_VOICE_SEPARATOR'), Path(sys.executable).parent / name):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def ensure(p, log=lambda event: None) -> Path | None:
    """The voice file of the project: the one it has, else a new one from the mix; None when it cannot be made."""
    voice, mix = path(p, VOICE), path(p, MIX)
    if voice.is_file():
        return voice
    exe = tool()
    if exe is None or not mix.is_file():
        return None
    models = MODELS_DIR / 'audio-separator'
    models.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=voice.parent) as work:
        result = subprocess.run([str(exe), str(mix), '--model_filename', MODEL, '--model_file_dir', str(models),
                                 '--output_dir', work, '--output_format', 'WAV', '--single_stem', 'Vocals'],
                                capture_output=True, timeout=TIMEOUT, creationflags=NO_WINDOW)
        made = sorted(Path(work).glob('*(Vocals)*.wav'))
        if result.returncode or not made:
            log({'event': 'voice_track_failed', 'detail': result.stderr.decode('utf-8', 'replace')[-400:]})
            return None
        shutil.move(str(made[0]), voice)
    log({'event': 'voice_track_made'})
    return voice
