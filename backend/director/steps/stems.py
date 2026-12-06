"""stems (design 8.2): vocals and music of the audio section, from the shared cache or an 'audio-stems' queue job;
the fallback (no stems) when the runtime is missing for speech, when demucs fails, or when Ido cancelled the job.
stems/stems.json also holds the song guess the steps before classify use (files.audio_kind)."""
from __future__ import annotations
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from ..analysis import stems_cache, stems_runtime
from ..analysis.audio_io import decode, duration, rms_curve
from ..analysis.beats import detect
from ..analysis.files import StepBlocked, audio_kind, file_hash, folder, read, read_input, write
from .base import Ctx

POLL_SECONDS = 2.0
NOT_INSTALLED = 'Voice separation is not installed. Install it on the Director page ({size:.1f} GB).'
MUSIC_ACTIVE_DB = -30.0
VOICE_ACTIVE_DB = -40.0
DONE = ('succeeded', 'failed', 'cancelled')


def stem_levels(vocals: Path, music: Path) -> dict:
    """music_active: share of 1 s windows with music above -30 dBFS; music_minus_vocals_db: median music level minus
    voice level where someone sings or speaks. A song: music most of the time and near the voice level. A music bed
    (speech over music): music above -30 dBFS over 30% of the file."""
    v = rms_curve(decode(vocals, 8000), 8000)
    m = rms_curve(decode(music, 8000), 8000)
    n = min(len(v), len(m))
    v, m = v[:n], m[:n]
    active = float(np.mean(m > MUSIC_ACTIVE_DB)) if n else 0.0
    voiced = v > VOICE_ACTIVE_DB
    difference = float(np.median(m[voiced] - v[voiced])) if voiced.any() else None
    return {'music_active': round(active, 3),
            'music_minus_vocals_db': None if difference is None else round(difference, 1),
            'music_bed': active >= 0.3,
            'song_like': active >= 0.6 and difference is not None and difference >= -12}


def mix_guess(mix: Path) -> bool:
    """Without stems: a song when the mix has a steady beat (comb well above the mean flux and above the offbeats)."""
    stat = mix.stat()
    return _mix_guess(str(mix), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _mix_guess(path: str, size: int, modified: int) -> bool:
    beats = detect(Path(path))
    return beats.score >= 2.5 * max(beats.flux_mean, 1e-6) and beats.onbeat_ratio >= 1.2


class Stems:
    name = 'stems'
    code_version = 1
    needs = ('ingest',)

    def applies(self, p) -> bool:
        return read_input(p).audio is not None

    def _key(self, p) -> str:
        audio = read_input(p).audio
        return stems_cache.cache_key(audio.upload_id, audio.start, audio.end)

    def inputs(self, p) -> dict:
        inp = read_input(p)
        key = self._key(p)
        values = {'mix': file_hash(p, 'audio/mix44.wav'), 'key': key, 'format': inp.format,
                  'exact_words': inp.exact_words.kind if inp.exact_words.value.strip() else 'none'}
        previous = read(p, 'stems/stems.json')
        if previous and previous.get('fallback'):
            # After a fallback the step runs again once the runtime is installed, a retried job filled the cache, or
            # Ido pressed "Separate again".
            values['retry'] = {'tools_ready': stems_runtime.python() is not None,
                               'cached': stems_cache.lookup(key) is not None, 'cancelled': stems_cache.cancelled(key)}
        return values

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        root, inp, key = folder(p), read_input(p), self._key(p)
        mix = root / 'audio' / 'mix44.wav'
        fallback = None
        if stems_cache.lookup(key) is None:
            fallback = self._separate(p, ctx, inp, key, mix)
        outputs: dict[str, Path] = {}
        info = {'engine': 'none', 'seconds': round(duration(mix), 3), 'cache_key': key,
                'files': {'mix': 'audio/mix44.wav', 'vocals': None, 'music': None}, 'fallback': fallback}
        if fallback is None:
            outputs = stems_cache.link_into(root, key)
            info.update(engine='htdemucs', files={'mix': 'audio/mix44.wav', 'vocals': 'stems/vocals.wav',
                                                  'music': 'stems/music.wav'},
                        **stem_levels(root / 'stems' / 'vocals.wav', root / 'stems' / 'music.wav'))
        else:
            for name in ('vocals.wav', 'music.wav'):
                (root / 'stems' / name).unlink(missing_ok=True)
            song = mix_guess(mix)
            info.update(music_active=None, music_minus_vocals_db=None, music_bed=song, song_like=song)
            ctx.log({'type': 'note', 'step': self.name, 'message': f'No voice and music separation ({fallback}): '
                     'music parts use the full mix and closed mouths.'})
        outputs['stems/stems.json'] = write(p, 'stems/stems.json', info)
        return outputs

    def _separate(self, p, ctx: Ctx, inp, key: str, mix: Path) -> str | None:
        """Runs or adopts the queue job; None when the cache holds the stems afterwards, else the fallback reason."""
        job_id = stems_cache.pending_job(key)
        if job_id:
            try:
                if ctx.stems.status(job_id).get('status') == 'cancelled':
                    job_id = None       # cancelled while no run watched it (a project cancel): not Ido's choice
            except (KeyError, LookupError, OSError):
                job_id = None
            if job_id is None:
                stems_cache.forget_job(key)
        if job_id is None:
            if stems_cache.cancelled(key):
                return 'cancelled'
            if stems_runtime.python() is None:
                if audio_kind(inp, {'song_like': mix_guess(mix)}) == 'music':
                    raise StepBlocked('audio_tools', NOT_INSTALLED.format(size=stems_runtime.INSTALL_BYTES / 1e9))
                return 'not_installed'
            target = stems_cache.directory(key)
            target.mkdir(parents=True, exist_ok=True)
            job_id = ctx.stems.separate(mix.resolve(), target.resolve(), key)
            stems_cache.remember_job(key, job_id)
        while True:
            state = ctx.stems.status(job_id).get('status')
            if state in DONE:
                break
            if ctx.cancelled():
                raise InterruptedError('The project was paused or cancelled.')
            time.sleep(POLL_SECONDS)
        stems_cache.forget_job(key)
        if state == 'cancelled':
            stems_cache.mark_cancelled(key)
            return 'cancelled'
        if state == 'failed' or stems_cache.lookup(key) is None:
            return 'failed'
        return None


STEP = Stems()
