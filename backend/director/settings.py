"""Director settings: Qwen's own ElevenLabs key (DPAPI, like serpapi.dpapi) and whether the Moise relay key may be
used (off by default, lead decision 3). The HTTP layer is GET/PUT /api/director/settings (routes package)."""
from __future__ import annotations
import json
import os
from ..common import DATA_DIR, write_json
from ..secure_store import AUTH_DIR, _crypt
from .schemas import DirectorSettings, DirectorSettingsBody

KEY_FILE = AUTH_DIR / 'elevenlabs.dpapi'
SETTINGS_FILE = DATA_DIR / 'director' / 'director-settings.json'


def own_key() -> str:
    """The saved key, else env ELEVENLABS_API_KEY; '' when neither."""
    try:
        saved = _crypt(KEY_FILE.read_bytes(), decrypt=True).decode().strip()
    except (FileNotFoundError, RuntimeError):
        saved = ''
    return saved or os.environ.get('ELEVENLABS_API_KEY', '').strip()


def elevenlabs_key_status() -> bool:
    return bool(own_key())


def save_elevenlabs_key(value: str | None) -> None:
    if not value or not value.strip():
        KEY_FILE.unlink(missing_ok=True)
        return
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    temporary = KEY_FILE.with_suffix('.tmp')
    temporary.write_bytes(_crypt(value.strip().encode()))
    temporary.replace(KEY_FILE)


def elevenlabs_source() -> str:
    try:
        value = json.loads(SETTINGS_FILE.read_text(encoding='utf-8')).get('elevenlabs_source')
    except (FileNotFoundError, ValueError):
        value = None
    return value if value in ('own', 'moise') else 'own'


def set_elevenlabs_source(source: str) -> None:
    if source not in ('own', 'moise'):
        raise ValueError('Choose own or moise.')
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_json(SETTINGS_FILE, {'elevenlabs_source': source})


def moise_available() -> bool:
    from ..moise_remote import setting
    return bool(setting('MOISE_SERVER_URL') and setting('MOISE_RELAY_TOKEN'))


def status() -> dict:
    return DirectorSettings(elevenlabs_saved=elevenlabs_key_status(), elevenlabs_source=elevenlabs_source(),
                            moise_available=moise_available()).model_dump()


def save(body: DirectorSettingsBody | dict) -> dict:
    body = DirectorSettingsBody.model_validate(body)
    if body.elevenlabs_key is not None:
        save_elevenlabs_key(body.elevenlabs_key)
    if body.elevenlabs_source is not None:
        set_elevenlabs_source(body.elevenlabs_source)
    return status()
