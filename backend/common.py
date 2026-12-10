from __future__ import annotations
import json
import os
import re
from pathlib import Path
import time
import uuid
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator
from .prompt_mentions import ImageLabels

APP_DIR = Path(__file__).resolve().parent.parent
# NVIDIA's GPU code cache (%APPDATA%/NVIDIA/ComputeCache) was full at its default limit, so every new worker
# process compiled its GPU code again: 6 to 16 s on the first model call (measured 2026-10-22). Every worker and the
# prompt rewriter inherit this from the server process.
os.environ.setdefault('CUDA_CACHE_MAXSIZE', str(4 * 1024**3))
DATA_DIR = Path(os.environ.get('QWEN_DATA_DIR', str(Path(os.environ.get('SystemDrive', 'C:') + '/AI/qwen-image-studio')) if os.name == 'nt' else str(Path.home() / 'Library/Application Support/Qwen'))).resolve()
MODELS_DIR = DATA_DIR / 'models'
# The shared ComfyUI model folder (for example D:\models). scripts/paths.ps1 sets QWEN_MODELS_LIBRARY from local-settings.json
# models_library_dir. models.local_path() reads a complete copy there first, then MODELS_DIR (scripts/move_models_to_library.py).
LIBRARY_DIR = Path(os.environ['QWEN_MODELS_LIBRARY']).resolve() if os.environ.get('QWEN_MODELS_LIBRARY') else None
JOBS_DIR = DATA_DIR / 'jobs'
UPLOADS_DIR = DATA_DIR / 'uploads'
VIDEO_UPLOADS_DIR = UPLOADS_DIR / 'videos'
AUDIO_UPLOADS_DIR = UPLOADS_DIR / 'audio'
OUTPUTS_DIR = DATA_DIR / 'images'
VIDEOS_DIR = DATA_DIR / 'videos'
EXAMPLES_DIR = APP_DIR / 'public' / 'examples'
for directory in (JOBS_DIR, UPLOADS_DIR, VIDEO_UPLOADS_DIR, AUDIO_UPLOADS_DIR, OUTPUTS_DIR, VIDEOS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

def read_json(path: Path):
    # Atomic replacement on Windows/exFAT can briefly deny a reader's open.
    # Retry that sharing race instead of returning an HTTP 500 during polling.
    for attempt in range(25):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except PermissionError:
            if attempt == 24:
                raise
            time.sleep(min(.005 * (attempt + 1), .05))

def write_json(path: Path, data: dict) -> None:
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    # Windows readers can briefly hold a non-delete-sharing handle. Keep the
    # old complete document until replacement succeeds; never truncate it.
    try:
        for attempt in range(25):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 24:
                    raise
                time.sleep(min(.01 * (attempt + 1), .1))
    finally:
        temp.unlink(missing_ok=True)

class LoraChoice(BaseModel):
    prompt_addition: str | None = Field(default=None, max_length=4000)
    id: str = Field(min_length=1, max_length=200)
    strength: float = Field(default=1.0, ge=0, le=2)


class SwapSelection(BaseModel):
    scene_image: str = Field(max_length=200)
    # Kept for jobs saved before head pictures were no longer scanned; picture 2 and 3 are one person each.
    reference_image: str = Field(default='', max_length=200)
    scene_revision: str = Field(pattern=r'^[a-f0-9]{24}$')
    reference_revision: str | None = Field(default=None, pattern=r'^[a-f0-9]{24}$')
    # Scene face id -> the head's picture number ("2" or "3"), or None to keep that person.
    assignments: dict[str, str | None] = Field(max_length=100)


class GenerationRequest(ImageLabels):
    model_id: str = 'uc-int8-convrot'
    text_encoder: str = 'auto'
    prompt: str = Field(default='', max_length=16000)
    images: list[str] = Field(default_factory=list, max_length=10)
    enhance: bool = False  # Enhance prompt runs only when the user checks it.
    custom_size: bool = False
    # Auto 1K (about 1 MP), Auto 2 MP (1408: the Swap size, where Pruna stays clean) or Auto 2K (about 4 MP)
    auto_resolution: Literal[1024, 1408, 2048] = 2048
    width: int = Field(default=2688, ge=256, le=2688)
    height: int = Field(default=1536, ge=256, le=2688)
    seed: int = Field(default=0, ge=0, le=2147483647)
    randomize_seed: bool = True
    negative_prompt: str = Field(default='', max_length=8000)
    output_dir: str = str(OUTPUTS_DIR)
    # None follows the selected model's documented default; integers override it.
    steps: int | None = Field(default=None, ge=1, le=80)
    cfg: float | None = Field(default=None, ge=1, le=15)
    sampler: str | None = Field(default=None, max_length=40)
    scheduler: str | None = Field(default=None, max_length=40)
    vae_id: str = Field(default='auto', max_length=120)
    # Optional LoRA tool (see reference/image-tools.json) and its options.
    tool_id: str | None = Field(default=None, max_length=40)
    lora_strength: float | None = Field(default=None, ge=0, le=2)
    # The tool author's few-step LoRA (BFS Qwen swaps: Pruna 8-step): None or True uses it, False leaves it out.
    speed_lora: bool | None = None
    speed_lora_strength: float | None = Field(default=None, ge=0, le=2)
    tool_prompt_addition: str | None = Field(default=None, max_length=4000)
    tool_options: dict[str, str] = Field(default_factory=dict)
    swap_selection: SwapSelection | None = None
    swap_extra: str = Field(default='', max_length=4000)
    swap_pose_source: Literal[1, 2] = 1
    swap_style_source: Literal[1, 2] = 1
    swap_style_mode: Literal['realistic', 'non-realistic'] = 'realistic'
    swap_prompt_template: str | None = Field(default=None, max_length=6000)
    swap_prompt_revision: str | None = Field(default=None, max_length=80)
    # Extra LoRAs, for example ones added from Civitai: [{"id": ..., "strength": ...}].
    loras: list['LoraChoice'] = Field(default_factory=list)
    # Z-Image image to image: how much of the input image is redrawn (None is the default 0.7).
    denoise: float | None = Field(default=None, ge=0.05, le=1)
    # Krea 2 input images: keep the person (conradlocke/krea2-identity-edit) or use them as a style reference.
    krea_reference_mode: Literal['identity', 'style'] = 'identity'
    # Identity edit: which input photo is the person and which (optional) is the scene; the add order does not matter.
    krea_person: int = Field(default=0, ge=0, le=9)
    krea_scene: int | None = Field(default=None, ge=0, le=9)
    # Identity edit with people from different photos: the photos (all but the scene) go in as one sheet tagged Person 1, 2...
    krea_combine: bool = False
    # Set by the server from the prompt: the input indexes in the sheet, in order (Person 1 first).
    krea_sheet: list[int] | None = None
    # How strongly the person photo is followed (the node's ref_boost for the person). None: the card's 2, or 2.5 with a scene.
    krea_identity_strength: float | None = Field(default=None, ge=0.5, le=4)
    # Who sent the job when it is not this app, for example "Moise generate with: Dan".
    source: str = Field(default='', max_length=300)

    @field_validator('prompt')
    @classmethod
    def not_blank(cls, value):
        return value.strip()

    @model_validator(mode='after')
    def prompt_or_image(self):
        if not self.prompt and not self.images:
            raise ValueError('Enter a prompt or add an input image.')
        return self

    @field_validator('width', 'height')
    @classmethod
    def valid_size(cls, value):
        if value % 8:
            raise ValueError('Dimensions must be multiples of 8.')
        return value

class VideoRequest(BaseModel):
    workflow: Literal['create', 'orbit'] = 'create'
    model_id: str = 'fasth3-q4_k_m'
    prompt: str = Field(min_length=1, max_length=16000)
    mode: Literal['text', 'image'] = 'text'
    first_frame: str | None = None
    last_frame: str | None = None
    # MiniMax H3 allows up to 1344 px per side; LTX 2.5 up to 1536. models.required_video
    # applies each family's own size, frame and pixel-count rules.
    width: int = Field(default=1344, ge=256, le=1536)
    height: int = Field(default=768, ge=256, le=1536)
    # Over one pass of the model: made in parts (long_create), up to 10 minutes (a whole song). 14387 is the longest
    # MiniMax H3 length (17n+5) within 10 minutes; the longest LTX 2.5 length (8n+1) under it is 14385.
    frames: int = Field(default=124, ge=22, le=14387)
    seed: int = Field(default=0, ge=0, le=2147483647)
    randomize_seed: bool = True
    quality: str | None = Field(default=None, pattern=r'^[a-z0-9-]{1,40}$')
    # LTX 2.5 is distilled and always runs its fixed schedule; this applies to MiniMax H3.
    steps: int | None = Field(default=None, ge=1, le=60)
    audio: bool = True
    # The user's own soundtrack (an uploaded audio file): the video is made to it and it is the video's sound.
    audio_guide: str | None = Field(default=None, pattern=r'^[0-9a-f]{32}\.(wav|mp3|m4a|flac|ogg)$')
    # The length of the video follows the length of that file (the page's choice, kept so a restored job shows it).
    audio_length: bool = True
    enhance: bool = False
    output_dir: str = str(VIDEOS_DIR)
    loras: list[LoraChoice] = Field(default_factory=list)

    @field_validator('prompt')
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError('Enter a prompt first.')
        return value.strip()

    @field_validator('width', 'height')
    @classmethod
    def valid_size(cls, value):
        if value % 32:
            raise ValueError('Video dimensions must be multiples of 32.')
        return value

    @field_validator('frames')
    @classmethod
    def valid_frames(cls, value):
        # MiniMax H3 uses 17n+5 frames and LTX 2.5 uses 8n+1 frames.
        if value % 17 != 5 and value % 8 != 1:
            raise ValueError('Choose a supported video duration.')
        return value


class SourcePerson(BaseModel):
    id: str = Field(pattern=r'^person-(?:[1-9]|1[0-2])$')
    time: float = Field(ge=0)
    box: tuple[float,float,float,float] | None = None


class ReferencePerson(BaseModel):
    id: str = Field(pattern=r'^ref-person-[A-Za-z0-9_-]{1,80}$')
    images: list[str] = Field(min_length=1, max_length=9)


class ReferenceVideoRequest(BaseModel):
    workflow: Literal['faceswap', 'crossview', 'reference', 'animate', 'edit'] = 'faceswap'
    # Edit video (Bernini-R): the task the model is told to do. 'auto' is by the pictures: with them 'reference', without 'general'.
    edit_type: Literal['auto', 'general', 'style', 'action', 'reference', 'insert', 'propagate'] = 'auto'
    replace_person: bool = False  # Motion transfer on SCAIL-2: put the character in place of the person in the video
    model_id: str = 'h3-ref-turbo-int8'
    source_video: str
    source_start_seconds: float = Field(default=0, ge=0)
    source_end_seconds: float | None = Field(default=None, gt=0)
    reference_images: list[str] = Field(default_factory=list, max_length=9)
    reference_people: list[ReferencePerson] = Field(default_factory=list, max_length=9)
    source_people: list[SourcePerson] = Field(default_factory=list, max_length=12)
    person_assignments: dict[str, str | None] = Field(default_factory=dict)
    replace_subjects_first: bool = False
    replacement_prompt: str = Field(default='',max_length=16000)
    warp_video: str | None = None
    camera_azimuth: float = Field(default=-30, ge=-90, le=90)
    camera_elevation: float = Field(default=10, ge=-45, le=60)
    camera_distance: float = Field(default=1, ge=0.5, le=2)
    camera_fov: float = Field(default=50, ge=20, le=100)
    camera_vertical_shift: float = Field(default=0, ge=-0.5, le=0.5)
    camera_aim_lock: bool = False
    prompt: str = Field(default='', max_length=16000)
    width: int = Field(default=768, ge=256, le=1344)
    height: int = Field(default=448, ge=256, le=1344)
    frames: int = Field(default=124, ge=22)  # one pass: up to 362 (checked below); workflows that run in parts have no limit (long_faceswap.runs_in_parts)
    steps: int | None = Field(default=None, ge=1, le=60)
    quality: str | None = Field(default=None, pattern=r'^[a-z0-9-]{1,40}$')
    seed: int = Field(default=0, ge=0, le=2147483647)
    randomize_seed: bool = True
    reference_image_size: Literal['match', 'max'] = 'match'
    source_audio: bool = True
    output_audio: Literal['generated', 'source', 'mute'] = 'generated'
    enhance: bool = False
    output_dir: str = str(VIDEOS_DIR)
    loras: list[LoraChoice] = Field(default_factory=list)
    # A repair of a finished long video: parts before repair_from_part are kept from it, the others made again.
    repair_of: str | None = Field(default=None, pattern=r'^[0-9a-f]{32}$')
    repair_from_part: int | None = Field(default=None, ge=2)
    # Replace subjects: 'face' swaps the face (FaceSwap LoRA); 'character' replaces the whole person with the reference
    # character, face, hair and clothing (Character Swap LoRA v1.5).
    replace_mode: Literal['face', 'character'] = 'face'
    # The user's own soundtrack in place of the source video's sound: the video is made to it and it is the video's sound.
    audio_guide: str | None = Field(default=None, pattern=r'^[0-9a-f]{32}\.(wav|mp3|m4a|flac|ogg)$')
    # Frames per part of a video that runs in parts (the server sets the model's maximum when it is not chosen).
    part_frames: int | None = Field(default=None, ge=22, le=2000)

    @model_validator(mode='after')
    def grouped_references(self):
        if self.workflow=='crossview' and (self.warp_video or self.replace_subjects_first) and self.frames>362:
            raise ValueError('Select at most 15.1 seconds for this workflow.')
        if self.reference_people:
            ids=[person.id for person in self.reference_people]
            images=[image for person in self.reference_people for image in person.images]
            if len(set(ids))!=len(ids) or len(images)>9 or len(set(images))!=len(images):
                raise ValueError('Use unique people and up to nine images in total.')
            if self.reference_images and self.reference_images!=images:
                raise ValueError('Reference images do not match the selected people.')
            self.reference_images=images
            owners={image:person.id for person in self.reference_people for image in person.images}
            self.person_assignments={key:owners.get(value,value) for key,value in self.person_assignments.items()}
        return self

    @field_validator('width', 'height')
    @classmethod
    def valid_size(cls, value):
        if value % 32:
            raise ValueError('Video dimensions must be multiples of 32.')
        return value

    @field_validator('frames')
    @classmethod
    def valid_frames(cls, value):
        if value % 17 != 5:
            raise ValueError('Choose a supported video duration.')
        return value


class UpscaleRequest(BaseModel):
    model_id: str = 'seedvr2-3b-fp16'
    source_video: str
    resolution: int = Field(default=1080, ge=480, le=4320)
    size_mode: Literal['short_side', 'scale'] = 'short_side'
    scale: Literal[2, 4] = 2
    memory_mode: Literal['auto', 'low_memory', 'gpu'] = 'auto'
    color_correction: Literal['lab', 'wavelet', 'wavelet_adaptive', 'hsv', 'adain', 'none'] = 'lab'
    clip_len: int = Field(default=8, ge=4, le=32)
    flash_chunk_size: int = Field(default=33, ge=9, le=129)
    flash_sampling: Literal['streaming_faithful_lowvram', 'streaming_faithful_full', 'streaming'] = 'streaming_faithful_lowvram'
    flash_sparse_ratio: float = Field(default=2.0, ge=1, le=4)
    flash_local_range: Literal[3, 5, 7, 9, 11, 13, 15] = 11
    flash_conditioning: float = Field(default=1.0, ge=0, le=2)
    flash_cache_format: Literal['int8', 'hybrid', 'float'] = 'int8'
    flash_decoder: Literal['tiny', 'full'] = 'tiny'
    flash_color: Literal['off', 'adain', 'wavelet_quarter_res', 'wavelet_full_res'] = 'off'
    batch_size: int = Field(default=5, ge=5, le=121)
    chunk_size: int = Field(default=100, ge=5, le=1000)
    temporal_overlap: int = Field(default=1, ge=0, le=16)  # SeedVR2 README: 0-16 frames
    seed: int = Field(default=100, ge=0, le=2147483647)
    preserve_audio: bool = True
    output_dir: str = str(VIDEOS_DIR)

    @field_validator('resolution')
    @classmethod
    def valid_resolution(cls, value):
        if value % 2:
            raise ValueError('Target resolution must be an even number.')
        return value

    @field_validator('clip_len')
    @classmethod
    def valid_clip_len(cls, value):
        if value % 4:
            raise ValueError('SwiftVR frame batch must be a multiple of 4.')
        return value

    @field_validator('batch_size')
    @classmethod
    def valid_batch_size(cls, value):
        if value % 4 != 1:
            raise ValueError('Frame batch size must follow 4n+1: 5, 9, 13, 17…')
        return value


def resolve_image(image_id: str) -> Path:
    # A result used as an input (job-<id>.png) is read from its saved file in the outputs: no copy in Uploads.
    job = re.fullmatch(r'job-([0-9a-f]{32})\.png', image_id)
    if job and not (UPLOADS_DIR / image_id).is_file():
        try:
            output = Path(json.loads((JOBS_DIR / job.group(1) / 'status.json').read_text(encoding='utf-8'))['output_path'])
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError('Input image not found. Upload it again.')
        if not output.is_file() or output.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
            raise ValueError('Input image not found. The result was deleted.')
        return output
    if image_id.startswith('example:'):
        root, name = EXAMPLES_DIR, image_id.removeprefix('example:')
    else:
        root, name = UPLOADS_DIR, image_id
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Input image not found. Upload it again.')
    if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
        raise ValueError('Unsupported image file.')
    return path


def resolve_video(video_id: str) -> Path:
    if not isinstance(video_id, str) or len(video_id) < 34:
        raise ValueError('Input video not found. Upload it again.')
    path = (VIDEO_UPLOADS_DIR / video_id).resolve()
    if not path.is_relative_to(VIDEO_UPLOADS_DIR.resolve()) or not path.is_file():
        raise ValueError('Input video not found. Upload it again.')
    if path.suffix.lower() not in {'.mp4', '.mov', '.mkv', '.webm'}:
        raise ValueError('Unsupported input video.')
    return path

def resolve_audio(audio_id: str) -> Path:
    path = (AUDIO_UPLOADS_DIR / audio_id).resolve()
    if not path.is_relative_to(AUDIO_UPLOADS_DIR.resolve()) or not path.is_file():
        raise ValueError('Voice reference not found. Upload it again.')
    if path.suffix.lower() not in {'.mp3', '.wav', '.m4a', '.flac', '.ogg'}:
        raise ValueError('Unsupported audio file.')
    return path


def resolve_audio_guide(audio_id: str) -> Path:
    """The file under Your audio (a request's audio_guide), named as the page names it when it is missing."""
    try:
        return resolve_audio(audio_id)
    except ValueError:
        raise ValueError('Your audio was not found. Add it again.') from None


def model_status() -> dict:
    manifest_path = DATA_DIR / 'model-manifest.json'
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        manifest = {}
    status = {}
    from .models import catalog, local_path
    items = {item.get('directory'): item for item in catalog()}
    for name in ('Qwen-Image-2.1', 'Qwen-Image-2.1-PE-T2I', 'Qwen-Image-2.1-PE-I2I'):
        entry = manifest.get(name, {})
        item = items.get(name, {'directory': name, 'kind': 'diffusers'})
        status[name] = bool(entry.get('verified') and all(
            local_path(item, f).is_file() and local_path(item, f).stat().st_size == f['bytes']
            for f in entry.get('files', [])
        ))
    return status
