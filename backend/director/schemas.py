"""Director contracts: the project files (input, manifest, artifacts), the HTTP bodies and views, the JSON Schemas of
every LLM answer, and a small JSON Schema validator (jsonschema is not in the app venv).

Times are seconds from the start of audio/source; frames are at 24 fps from the same start. Keys that are Python
keywords (`from`, `class`, `schema`) are fields with a trailing underscore and the real key as alias: read with
`Model.model_validate(data)`, write with `model.model_dump(by_alias=True)`.
"""
from __future__ import annotations
import re
import zlib
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator

SCHEMA_VERSION = 1

ProjectState = Literal['draft', 'running', 'waiting', 'blocked', 'paused', 'done', 'failed', 'cancelled']
Gate = Literal['review_cast', 'design_pick', 'approve_render']
BlockedReason = Literal['connect_llm', 'elevenlabs_key', 'disk_space', 'app_rendering_cloud', 'choose_model']
StepStatus = Literal['pending', 'running', 'done', 'failed', 'skipped']
StepName = Literal['ingest', 'transcribe', 'diarize', 'beats', 'voice_traits', 'duet', 'script_write',
                   'voice_cast', 'tts', 'refs_analysis', 'classify', 'structure', 'cast', 'design', 'grid', 'coverage',
                   'timing', 'story', 'write', 'validate', 'fix', 'compose', 'render', 'qa', 'redo', 'assemble',
                   'captions', 'deliver']
STEP_NAMES: tuple[str, ...] = StepName.__args__  # graph order (design section 2); the manifest keys
GATES: tuple[str, ...] = Gate.__args__
Format = Literal['music_clip', 'podcast_interview', 'dialogue_scene', 'cartoon_scene', 'story_ad']
FormatChoice = Literal['auto', 'music_clip', 'podcast_interview', 'dialogue_scene', 'cartoon_scene', 'story_ad']
ReferenceMode = Literal['auto', 'leads_lineup', 'part_cast_lineup', 'separate']
ContentLevel = Literal['clean', 'implied', 'bold']
LipsyncOption = Literal['auto', 'none', 'speakers']
LipsyncAmount = Literal['full', 'some']
VoiceMode = Literal['tts', 'model']
StopAfter = Literal['analysis', 'plan', 'never']
ExactWordsKind = Literal['lyrics', 'script', 'none']
WordType = Literal['word', 'audio_event']
Voice = Literal['lead', 'choir', 'both', 'none']
SungVoice = Literal['lead', 'choir', 'both']
Gender = Literal['male', 'female', 'unknown']
SpeakerRole = Literal['host', 'guest', 'narrator', 'lead_singer', 'backing', 'character']
RefKind = Literal['real_photo', 'drawn_character', 'product', 'place', 'logo']
CharacterKind = Literal['user_character', 'real_person', 'cartoon', 'invented', 'narrator']
SectionLabel = Literal['intro', 'verse', 'pre_chorus', 'chorus', 'bridge', 'solo', 'instrumental', 'outro',
                       'segment', 'act']
PartKind = Literal['instrumental', 'sung', 'speech', 'silent']
CutReason = Literal['start', 'section', 'line', 'bar', 'candidate', 'border']
Engine = Literal['ref2va', 't2v']
Technique = Literal['reference', 'keyframe']
PartReferenceMode = Literal['leads_lineup', 'part_cast_lineup', 'separate']
TakeStatus = Literal['submitting', 'queued', 'running', 'succeeded', 'failed', 'cancelled']
JobKind = Literal['multi-reference', 'video', 'image']
QaClass = Literal['off_model', 'off_style', 'child_like', 'text_or_stamps', 'graphic', 'broken', 'line_not_shown',
                  'wrong_mouth', 'missing_planned_shot', 'no_clean_end']
HARD_QA_CLASSES = ('child_like', 'graphic', 'text_or_stamps')
PartState = Literal['waiting', 'queued', 'rendering', 'checking', 'passed', 'redo', 'needs_you', 'failed',
                    'cancelled', 'filler']
FinalState = Literal['none', 'building', 'ready', 'outdated']
ElevenLabsSource = Literal['own', 'moise']
# A part's audio guide: mix | music | silence | speaker:<S> (design 10.6, no_stems.md).
AUDIO_SOURCE_PATTERN = r'^(mix|music|silence|speaker:S\d+)$'
SETUP_CODE_PATTERN = r'^(A|C\d+|D\d+|E|I\d+|X|P|R|N)$'
PROJECT_ID_PATTERN = r'^d\d{8}-\d{6}-[0-9a-f]{6}$'


class _Model(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


# ---- input.json (3.3) ------------------------------------------------------------------------------------------

class AudioInput(_Model):
    upload_id: str
    name: str = ''
    start: float = Field(default=0.0, ge=0)
    end: float | None = None


class ExactWords(_Model):
    kind: ExactWordsKind = 'none'
    value: str = ''


class ReferenceInput(_Model):
    image_id: str
    name: str = ''
    label: str = ''
    person_id: str | None = None
    role_hint: str = ''


class Options(_Model):
    # The sizes every render engine accepts: Character reference takes 256 to 1344 px in steps of 32.
    width: int = Field(default=1344, ge=256, le=1344, multiple_of=32)
    height: int = Field(default=768, ge=256, le=1344, multiple_of=32)
    fps: Literal[24] = 24
    # Ido chooses every model; a render that needs one that is not chosen stops and asks (BlockedReason choose_model).
    # reference: the video model gets the character pictures; keyframe: an image model draws the first frame of each
    # part from the pictures, and the video model starts from it.
    technique: Technique = 'reference'
    ref_model: str | None = None
    t2v_model: str | None = None
    image_model: str | None = None
    quality: str | None = Field(default=None, pattern=r'^[a-z0-9-]{1,40}$')
    steps: int | None = Field(default=None, ge=1, le=60)
    reference_mode: ReferenceMode = 'auto'
    content_level: ContentLevel = 'implied'
    lipsync: LipsyncOption = 'auto'
    lipsync_amount: LipsyncAmount = 'full'    # songs: full = every lead line of the singer; some = a third of the parts
    voice_mode: VoiceMode = 'tts'
    # Lead decision 5: fully automatic by default; "Show me the plan before rendering" sets 'plan'.
    stop_after: StopAfter = 'never'
    max_redo_per_part: int = Field(default=2, ge=0)
    redo_budget_ratio: float = Field(default=0.35, ge=0, le=1)
    max_waves: int = Field(default=3, ge=1)
    seed_base: int | None = None    # None: default_seed_base(id)
    language: str | None = None
    captions: bool = False
    # Every on-screen character is first drawn in one style (photos keep the person's identity).
    create_characters: bool = False
    character_style: str = Field('', max_length=400)

    @field_validator('character_style')
    @classmethod
    def _style_words(cls, value: str) -> str:
        # The style text is added to every scene prompt, so a word the content rules block would stop every scene.
        from .plan import policy
        from .plan.validators import BRANDS
        found = {m[0].lower() for pattern in (policy.MINOR, policy.HARD) for m in pattern.finditer(value)}
        found = sorted(found | {name for name in BRANDS if re.search(rf'(?<!\w){re.escape(name)}(?!\w)', value.casefold())})
        if found:
            raise ValueError(f'Remove these words from the character style: {", ".join(found)}.')
        return value


class CreateProjectBody(_Model):
    """POST /api/director/projects: input.json without id and created_at."""
    title: str = ''
    brief: str = ''
    audio: AudioInput | None = None
    exact_words: ExactWords = Field(default_factory=ExactWords)
    references: list[ReferenceInput] = Field(default_factory=list)
    format: FormatChoice = 'auto'
    options: Options = Field(default_factory=Options)


class Input(CreateProjectBody):
    id: str = Field(pattern=PROJECT_ID_PATTERN)
    created_at: float


def default_seed_base(project_id: str) -> int:
    return 20260000 + zlib.crc32(project_id.encode()) % 100000


# ---- manifest.json (3.2) ---------------------------------------------------------------------------------------

class Blocked(_Model):
    reason: BlockedReason
    message: str = ''


class StepState(_Model):
    state: StepStatus = 'pending'
    input_hash: str | None = None
    code_version: int = 0
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    outputs: dict[str, str] = Field(default_factory=dict)   # {relpath: "sha256:..."}
    error: str | None = None


class Manifest(_Model):
    schema_: int = Field(default=SCHEMA_VERSION, alias='schema')
    id: str
    revision: int = 0
    analysis_revision: int = 0
    state: ProjectState = 'draft'
    blocked: Blocked | None = None
    waiting_for: Gate | None = None
    steps: dict[str, StepState] = Field(default_factory=dict)
    updated_at: float = 0.0


# ---- analysis artifacts (4.1 to 4.7) ---------------------------------------------------------------------------

class Word(_Model):
    i: int
    text: str
    start: float
    end: float
    type: WordType = 'word'
    speaker: str | None = None
    spoken: str | None = None


class Chunk(_Model):
    start: float
    end: float


class Words(_Model):
    engine: str = 'scribe_v3'
    source: Literal['mix', 'tts'] = 'mix'
    language: str | None = None
    duration: float
    squeeze_repaired: bool = False
    chunks: list[Chunk] = Field(default_factory=list)
    aligned_to_text: bool = False
    words: list[Word] = Field(default_factory=list)


class Turn(_Model):
    id: str
    speaker: str
    start: float
    end: float
    words: tuple[int, int]      # first and last word index, inclusive
    text: str = ''


class Speaker(_Model):
    id: str
    labels: list[str] = Field(default_factory=list)
    seconds: float = 0.0
    turns: int = 0


class CutCandidate(_Model):
    t: float
    gap: float
    speaker_change: bool = False


class SongLine(_Model):
    start: float
    end: float
    voice: Voice
    n_words: int = 0
    method: Literal['words', 'listen'] = 'words'
    singer: str | None = None


class MergeSuggestion(_Model):
    from_: str = Field(alias='from')
    into: str
    why: str = ''
    confidence: float = Field(default=0.5, ge=0, le=1)


class SpeakerSuggestions(_Model):
    speaker_merges: list[MergeSuggestion] = Field(default_factory=list)


class Speakers(_Model):
    turns: list[Turn] = Field(default_factory=list)
    speakers: list[Speaker] = Field(default_factory=list)
    cut_candidates: list[CutCandidate] = Field(default_factory=list)
    song_lines: list[SongLine] = Field(default_factory=list)
    suggestions: SpeakerSuggestions = Field(default_factory=SpeakerSuggestions)


class BeatCandidate(_Model):
    bpm: float
    score: float
    onbeat_ratio: float


class Beats(_Model):
    bpm: float
    phase: float
    seconds: float
    beat: float
    bar: float
    downbeat_index: int = 0
    score: float = 0.0
    flux_mean: float = 0.0
    onbeat_ratio: float = 0.0
    candidates: list[BeatCandidate] = Field(default_factory=list)


class SongSummary(_Model):
    lead_singers: int = Field(ge=0)


class SpeakerTraits(_Model):
    id: str
    gender: Gender
    age_range: str
    role: SpeakerRole
    tone: str = ''
    emotion_by_turn: dict[str, str] = Field(default_factory=dict)
    language: str | None = None
    is_character_voice: bool = False
    likely_name: str | None = None
    name_evidence: str | None = None
    same_as: str | None = None
    confidence: float = Field(ge=0, le=1)


class VoiceTraits(_Model):
    model: str
    auth_mode: str
    song: SongSummary | None = None
    speakers: list[SpeakerTraits] = Field(default_factory=list)


class PersonMatch(_Model):
    person_id: str
    name: str = ''
    cosine: float


class RefImage(_Model):
    image_id: str
    faces: int = 0
    face_boxes: list[tuple[int, int, int, int]] = Field(default_factory=list)   # [x, y, w, h]
    gender: Gender | None = None
    gender_score: float | None = None
    person_match: PersonMatch | None = None
    kind: RefKind
    look: str = ''
    wardrobe: str = ''
    show: str | None = None
    adult: bool
    adult_reason: str = ''


class Refs(_Model):
    images: list[RefImage] = Field(default_factory=list)


class Classify(_Model):
    format: Format
    confidence: float = Field(ge=0, le=1)
    why: str = ''
    language: str | None = None
    user_forced: bool = False


class Section(_Model):
    label: SectionLabel
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class StoryBeat(_Model):
    at: float
    beat: str


class Hook(_Model):
    start: float
    topic: str


class Structure(_Model):
    sections: list[Section]
    story_beats: list[StoryBeat] = Field(default_factory=list)
    hooks: list[Hook] = Field(default_factory=list)


# ---- plan artifacts (4.8 to 4.11, 4.14, 4.15) ------------------------------------------------------------------

class TtsVoice(_Model):
    engine: Literal['elevenlabs'] = 'elevenlabs'
    voice_id: str
    model: str = 'eleven_v4'


class CharacterVoice(_Model):
    speaker: str | None = None
    tts: TtsVoice | None = None


class CharacterReference(_Model):
    image_ids: list[str] = Field(default_factory=list)
    person_id: str | None = None
    stamp: int | None = None


class Character(_Model):
    id: str = Field(pattern=r'^C\d+$')
    name: str
    kind: CharacterKind
    on_screen: bool = True
    gender: Gender = 'unknown'
    age: str = ''
    look: str = ''
    wardrobe: str = ''
    identity_marks: list[str] = Field(default_factory=list)
    voice: CharacterVoice = Field(default_factory=CharacterVoice)
    reference: CharacterReference = Field(default_factory=CharacterReference)
    confidence: float = Field(default=1.0, ge=0, le=1)
    why: str = ''


class Cast(_Model):
    characters: list[Character] = Field(default_factory=list)
    speaker_map: dict[str, str] = Field(default_factory=dict)   # {"S1": "C1", "choir": "group"}
    confirmed_by_user: bool = False


class GridLine(_Model):
    at: float           # seconds from the part start
    dur: float
    speaker: str | None = None
    voice: Voice | None = None


class GridPart(_Model):
    index: int = Field(ge=0)
    start: float
    end: float
    first_frame: int = Field(ge=0)
    keep: int = Field(ge=1)
    render: int = Field(ge=22, le=362)
    kind: PartKind
    section: str | None = None
    words: str = ''
    lines: list[GridLine] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    sung_seconds: float = 0.0
    cut_reason: CutReason = 'line'


class Grid(_Model):
    fps: Literal[24] = 24
    grid: Literal['h3'] = 'h3'
    max_render: int = 362
    spare_min: int = 4
    parts: list[GridPart] = Field(default_factory=list)


class MusicCoveragePart(_Model):
    index: int
    shots: int = Field(ge=1)
    line_plan: list[str] = Field(default_factory=list)
    setting: str = ''
    solo: bool = False
    back_and_forth: bool = False


class Setup(_Model):
    code: str = Field(pattern=SETUP_CODE_PATTERN)
    location: str = ''
    shot: str = ''
    angle: str = ''
    lens: str = ''
    move: str = ''
    visible: list[str] = Field(default_factory=list)


class CoverageShot(_Model):
    setup: str = Field(pattern=SETUP_CODE_PATTERN)
    start: float


class SpeechCoveragePart(_Model):
    index: int
    setup: str = Field(pattern=SETUP_CODE_PATTERN)
    speaker_visible: str | None = None
    shots: list[CoverageShot] = Field(default_factory=list)
    voice_over: bool = False


class Coverage(_Model):
    """Music: parts of MusicCoveragePart. Speech: blocking, setups and parts of SpeechCoveragePart."""
    blocking: list[str] = Field(default_factory=list)
    setups: list[Setup] = Field(default_factory=list)
    parts: list[MusicCoveragePart | SpeechCoveragePart] = Field(default_factory=list)


class ShotSpan(_Model):
    shot: int = Field(ge=1)
    from_frame: int = Field(ge=0)
    to_frame: int = Field(ge=0)
    visible_to_frame: int | None = None   # only on a shot that runs into the tail (beyond keep)
    from_: float = Field(alias='from')
    to: float
    visible_to: float | None = None
    lines: list[str] = Field(default_factory=list)
    voices: list[Voice] = Field(default_factory=list)


class PartTiming(_Model):
    index: int
    render: int
    keep: int
    shots: int = Field(ge=1)
    shots_requested: int = Field(ge=1)
    table: list[ShotSpan] = Field(default_factory=list)
    lipsync_shot: int | None = None
    lipsync_shots: list[int] = Field(default_factory=list)


class Timing(_Model):
    parts: list[PartTiming] = Field(default_factory=list)


class StoryPart(_Model):
    index: int
    idea: str
    setting: str
    beat: str = ''


class Story(_Model):
    arc: str
    peaks: list[int] = Field(default_factory=list)
    parts: list[StoryPart] = Field(default_factory=list)


class ScriptStyle(_Model):
    prefix: str = ''
    ending: str = ''


class PartReference(_Model):
    mode: PartReferenceMode
    files: list[str] = Field(default_factory=list)
    image_labels: list[str] = Field(default_factory=list)


class Issue(_Model):
    rule: int
    detail: str


class Validation(_Model):
    ok: bool = True
    issues: list[Issue] = Field(default_factory=list)


class ScriptPart(_Model):
    index: int
    engine: Engine = 'ref2va'
    cast: list[str] = Field(default_factory=list)
    lipsync: str | None = None
    audio_source: str = Field(default='music', pattern=AUDIO_SOURCE_PATTERN)
    shots: int = Field(default=1, ge=1)
    lipsync_shot: int | None = None
    lipsync_shots: list[int] = Field(default_factory=list)
    line_plan: list[str] = Field(default_factory=list)
    setting: str = ''
    idea: str = ''
    writer_prompt: str = ''
    final_prompt: str = ''
    final_prompt_hash: str = ''
    reference: PartReference | None = None
    pictures: dict[str, PartPicture] = Field(default_factory=dict)
    # A picture of Ido's the part opens on (an upload id): the keyframe technique uses it in place of a drawn frame,
    # and a Ref2VA part gets it as its first frame next to the character pictures.
    first_frame: str | None = None
    locked: bool = False
    pinned_take: int | None = None
    needs_rewrite: bool = False
    outdated: bool = False
    notes: list[str] = Field(default_factory=list)
    validation: Validation = Field(default_factory=Validation)


class Script(_Model):
    playbook: str
    playbook_version: int
    style: ScriptStyle = Field(default_factory=ScriptStyle)
    parts: list[ScriptPart] = Field(default_factory=list)


# ---- renders (4.12, 4.13) --------------------------------------------------------------------------------------

class TakeChecks(_Model):
    frames_ok: bool = True
    cuts: list[int] = Field(default_factory=list)
    expected_cuts: int = 0
    tail_sliver: bool = False
    black: bool = False


class QaProblem(_Model):
    class_: QaClass = Field(alias='class')
    shot: int | None = None
    detail: str = ''


class QaVerdict(_Model):
    verdict: Literal['ok', 'redo']
    severity: Literal['hard', 'soft'] | None = None
    problems: list[QaProblem] = Field(default_factory=list)
    checked_by: list[str] = Field(default_factory=list)     # "<model>/<auth mode>"
    second_check: QaVerdict | None = None


class Take(_Model):
    take: int = Field(ge=1)
    status: TakeStatus
    job_id: str | None = None
    kind: JobKind
    endpoint: str
    payload: dict[str, Any] = Field(default_factory=dict)
    seed: int
    payload_hash: str = ''
    final_prompt_hash: str = ''
    plan_revision: int = 0
    audio_upload: str | None = None
    ref_uploads: list[str] = Field(default_factory=list)
    video_path: str | None = None
    frames: int = 0
    submitted_at: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0
    cancelled_by: Literal['director', 'user'] | None = None
    checks: TakeChecks | None = None
    qa: QaVerdict | None = None
    accepted_by_user: bool = False
    chosen: bool = False


class Takes(RootModel[dict[str, list[Take]]]):
    """renders/takes.json: {"<part index>": [Take, ...]}, append-only."""


class Join(_Model):
    take: int
    path: str
    cuts: list[int] = Field(default_factory=list)
    n: int
    keep: int
    a: int
    b: int
    hold: bool = False
    v: int = 3
    rate: float


class Joins(RootModel[dict[str, Join]]):
    """renders/joins.json: {"<part index>": Join}."""


# ---- chat.jsonl and plan/edits.json (4.16, 4.17) ---------------------------------------------------------------

class ChatMessage(_Model):
    id: str = Field(pattern=r'^m_\d{4,}$')
    role: Literal['user', 'director']
    text: str
    parts: list[int] | None = None
    at: float
    applied_in: str | None = None


class AcceptedMerge(_Model):
    from_: str = Field(alias='from')
    into: str


class SpeakerEdits(_Model):
    renames: dict[str, str] = Field(default_factory=dict)
    line_speaker: dict[str, str] = Field(default_factory=dict)    # {"L33": "S2"}
    line_voice: dict[str, Voice] = Field(default_factory=dict)    # {"L12": "choir"}
    merges_accepted: list[AcceptedMerge] = Field(default_factory=list)


class PartPicture(_Model):
    """Another picture of a character for one part (a close-up, another place, a zombie make-up), and what it
    shows when that differs from the cast entry; the cast entry stays as it is for the other parts."""
    image_id: str
    wardrobe: str | None = None
    identity_marks: list[str] | None = None


class CastEdit(_Model):
    name: str | None = None
    kind: CharacterKind | None = None
    on_screen: bool | None = None
    gender: Gender | None = None
    age: str | None = None
    look: str | None = None
    wardrobe: str | None = None
    identity_marks: list[str] | None = None
    image_ids: list[str] | None = None
    height_px: int | None = None
    voice: CharacterVoice | None = None


class PartEdit(_Model):
    """Also the body of PUT .../parts/{index}. Only the keys that were sent count (model_fields_set): an explicit
    `lipsync: null` turns lip sync off."""
    writer_prompt: str | None = None
    lipsync: str | None = None
    cast: list[str] | None = None
    audio_source: str | None = Field(default=None, pattern=AUDIO_SOURCE_PATTERN)
    engine: Engine | None = None
    locked: bool | None = None
    pinned_take: int | None = None
    pictures: dict[str, PartPicture] | None = None
    # The part's own opening picture (an upload id); kept on the script part as first_frame.
    opening_picture: str | None = Field(default=None, pattern=r'^[A-Za-z0-9_.-]{1,120}$')


class BorderEdit(_Model):
    after: int
    t: float


class Edits(_Model):
    speakers: SpeakerEdits = Field(default_factory=SpeakerEdits)
    sections: list[Section] | None = None
    cast: dict[str, CastEdit] = Field(default_factory=dict)
    parts: dict[str, PartEdit] = Field(default_factory=dict)
    borders: list[BorderEdit] = Field(default_factory=list)


# ---- HTTP bodies (section 6) -----------------------------------------------------------------------------------

class PatchProjectBody(_Model):
    title: str | None = None
    brief: str | None = None
    exact_words: ExactWords | None = None
    options: dict[str, Any] | None = None    # a partial Options: merged over the saved options, then validated
    stop_after: StopAfter | None = None


class RunBody(_Model):
    from_: StepName | None = Field(default=None, alias='from')
    only: StepName | None = None
    until: StepName | None = None


class CancelBody(_Model):
    cancel_jobs: bool = True


class ApproveBody(_Model):
    gate: Gate


class LineSpeaker(_Model):
    line: str
    speaker: str


class LineVoice(_Model):
    line: str
    voice: Voice


class SpeakersBody(_Model):
    renames: dict[str, str] | None = None
    line_speaker: list[LineSpeaker] | None = None
    line_voice: list[LineVoice] | None = None
    merges: list[AcceptedMerge] | None = None


class SectionsBody(_Model):
    sections: list[Section]


class CharacterPatch(CastEdit):
    id: str = Field(pattern=r'^C\d+$')


class CastBody(_Model):
    characters: list[CharacterPatch] = Field(default_factory=list)
    speaker_map: dict[str, str] | None = None


class PickBody(_Model):
    """A finished image job (a design or a swap), or a picture from the uploads."""
    job_id: str | None = None
    image_id: str | None = None


class SwapBody(_Model):
    """The picture (an upload id) whose person goes into the character's picture."""
    image_id: str
    seed: int | None = Field(default=None, ge=0, le=2147483647)


class SwapResponse(_Model):
    job_id: str


class PartBody(PartEdit):
    pass


class BorderBody(_Model):
    end: float


class RerenderBody(_Model):
    reason: str | None = None


class TakeBody(_Model):
    take: int = Field(ge=1)


class RewriteBody(_Model):
    note: str | None = None
    keep_locked: bool = True


class MessageBody(_Model):
    text: str = Field(min_length=1, max_length=4000)
    parts: list[int] | None = None


class DirectorSettingsBody(_Model):
    elevenlabs_key: str | None = None      # an empty string deletes the saved key
    elevenlabs_source: ElevenLabsSource | None = None


# ---- HTTP responses and views (section 6) ----------------------------------------------------------------------

class CreatedProject(_Model):
    id: str
    state: ProjectState
    revision: int


class Progress(_Model):
    done: int = 0
    total: int = 0


class ProjectSummary(_Model):
    id: str
    title: str
    state: ProjectState
    waiting_for: Gate | None = None
    blocked: Blocked | None = None
    created_at: float
    updated_at: float
    format: FormatChoice
    poster_url: str | None = None
    duration: float | None = None
    progress: Progress = Field(default_factory=Progress)


class ProjectList(_Model):
    projects: list[ProjectSummary] = Field(default_factory=list)


class StateResponse(_Model):
    state: ProjectState


class CancelResponse(_Model):
    state: Literal['cancelled'] = 'cancelled'
    cancelled_jobs: list[str] = Field(default_factory=list)


class Activity(_Model):
    step: str | None = None
    text: str = ''
    started_at: float | None = None


class StepView(_Model):
    name: StepName
    state: StepStatus
    seconds: float | None = None
    error: str | None = None


class SpeakerView(_Model):
    id: str
    name: str
    voice: str | None = None          # "male, about 30, warm"; None when known from the words only
    seconds: float = 0.0
    lines: int = 0
    character: str | None = None
    check: bool = False               # shown as "Check this"
    sample_url: str | None = None


class LineView(_Model):
    id: str                           # "L12", the key used by SpeakersBody and SpeakerEdits
    start: float
    end: float
    speaker: str | None = None
    voice: Voice | None = None
    text: str = ''


class AnalysisView(_Model):
    duration: float | None = None
    language: str | None = None
    format: Format | None = None
    bpm: float | None = None
    speakers: list[SpeakerView] = Field(default_factory=list)
    structure: list[Section] = Field(default_factory=list)
    lines: list[LineView] = Field(default_factory=list)
    words: list[Word] | None = None   # only with ?full=true or when analysis_revision changed


class TakeView(_Model):
    take: int
    status: TakeStatus
    job_id: str | None = None
    qa: QaVerdict | None = None
    chosen: bool = False
    seed: int
    poster_url: str | None = None
    sheet_url: str | None = None


class PartView(_Model):
    index: int
    start: float
    end: float
    keep: int
    render: int
    kind: PartKind
    section: str | None = None
    cast: list[str] = Field(default_factory=list)
    lipsync: str | None = None
    audio_source: str = 'music'
    engine: Engine = 'ref2va'
    shots: int = 1
    timing: list[ShotSpan] = Field(default_factory=list)
    writer_prompt: str = ''
    validation: Validation | None = None
    state: PartState = 'waiting'
    queue_position: int | None = None
    step: int | None = None
    total_steps: int | None = None
    needs_rewrite: bool = False
    outdated: bool = False
    takes: list[TakeView] = Field(default_factory=list)
    locked: bool = False
    opening_picture: str | None = None  # not first_frame: on a grid part that is a frame number


class ChatView(_Model):
    id: str
    role: Literal['user', 'director']
    text: str
    parts: list[int] | None = None
    applied: bool = False


class Estimate(_Model):
    render_frames: int = 0
    gpu_seconds: int = 0


class FinalView(_Model):
    state: FinalState = 'none'
    url: str | None = None
    frames: int | None = None


class ProjectView(_Model):
    id: str
    title: str
    revision: int
    analysis_revision: int
    state: ProjectState
    waiting_for: Gate | None = None
    blocked: Blocked | None = None
    stop_after: StopAfter
    activity: Activity | None = None
    input: Input
    steps: list[StepView] = Field(default_factory=list)
    analysis: AnalysisView | None = None
    suggestions: SpeakerSuggestions = Field(default_factory=SpeakerSuggestions)
    cast: Cast | None = None
    parts: list[PartView] = Field(default_factory=list)
    chat: list[ChatView] = Field(default_factory=list)
    estimate: Estimate | None = None
    final: FinalView = Field(default_factory=FinalView)


class PartResponse(_Model):
    part: PartView
    validation: Validation | None = None


class RerenderResponse(_Model):
    take: int


class MessageRef(_Model):
    id: str
    at: float


class MessageResponse(_Model):
    message: MessageRef


class EventsResponse(_Model):
    events: list[dict[str, Any]] = Field(default_factory=list)
    next: int = 0


class DirectorSettings(_Model):
    elevenlabs_saved: bool = False
    elevenlabs_source: ElevenLabsSource = 'own'     # lead decision 3: the own key first, the Moise relay opt-in
    moise_available: bool = False


class ActivityProject(_Model):
    id: str
    title: str
    step: str | None = None


class DirectorActivity(_Model):
    """The `director` field of GET /api/activity."""
    running: int = 0
    projects: list[ActivityProject] = Field(default_factory=list)


# ---- LLM answers (what each LLM call must return) --------------------------------------------------------------

class VoiceTraitsAnswer(_Model):
    song: SongSummary | None = None
    speakers: list[SpeakerTraits]


class ListenedLine(_Model):
    line: int
    voice: SungVoice
    singer_gender: Gender
    confidence: float = Field(ge=0, le=1)


class SongLinesAnswer(_Model):
    lead_singers: int = Field(ge=0)
    lines: list[ListenedLine]


class RefDescription(_Model):
    index: int = Field(ge=1)          # reference image number as named in the request
    kind: RefKind
    look: str
    wardrobe: str = ''
    show: str | None = None
    adult: bool
    adult_reason: str
    count: int = Field(ge=0)


class RefsAnswer(_Model):
    images: list[RefDescription]


class ClassifyAnswer(_Model):
    format: Format
    confidence: float = Field(ge=0, le=1)
    why: str
    language: str | None = None


class CastAnswer(_Model):
    characters: list[Character]
    speaker_map: dict[str, str]


class ScriptTurn(_Model):
    speaker: str = Field(pattern=r'^C\d+$')
    text: str
    acting: str = ''
    sound_tag: str | None = None


class ScriptTextAnswer(_Model):
    """script_write (no audio): plan/script_text.json plus the cast decided in the same call."""
    turns: list[ScriptTurn]
    narrator: str | None = None
    background: str | None = None
    characters: list[Character]


class VoiceChoice(_Model):
    character: str = Field(pattern=r'^C\d+$')
    voice_name: str
    why: str = ''


class VoiceCastAnswer(_Model):
    voices: list[VoiceChoice]


class DesignChoice(_Model):
    character: str = Field(pattern=r'^C\d+$')
    choice: int = Field(ge=1)         # design number as named in the request
    why: str = ''


class DesignPickAnswer(_Model):
    picks: list[DesignChoice]


class MusicCoverageAnswer(_Model):
    parts: list[MusicCoveragePart]


class PlannedShot(_Model):
    setup: str = Field(pattern=SETUP_CODE_PATTERN)
    start: float = Field(ge=0)
    visible: list[str] = Field(default_factory=list)
    speaker_visible: str | None = None


class SpeechCoverageAnswer(_Model):
    blocking: list[str] = Field(default_factory=list)
    setups: list[Setup]
    shots: list[PlannedShot]


class WrittenPart(_Model):
    index: int
    shots: int = Field(ge=1)
    setting: str
    solo: bool = False
    tropes: list[str] = Field(default_factory=list)
    back_and_forth: bool = False
    line_plan: list[str] = Field(default_factory=list)
    lipsync: str | None = None
    idea: str
    prompt: str = Field(min_length=1)


class WriteAnswer(_Model):
    """write, its checker, fix and the whole-piece critic (the critic returns only changed parts)."""
    parts: list[WrittenPart]


class QaPartVerdict(_Model):
    index: int
    verdict: Literal['ok', 'redo']
    severity: Literal['hard', 'soft'] | None = None
    problems: list[QaProblem] = Field(default_factory=list)
    fix: str = ''


class QaAnswer(_Model):
    """qa vision check, the hard check and the strict second check."""
    parts: list[QaPartVerdict]


LLM_ANSWERS: dict[str, type[BaseModel]] = {
    'voice_traits': VoiceTraitsAnswer, 'song_lines': SongLinesAnswer, 'refs_analysis': RefsAnswer,
    'classify': ClassifyAnswer, 'structure': Structure, 'cast': CastAnswer, 'script_write': ScriptTextAnswer,
    'voice_cast': VoiceCastAnswer, 'design': DesignPickAnswer, 'coverage_music': MusicCoverageAnswer,
    'coverage_speech': SpeechCoverageAnswer, 'story': Story, 'write': WriteAnswer, 'fix': WriteAnswer,
    'critic': WriteAnswer, 'qa': QaAnswer, 'hard_check': QaAnswer,
}


def llm_schema(name: str) -> dict:
    """The JSON Schema an LLM answer of that kind must match (passed to LlmClient.call_json)."""
    return LLM_ANSWERS[name].model_json_schema(by_alias=True)


# ---- the small validator ---------------------------------------------------------------------------------------

_TYPES = {'string': str, 'boolean': bool, 'object': dict, 'array': list}
_BOUNDS = (('minimum', lambda v, b: v >= b, '>='), ('maximum', lambda v, b: v <= b, '<='),
           ('exclusiveMinimum', lambda v, b: v > b, '>'), ('exclusiveMaximum', lambda v, b: v < b, '<'))


def _type_ok(value, kind: str) -> bool:
    if kind == 'null':
        return value is None
    if kind == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == 'number':
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[kind])


def validate(obj, schema: dict) -> list[str]:
    """Errors of obj against a JSON Schema, [] when it matches. Covers the subset pydantic writes: $ref/$defs, anyOf,
    oneOf, allOf, type, enum, const, required, properties, additionalProperties, items, prefixItems, lengths, ranges,
    pattern."""
    defs = schema.get('$defs', {})

    def check(value, node: dict, path: str) -> list[str]:
        if '$ref' in node:
            node = {**defs[node['$ref'].rsplit('/', 1)[-1]], **{k: v for k, v in node.items() if k != '$ref'}}
        errors: list[str] = []
        for part in node.get('allOf', ()):
            errors += check(value, part, path)
        options = node.get('anyOf') or node.get('oneOf')
        if options:
            found = [check(value, option, path) for option in options]
            if all(found):
                return errors + min(found, key=len)
        kind = node.get('type')
        if kind:
            kinds = kind if isinstance(kind, list) else [kind]
            if not any(_type_ok(value, k) for k in kinds):
                return errors + [f'{path}: expected {" or ".join(kinds)}, got {type(value).__name__}']
        if 'const' in node and value != node['const']:
            errors.append(f'{path}: must be {node["const"]!r}')
        if 'enum' in node and value not in node['enum']:
            errors.append(f'{path}: must be one of {", ".join(map(repr, node["enum"]))}')
        if isinstance(value, str):
            if len(value) < node.get('minLength', 0):
                errors.append(f'{path}: must have at least {node["minLength"]} characters')
            if 'maxLength' in node and len(value) > node['maxLength']:
                errors.append(f'{path}: must have at most {node["maxLength"]} characters')
            if 'pattern' in node and not re.search(node['pattern'], value):
                errors.append(f'{path}: must match {node["pattern"]}')
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            errors += [f'{path}: must be {word} {node[key]}' for key, test, word in _BOUNDS
                       if key in node and not test(value, node[key])]
        if isinstance(value, dict):
            properties = node.get('properties', {})
            errors += [f'{path}: missing required key {key!r}' for key in node.get('required', ()) if key not in value]
            extra = node.get('additionalProperties', True)
            for key, item in value.items():
                if key in properties:
                    errors += check(item, properties[key], f'{path}.{key}')
                elif extra is False:
                    errors.append(f'{path}: unexpected key {key!r}')
                elif isinstance(extra, dict):
                    errors += check(item, extra, f'{path}.{key}')
        if isinstance(value, list):
            if len(value) < node.get('minItems', 0):
                errors.append(f'{path}: must have at least {node["minItems"]} items')
            if 'maxItems' in node and len(value) > node['maxItems']:
                errors.append(f'{path}: must have at most {node["maxItems"]} items')
            prefix = node.get('prefixItems', [])
            for index, item in enumerate(value):
                if index < len(prefix):
                    errors += check(item, prefix[index], f'{path}[{index}]')
                elif isinstance(node.get('items'), dict):
                    errors += check(item, node['items'], f'{path}[{index}]')
        return errors

    return check(obj, schema, '$')
