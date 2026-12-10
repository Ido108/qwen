"""Voice traits per speaker and the song listening pass (design 8.5): short clips of each speaker to an audio LLM,
with a text-only fallback on the transcript when no model can take audio."""
from __future__ import annotations
from pathlib import Path
from ...llm.api import Attachment, LlmError
from ..schemas import llm_schema
from .audio_io import duration, to_mp3

MIN_SECONDS = 20.0
MAX_SECONDS = 40.0
MAX_CLIPS = 4
INLINE_CAP = 12 * 1024 * 1024
LISTEN_PIECE = 180.0
TEXT_ONLY_CONFIDENCE = 0.5
NO_AUDIO_MODEL = ('UNSUPPORTED_ATTACHMENT', 'NOT_CONNECTED')


def no_audio_model(failure: LlmError) -> bool:
    """No model can take the audio: none is connected, or the account of the audio model has no credit (HTTP 402)."""
    return failure.code in NO_AUDIO_MODEL or getattr(failure, 'status', None) == 402

TRAITS_SYSTEM = """You listen to short clips of the speakers or singers of one recording and describe each voice.
For every speaker id give: gender (male, female or unknown), age_range (for example "30-40"), role (host, guest,
narrator, lead_singer, backing or character), tone (a few words), emotion_by_turn (turn id to one word, only for the
turns you heard or read), language (ISO code), is_character_voice (true for a cartoon or acted character voice),
likely_name with name_evidence (only a name said in the recording, how others address the speaker, or a name in the
brief; quote where it comes from), same_as (another speaker id that sounds like the same person, else null) and a
confidence from 0 to 1. Never name a private person without evidence: use null. For a song also give song.lead_singers,
the number of different lead voices. Answer with JSON only."""

TEXT_SYSTEM = TRAITS_SYSTEM.replace('You listen to short clips of the speakers or singers of one recording and describe '
                                    'each voice.', 'You cannot hear the recording: you read its transcript and guess '
                                    'each voice from the words, the content and how people address each other.') + \
    ' Without audio every confidence is at most 0.5.'

LISTEN_SYSTEM = """You listen to a song and the numbered list of its sung lines with their times.
For every line say who sings it: voice is lead (one lead voice), choir (a group or backing voices) or both; give the
singer_gender of the lead (male, female or unknown) and a confidence from 0 to 1. Also give lead_singers, the number
of different lead voices in the whole song. Answer with JSON only."""


def _clock(seconds: float) -> str:
    return f'{int(seconds // 60)}:{seconds % 60:05.2f}'


def transcript_text(turns: list[dict], limit: int = 400) -> str:
    rows = [f"{t['id']} {t['speaker']} {_clock(t['start'])}-{_clock(t['end'])}: {t['text']}" for t in turns[:limit]]
    if len(turns) > limit:
        rows.append(f'... {len(turns) - limit} more turns')
    return '\n'.join(rows)


def sample_clips(speakers: dict, src: Path, out_dir: Path, ffmpeg: str | None = None) -> list[dict]:
    """Per speaker the longest clean turns (no overlap with another speaker's turn) until 20 s, at most 4 turns and
    40 s: [{speaker, turn, start, end, path, name}], each a mono 16 kHz MP3."""
    turn_list = speakers['turns']
    clips = []
    for speaker in speakers['speakers']:
        own = [t for t in turn_list if t['speaker'] == speaker['id']]
        others = [t for t in turn_list if t['speaker'] != speaker['id']]
        clean = [t for t in own if not any(o['start'] < t['end'] and o['end'] > t['start'] for o in others)]
        total = 0.0
        for turn in sorted(clean or own, key=lambda t: t['end'] - t['start'], reverse=True)[:MAX_CLIPS]:
            if total >= MIN_SECONDS:
                break
            length = min(turn['end'] - turn['start'], MAX_SECONDS - total)
            if length <= 0.2:
                break
            path = to_mp3(src, Path(out_dir) / f"{speaker['id']}_{turn['id']}.mp3", turn['start'], length, ffmpeg=ffmpeg)
            clips.append({'speaker': speaker['id'], 'turn': turn['id'], 'start': turn['start'],
                          'end': round(turn['start'] + length, 3), 'path': path})
            total += length
    size = 0
    kept = []
    for n, clip in enumerate(clips, start=1):
        size += clip['path'].stat().st_size
        if size > INLINE_CAP:
            break
        kept.append({**clip, 'name': f"Clip {n} = speaker {clip['speaker']}, turn {clip['turn']}, "
                                     f"{clip['end'] - clip['start']:.1f} s"})
    return kept


def traits(llm, clips: list[dict], speakers: dict, brief: str, song: bool) -> tuple[dict, object, bool]:
    """(answer, TextResult, text_only). One analyze_audio call with the clips; when no model takes audio, one text
    call on the transcript with every confidence capped at 0.5. NOT_CONNECTED of the text call is raised (the project
    waits for a connected model)."""
    ids = ', '.join(s['id'] for s in speakers['speakers'])
    base = (f'Brief: {brief or "(none)"}\nKind: {"song" if song else "speech"}\nSpeakers: {ids}\n\n'
            f"Transcript:\n{transcript_text(speakers['turns'])}")
    schema = llm_schema('voice_traits')
    if clips:
        attachments = tuple(Attachment('audio', 'audio/mpeg', c['path'].read_bytes(), c['name']) for c in clips)
        user = 'Clips:\n' + '\n'.join(c['name'] for c in clips) + '\n\n' + base
        try:
            answer, result = llm.call_json('analyze_audio', 'voice_traits', TRAITS_SYSTEM, user, schema, attachments)
            return answer, result, False
        except LlmError as exc:
            if not no_audio_model(exc):
                raise
    answer, result = llm.call_json('plan', 'voice_traits', TEXT_SYSTEM, base, schema)
    for item in answer.get('speakers', []):
        item['confidence'] = min(item.get('confidence', 0), TEXT_ONLY_CONFIDENCE)
    return answer, result, True


def listen_song_lines(llm, song: Path, line_list: list[dict], work_dir: Path, ffmpeg: str | None = None) -> dict | None:
    """The listening pass over the whole song (3-minute MP3 pieces) and the numbered lines:
    {lead_singers, lines: [{line, voice, singer_gender, confidence}]}. None when no model takes audio."""
    if not line_list:
        return None
    total = duration(song)
    pieces, start = [], 0.0
    while start < total - 0.05:
        length = min(LISTEN_PIECE, total - start)
        path = to_mp3(song, Path(work_dir) / f'song_{len(pieces) + 1}.mp3', start, length, ffmpeg=ffmpeg)
        pieces.append(Attachment('audio', 'audio/mpeg', path.read_bytes(),
                                 f'Part {len(pieces) + 1} = {_clock(start)} to {_clock(start + length)}'))
        start += length
    rows = [f"{n} {_clock(l['start'])}-{_clock(l['end'])}: {l['text']}" for n, l in enumerate(line_list, start=1)]
    user = 'Audio parts:\n' + '\n'.join(p.name for p in pieces) + '\n\nLines:\n' + '\n'.join(rows)
    try:
        answer, _ = llm.call_json('analyze_audio', 'song_lines', LISTEN_SYSTEM, user, llm_schema('song_lines'),
                                  tuple(pieces))
    except LlmError as exc:
        if no_audio_model(exc):
            return None
        raise
    return answer
