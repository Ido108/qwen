"""The keyframe technique (Options.technique 'keyframe'): the image model Ido chose draws the first frame of each part
from the part's prompt and its character pictures, and the video model starts from that frame (Create video, input
mode image) instead of getting the pictures itself. One frame per part: renders/keyframes.json keeps, per part, the
image job of the prompt it was drawn for, so a take whose prompt did not change reuses it."""
from __future__ import annotations
import re
import time
from pathlib import Path
from ..job_api import JobApiError
from . import files, lineup, pieces

REL = 'renders/keyframes.json'
POLL_SECONDS = 5
sleep = time.sleep          # tests replace it with the fake queue's tick
DONE = ('succeeded', 'failed', 'cancelled')
FRESH = ('qa', 'user')      # a take QA rejected or Ido asked again for gets a new frame too
NEGATIVE = 'text, letters, captions, watermark, logo, motion blur, blurry, split screen, collage, frame border'


class KeyframeFailed(RuntimeError):
    pass


def used(options) -> bool:
    return options.technique == 'keyframe'


def image_prompt(final_prompt: str) -> str:
    return (f'{final_prompt.strip()} This picture is the first frame of this shot: one sharp still moment at the '
            'start of the shot, in the same style, a single full frame. No text or letters anywhere.')


def video_prompt(final_prompt: str) -> str:
    """The composed prompt names the character pictures (@Image1, "number 2 in @Image1"); the video model gets the
    drawn frame instead, so those names point at the first frame."""
    text = re.sub(r'\bnumber \d+ in @Image\d+,?\s*', '', final_prompt)
    text = re.sub(r'\s*\(@Image\d+\)', '', text)
    text = re.sub(r'\bthe reference pictures?\b', 'the first frame', text, flags=re.I)
    text = re.sub(r'@Image\d+', 'the first frame', text)
    return re.sub(r'\(\s*', '(', text)


def _entries(p) -> dict:
    return files.read(p, REL, {}) or {}


def _save(p, index: int, entry: dict) -> None:
    with files.lock(p):
        data = _entries(p)
        data[str(index)] = entry
        files.write(p, REL, data)


def _submit(p, ctx, index: int, count: int) -> dict:
    options, script = files.options(p), files.script(p)
    part = next(x for x in script.parts if x.index == index)
    images, labels = [], []
    if part.engine == 'ref2va':
        reference = part.reference
        if not reference or not reference.files or not all(files.path(p, f).is_file() for f in reference.files):
            reference = lineup.part_reference(p, part, files.cast(p), options)
        images = [pieces.upload(p, ctx.jobs, files.path(p, f), Path(f).name, 'refs/uploads.json', 'image')['id']
                  for f in reference.files]
        labels = list(reference.image_labels)
    payload = {'model_id': options.image_model, 'prompt': image_prompt(part.final_prompt), 'images': images,
               'image_labels': labels, 'negative_prompt': NEGATIVE, 'custom_size': True,
               'width': options.width, 'height': options.height, 'randomize_seed': False,
               'seed': (files.seed_base(p) + index * 10 + count) % 2147483647}
    try:
        job_id = ctx.jobs.submit_image(payload)
    except JobApiError as error:
        raise KeyframeFailed(error.detail) from error
    entry = {'hash': part.final_prompt_hash, 'job_id': job_id, 'count': count, 'model': options.image_model}
    _save(p, index, entry)
    ctx.log({'event': 'keyframe_submitted', 'part': index, 'job_id': job_id})
    return entry


def _current(p, index: int, final_prompt_hash: str) -> dict | None:
    entry = _entries(p).get(str(index))
    return entry if entry and entry.get('hash') == final_prompt_hash and \
        entry.get('model') == files.options(p).image_model else None


def _status(ctx, job_id: str) -> dict:
    try:
        return ctx.jobs.job(job_id)
    except (KeyError, JobApiError) as error:
        if getattr(error, 'status', 404) != 404:
            raise
        return {'status': 'failed', 'message': 'This first frame is no longer saved.'}


def queue_all(p, ctx, indexes: list[int]) -> None:
    """Submit the frames of every part of the wave at once, so the image model draws them one after another before
    the video model loads; a part whose frame for this prompt exists or is on its way is skipped."""
    parts = {x.index: x for x in files.script(p).parts}
    for index in indexes:
        if ctx.cancelled():
            return
        if parts[index].first_frame:
            continue    # Ido's own picture: nothing to draw
        entry = _current(p, index, parts[index].final_prompt_hash)
        if entry and _status(ctx, entry['job_id'])['status'] not in ('failed', 'cancelled'):
            continue
        try:
            _submit(p, ctx, index, (entry or _entries(p).get(str(index)) or {}).get('count', 0) + 1)
        except KeyframeFailed:
            continue    # first_frame() asks again and reports it on the part


def first_frame(p, ctx, index: int, reason: str) -> str | None:
    """The first_frame value of a take ('job-<id>.png'), after its image job finished; None when the technique is
    not keyframe or the take is a filler (a place with no people, made from the text). KeyframeFailed when the
    image could not be made."""
    if not used(files.options(p)) or reason == 'filler':
        return None
    part = next(x for x in files.script(p).parts if x.index == index)
    entry = _current(p, index, part.final_prompt_hash)
    old = _entries(p).get(str(index)) or {}
    if entry is None or reason in FRESH or _status(ctx, entry['job_id'])['status'] in ('failed', 'cancelled'):
        entry = _submit(p, ctx, index, old.get('count', 0) + 1)
    while True:
        job = _status(ctx, entry['job_id'])
        if job['status'] in DONE:
            break
        if ctx.cancelled():
            raise InterruptedError('Stopped while the first frames are drawn.')
        sleep(POLL_SECONDS)
    if job['status'] != 'succeeded':
        raise KeyframeFailed(job.get('message') or job.get('error') or 'The first frame of this part could not be made.')
    return f'job-{entry["job_id"]}.png'
