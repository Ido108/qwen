"""Create video (text or image to video) longer than one pass of its model.

A length up to the model's longest pass (MiniMax H3: 362 frames, 15.1 s) is one pass, untouched. A longer video is
made in parts: part 1 as asked (from the text, or from the first frame), and each later part as image to video from
the last frame the part before kept, so the picture continues. A last frame chosen by the user is the last frame of
the last part. Each part is written to the MP4 at once, so the length is limited by time, not by memory.
Each part makes its own sound; the sounds are joined in order.
"""
from __future__ import annotations

import math

FPS = 24


def frame_grid(item) -> tuple[int, int]:
    """(step, offset) of the frame counts a model renders: MiniMax H3 17n+5, LTX 2.5 8n+1."""
    from .models import is_ltx_video
    return (8, 1) if is_ltx_video(item) else (17, 5)


def longest_pass(item) -> int:
    from .models import is_ltx_video
    return int((item.get('generation_defaults') or {}).get('max_frames') or (361 if is_ltx_video(item) else 362))


def is_long_create(request, item) -> bool:
    return request.get('kind') == 'video' and request.get('workflow', 'create') == 'create' and int(request['frames']) > longest_pass(item)


def part_plan(total: int, maximum: int, step: int, offset: int, overlap: int = 1) -> list[tuple[int, int]]:
    """(frames to render, frames to keep) for each part. Parts after the first render the `overlap` frames they
    start from again and do not keep them (1: the start frame of image to video; 5: the clip a MiniMax H3 Ref2VA part
    continues from). The parts render the same length; the last part keeps every frame it renders (its last frame
    can be the user's last frame), and the earlier parts keep what is left, shared evenly."""
    if total <= maximum:
        return [(total, total)]
    count = math.ceil((total - overlap) / (maximum - overlap))
    render = offset + step * math.ceil((math.ceil((total - overlap) / count) + overlap - offset) / step)
    render = min(render, maximum - (maximum - offset) % step)
    left = total - (render - overlap)    # frames kept by the parts before the last
    # Every earlier part keeps all it can, less its even share of the frames that are over.
    most = [render if index == 0 else render - overlap for index in range(count - 1)]
    over = sum(most) - left
    if over < 0:
        raise ValueError('Choose a supported video duration.')
    plan = []
    for index, full in enumerate(most):
        less = over // (len(most) - index)
        plan.append((render, full - less))
        over -= less
    return plan + [(render, render - overlap)]


def create_long(request, prompt, images, update, make, destination, preview_directory=None):
    """Make every part with make(request, prompt, images, progress, preview_directory=...) and write one MP4.
    Returns (frame count, first frame, has audio, (width, height), audio sample rate)."""
    import time
    import torch
    from PIL import Image
    from .long_faceswap import Mp4PartWriter
    from .models import entry
    from .reference_shots import _fit_audio

    item = entry(request['model_id'])
    plan = part_plan(int(request['frames']), longest_pass(item), *frame_grid(item))
    writer = Mp4PartWriter(destination)
    first_frame, start, rate, sounds, done, durations = None, None, None, [], 0, []
    steps = int(request.get('steps') or 0)
    for index, (render, keep) in enumerate(plan):
        began = time.monotonic()
        last = index == len(plan) - 1
        part = {**request, 'frames': render}
        part_images = {}
        if index == 0:
            if 'first_frame' in images:
                part_images['first_frame'] = images['first_frame']
        else:
            part.update(mode='image')
            part_images['first_frame'] = start
        if last and 'last_frame' in images:
            part_images['last_frame'] = images['last_frame']
        guide = images.get('audio_guide')
        if guide is not None:
            # This part's piece of the user's soundtrack, from the frame the part starts at.
            rate = int(guide['sample_rate'])
            first = round(max(0, done - (1 if index else 0)) / FPS * rate)
            piece = guide['waveform'][..., first:first + round(render / FPS * rate)]
            if piece.shape[-1] > rate // 10:
                part_images['audio_guide'] = {'waveform': piece, 'sample_rate': rate}

        def relay(**values):
            values.update(part=index + 1, total_parts=len(plan))
            if 'preview_step' in values:
                values['preview_part'] = index + 1
            update(**values)

        update(part=index + 1, total_parts=len(plan), parts_phase='generate',
               part_start_seconds=round(done / FPS, 3), part_end_seconds=round((done + keep) / FPS, 3))
        frames, audio = make(part, prompt, part_images, relay, preview_directory=preview_directory)
        if len(frames) != render:
            raise RuntimeError(f'The decoder returned {len(frames)} frames; expected {render}.')
        skip = 1 if index else 0
        kept = frames[skip:skip + keep]
        if first_frame is None:
            first_frame = kept[0].clone()
        writer.add(kept)
        if audio is not None:
            rate = rate or int(audio['sample_rate'])
            piece = _fit_audio(audio, rate, round((skip + keep) / FPS * rate))
            sounds.append(piece[..., round(skip / FPS * rate):])
        elif rate:
            sounds.append(torch.zeros(1, 2, round(keep / FPS * rate)))
        start = Image.fromarray((kept[-1].numpy().clip(0, 1) * 255).round().astype('uint8'))
        done += keep
        del frames, kept, audio
        # part_seconds: the time of every part, for the time left of the whole video.
        durations.append(round(time.monotonic() - began, 1))
        update(parts_saved=index + 1, part_seconds=durations)
    sound = {'waveform': torch.cat(sounds, dim=-1), 'sample_rate': rate} if sounds and rate else None
    if images.get('audio_guide') is not None:
        sound = images['audio_guide']  # the user's file itself
    writer.finish(sound)
    return done, first_frame, sound is not None, writer.size, rate
