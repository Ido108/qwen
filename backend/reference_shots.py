"""Face swap one shot at a time.

MiniMax H3 Ref2VA with the FaceSwap LoRA keeps a single continuous shot. Given a
multi-shot source it builds a new edit instead: shots in another order, cuts at
other times (measured 2026-10-30 on a six-shot clip, with both prompt forms).
Each shot is swapped on its own and the shots are joined in source order.
"""
from __future__ import annotations

FPS = 24


def shot_bounds(frames) -> list[tuple[int, int]]:
    """[start, end) frame ranges between hard cuts in [N, H, W, 3] frames.

    A cut is a frame whose change from the previous one is large and at least three
    times every change in the three frames before it, so fast motion is not a cut.
    After fast motion, a change 2.5 times the frames before it that is followed by a still picture (four times
    the next two changes) is a cut too: on 2026-12-02 a cut of 0.186 after motion of 0.068 was missed, the part
    was swapped as one shot, the model slowed the action around the cut and the part ended 13 frames behind the
    source, a jump at the seam to the next part.
    """
    import torch
    count = frames.shape[0]
    if count < 2:
        return [(0, count)]
    small = torch.nn.functional.interpolate(frames.permute(0, 3, 1, 2), size=(64, 36), mode='area')
    change = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3)).tolist()
    typical = sorted(change)[len(change) // 2]
    def cut(index, value):
        before = max(change[max(0, index - 3):index] + [typical])
        after = change[index + 1:index + 3]
        return value >= 0.1 and (value >= 3 * before or (value >= 2.5 * before and bool(after) and value >= 4 * max(after)))
    cuts = [index + 1 for index, value in enumerate(change) if cut(index, value)]
    edges = [0] + cuts + [count]
    return [(start, end) for start, end in zip(edges, edges[1:])]


def has_face(frames) -> bool:
    """True when the app's face detector finds a face in one of three frames of the shot."""
    import numpy as np
    from .reference_people import face_detector
    detector = face_detector()
    count = frames.shape[0]
    for index in sorted({0, count // 2, count - 1}):
        rgb = (frames[index].numpy() * 255).astype(np.uint8)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = detector.detect(bgr)
        if faces is not None and any(face[2] >= 16 and face[3] >= 16 for face in faces):
            return True
    return False


def grid_length(frames: int) -> int:
    """H3 renders 17k+5 frames; the smallest such length that holds the shot."""
    length = max(5, frames)
    while length % 17 != 5:
        length += 1
    return length


def nearest_grid(frames: int) -> int:
    """The 17k+5 length nearest to frames (at least 22): a shot is resampled to it, not padded."""
    up = grid_length(max(22, frames))
    down = up - 17
    return down if down >= 22 and frames - down < up - frames else up


def resample_frames(frames, length: int):
    """frames ([N, H, W, 3]) evenly resampled in time to length frames (nearest frame, no blending)."""
    import torch
    count = frames.shape[0]
    if count == length:
        return frames
    index = torch.round(torch.arange(length, dtype=torch.float64) * (count - 1) / max(1, length - 1)).long()
    return frames[index]


def resample_audio(audio, seconds: float):
    """audio stretched or squeezed in time to seconds (a resample; pitch moves by the same small ratio)."""
    import torch
    waveform, rate = audio['waveform'], audio['sample_rate']
    samples = max(1, round(seconds * rate))
    if waveform.shape[-1] in (0, samples):
        return audio
    shape = waveform.shape
    flat = waveform.reshape(1, -1, shape[-1]).float()
    stretched = torch.nn.functional.interpolate(flat, size=samples, mode='linear', align_corners=False)
    return {'waveform': stretched.reshape(*shape[:-1], samples).to(waveform.dtype), 'sample_rate': rate}


def _audio_slice(audio, start: int, end: int, length: int):
    import torch
    rate = audio['sample_rate']
    first, last, total = round(start / FPS * rate), round(end / FPS * rate), round(length / FPS * rate)
    waveform = audio['waveform'][..., first:last]
    waveform = torch.nn.functional.pad(waveform, (0, max(0, total - waveform.shape[-1])))
    return {'waveform': waveform, 'sample_rate': rate}


def _fit_audio(audio, rate: int, samples: int):
    import torch
    import torchaudio
    waveform = audio['waveform']
    if audio['sample_rate'] != rate:
        waveform = torchaudio.functional.resample(waveform, audio['sample_rate'], rate)
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    return torch.nn.functional.pad(waveform[..., :samples], (0, max(0, samples - waveform.shape[-1])))


def swap_by_shot(request, prompt, images, progress, generate, preview_directory=None):
    """Run generate() on each shot with a face; keep the other shots' source frames.

    Returns (frames, audio) for the whole selection, like one generate() call.
    """
    import torch
    source = images['source_video']
    shots = shot_bounds(source)
    plan = [(start, end, end - start >= 5 and has_face(source[start:end])) for start, end in shots]
    swapped = [shot for shot in plan if shot[2]]
    if len(shots) == 1 or not swapped:
        return generate(request, prompt, images, progress, preview_directory=preview_directory)
    steps = request['steps']
    progress(shots=[{'start': start, 'end': end, 'swap': swap} for start, end, swap in plan])
    clip_start = float(request.get('source_start_seconds') or 0)
    parts, sounds = [], []
    for start, end, swap in plan:
        if not swap:
            # Source frames keep their own size; the swapped shots come out at the output size.
            kept = torch.nn.functional.interpolate(source[start:end].permute(0, 3, 1, 2), size=(request['height'], request['width']),
                                                   mode='bicubic', antialias=True).clamp(0, 1).permute(0, 2, 3, 1)
            parts.append(kept)
            sounds.append(None)
            continue
        offset = swapped.index((start, end, swap)) * steps
        def relay(**values):
            if 'total_steps' in values:
                values['total_steps'] = steps * len(swapped)
            if values.get('stage') == 'generating':
                values['step'] = values.get('step', 0) + offset
            progress(**values)
        # The shot is resampled evenly to the nearest 17k+5 length and the result back to the shot's length. Padded
        # with its last frame repeated, the model spread the motion over the frozen end: a 125-frame walk padded to
        # 141 came out 9 to 13 frames behind its source in four runs (2026-12-02); shots padded by 5 or 6 frames kept
        # time. The FaceSwap author's preprocessor never pads either.
        length = nearest_grid(end - start)
        frames = resample_frames(source[start:end], length)
        shot_images = {**images, 'source_video': frames}
        if start > 0:
            # The last frames of the previous part belong to the first frames of the part only.
            shot_images.pop('continuity_guide', None)
        if images.get('source_audio') is not None:
            shot_images['source_audio'] = resample_audio(_audio_slice(images['source_audio'], start, end, end - start), length / FPS)
        shot_request = {**request, 'frames': length, 'source_start_seconds': clip_start + start / FPS,
                        'source_end_seconds': clip_start + end / FPS}
        progress(shot=swapped.index((start, end, swap)) + 1, total_shots=len(swapped))
        pixels, audio = generate(shot_request, prompt, shot_images, relay, preview_directory=preview_directory)
        parts.append(resample_frames(pixels[:length], end - start))
        sounds.append(resample_audio(audio, (end - start) / FPS) if audio is not None else None)
    frames = torch.cat(parts)
    made = [audio for audio in sounds if audio is not None]
    if not made:
        return frames, None
    rate = made[0]['sample_rate']
    pieces = []
    for (start, end, _), audio in zip(plan, sounds):
        samples = round((end - start) / FPS * rate)
        if audio is None:
            kept = images.get('source_audio')
            pieces.append(_fit_audio(_audio_slice(kept, start, end, end - start), rate, samples) if kept is not None
                          else torch.zeros(1, 2, samples))
        else:
            pieces.append(_fit_audio(audio, rate, samples))
    return frames, {'waveform': torch.cat(pieces, dim=-1), 'sample_rate': rate}
