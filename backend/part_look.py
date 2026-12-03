"""The join of a made video's part to the part before it.

A part that continues the last frames of the part before (video_engine: continuity_guide) renders those frames
again, in its own version, and goes on from that version, not from the frames it was given. Measured on Character
reference, 2026-12-03 (two parts of 192 frames, raw frames kept): its own version of the 5 frames was 4.3 to 6.7
levels of 255 from them, with more contrast (69.4 to 71.2) and finer detail (4.3 to 4.9); the step from the last
given frame to the first new frame was 8.1 where a step inside a part was 3 to 5, and the step from its own fifth
frame to that first new frame was 5.1. Cutting from the given frames to the new ones is therefore a jump, and each
part started from a sharper, more contrasty picture than the one before (35 s in 3 parts: contrast 70.9, 73.3, 75.6).

The two versions of those frames show the same moments, so they are the measure and the join:
- follow_look brings the whole new part to the color, contrast and detail of the given frames, measured on the
  frames both have. The next part then starts from frames at this level.
- long_faceswap.seam_morph writes those frames as a move from the given version to the part's own.
With both, the largest step at the join of that test was 4.8.
"""
from __future__ import annotations

# Limits of one correction of contrast (a factor) and of level (Lab units).
SCALE = (0.85, 1.18)
SHIFT = 8.0


def follow_look(made, held):
    """made ([N, H, W, 3] in 0..1, a rendered part whose first len(held) frames are its own version of held) with
    its color, contrast and detail brought to those of held. Detail is turned down, never added."""
    import cv2
    import numpy as np
    import torch
    from .long_faceswap import LookMatcher
    count = min(len(held), len(made))
    if count < 1:
        return made

    def lab(frame):
        """Float Lab of a float RGB frame, with L on the 0..255 scale of the detail bands."""
        image = cv2.cvtColor(np.ascontiguousarray(frame, dtype=np.float32), cv2.COLOR_RGB2LAB)
        image[..., 0] *= 2.55
        return image

    def rgb(image):
        image = image.copy()
        image[..., 0] = np.clip(image[..., 0], 0, 255) / 2.55
        return np.clip(cv2.cvtColor(image, cv2.COLOR_LAB2RGB), 0, 1)

    def small(frames):
        return np.stack([lab(cv2.resize(f, (256, 144), interpolation=cv2.INTER_AREA)) for f in frames]).reshape(-1, 3)

    target, frames = held[:count].clamp(0, 1).float().numpy(), made.clamp(0, 1).float().numpy()
    wanted, current = small(target), small(frames[:count])
    mean = current.mean(0)
    scale = np.clip(wanted.std(0) / np.maximum(current.std(0), 1e-3), *SCALE)
    shift = np.clip(wanted.mean(0) - mean, -SHIFT, SHIFT)

    def colored(frame):
        return (lab(frame) - mean) * scale + mean + shift

    def pixels(images):
        return [(image * 255).round().astype(np.uint8) for image in images]

    # Detail bands measured after the color match, on the frames as they will be.
    gains = np.clip(LookMatcher._bands(pixels(target)) / np.maximum(LookMatcher._bands(pixels(rgb(colored(f)) for f in frames[:count])), 1e-3),
                    LookMatcher.MIN_GAIN, 1.0)
    gains = np.where(gains > 0.97, 1.0, gains)
    soften = bool((gains < 1.0).any())

    def matched(frame):
        image = colored(frame)
        if soften:
            bands, rest = LookMatcher._split(image[..., 0])
            image[..., 0] = rest + sum(g * b for g, b in zip(gains, bands))
        return rgb(image)

    return torch.from_numpy(np.stack(LookMatcher._each(matched, frames))).to(made.dtype)


def join(made, held):
    """(the frames of the join, made in the look of held): the join frames take the place of held in the video and
    move from held to the part's own version of those frames; the part's frames after them follow."""
    from .long_faceswap import seam_morph
    made = follow_look(made, held)
    return seam_morph(held, made[:len(held)].to(held.dtype)), made
