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


def _lab(frame):
    """Float Lab of a float RGB frame, with L on the 0..255 scale."""
    import cv2
    import numpy as np
    image = cv2.cvtColor(np.ascontiguousarray(frame, dtype=np.float32), cv2.COLOR_RGB2LAB)
    image[..., 0] *= 2.55
    return image


def look_of(frames):
    """(Lab mean, Lab spread) of a part ([N, H, W, 3] in 0..1), from every fourth frame."""
    import cv2
    import numpy as np
    pixels = np.stack([_lab(cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA))
                       for frame in frames[::4].clamp(0, 1).float().numpy()]).reshape(-1, 3)
    return pixels.mean(0), pixels.std(0)


def hold_look(made, first, start):
    """made (a part after the first) with its color and contrast eased back to the look of the video's first part
    (look_of): nothing up to frame start, the whole correction at its last frame, so the next part continues from
    frames at the first part's level.

    follow_look removes the step at a join, and each part still ends a little off where it started. Over the 33
    parts of a 4:17 video (2026-12-03) the color grew from part to part (mean chroma 15.0 to 31.5, lightness spread
    62 to 42), and by its second half the picture was posterized and the face no longer the reference's.
    Measured on 12 parts of 124 frames of one street scene (768x448, 2026-12-03), part 1 against part 12: without it
    the mean chroma went 16.7 to 20.0, the contrast 59 to 66 and the brightness 67 to 88; with the color and contrast
    held it was 17.4, 59 and 88; with the lightness level held too it was 16.3, 59 and 69, with no larger step at the
    joins. The likeness of the face fell in all three (SFace 0.43 in part 1, 0.2 to 0.4 later): that is not the look."""
    import cv2
    import numpy as np
    import torch
    from .long_faceswap import LookMatcher
    count = len(made)
    if count - start < 2:
        return made
    mean, spread = look_of(made[start:])
    scale = np.clip(first[1] / np.maximum(spread, 1e-3), *SCALE)
    shift = np.clip(first[0] - mean, -SHIFT, SHIFT)
    weights = np.clip((np.arange(count) - start) / (count - 1 - start), 0, 1)
    frames = made.clamp(0, 1).float().numpy()

    def held(index):
        weight = weights[index]
        if weight <= 0:
            return frames[index]
        image = _lab(frames[index])
        image += weight * ((image - mean) * scale + mean + shift - image)
        image[..., 0] = np.clip(image[..., 0], 0, 255) / 2.55
        return np.clip(cv2.cvtColor(image, cv2.COLOR_LAB2RGB), 0, 1)

    return torch.from_numpy(np.stack(LookMatcher._each(held, range(count)))).to(made.dtype)


def join(made, held):
    """(the frames of the join, made in the look of held): the join frames take the place of held in the video and
    move from held to the part's own version of those frames; the part's frames after them follow."""
    from .long_faceswap import seam_morph
    made = follow_look(made, held)
    return seam_morph(held, made[:len(held)].to(held.dtype)), made
