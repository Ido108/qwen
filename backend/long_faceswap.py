"""Face swap of any length, one part at a time.

One MiniMax H3 pass costs more per frame the longer it is: attention grows with the square of the
length, and a long pass leaves no room for the weights on the GPU. Measured on 2026-11-14 on the
RTX 5090 (Turbo INT8, 1024x576), seconds per frame and step: 124 frames 0.079, 192 frames 0.102,
260 frames 0.127, 362 frames 0.173. With the fixed cost of a part, 124 frames is the cheapest per
second of video. Each part is read from the source, swapped (by shot, as before) and written to the
MP4 at once, so the length of a selection is limited by time and disk space, not by memory.

Parts are as long as the request's part_frames, set with the Part length slider: by default the model's longest
pass (MiniMax H3: 362 frames, 15 s), so a selection up to that length is one pass. Shorter parts are a choice.
What shorter parts gave on a source with cuts the detector did not find, measured 2026-11-19 with the same source, model (Full Q8, 25 steps) and seed, a
15 s clip from a phone with cuts that the cut detector does not find:
- 3 parts (job 04841a3d, 25 minutes): every moment of the result is the same moment of the source (0.08 s off).
- One pass (job b8a1d287, 33 minutes): the result follows the source for 2 s, then shows the source from 7.6 s on
  (5 s of the source are missing), and its last 4.5 s are not in the source at all. It also dropped the captions
  of the source. This is the new edit that the model builds from a source with several shots (reference_shots).
  In that pass no model weights were on the GPU (estimate 26.5 GB for the pass, 16.9 GB used).
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

FPS = 24
PART_FRAMES = 124
# Each part after the first starts this many frames early, anchored there to the last frames of the part before it
# (H3 anchors clips of 5, 22, 39... frames), so the background, clothing and light carry over. The two versions
# of those frames become the seam (seam_morph): each is moved toward the other along the motion between them and
# then mixed. A plain mix of two versions that differ showed two faces at once, and a cut showed a jump
# (2026-11-15, parts made without the anchor).
# Parts made without that anchor did not match: with a prompt that asks for
# a new background ("make the background nvidia office"), part 1 came out in an open office, part 2 in the source
# room and part 14 with a large logo (2026-11-15). The model makes its output sharper than its input (the face
# about 1.5 times its source), so a part that starts from the frames of the part before sharpens them again: a plain
# chain drifted part after part (brightness 64 to 70 over 15 parts; face sharpness against the source 1.47, 1.56,
# 2.00, 2.36 in parts 1 to 4). Each part is therefore matched to part 1 before the next part starts from it, the
# whole frame and the face area on its own (LookMatcher): every part then starts from frames at part 1's level.
OVERLAP_FRAMES = 5


# Parts 2 and later of a video with one input image get, next to that image, the frame of part 1 picked by
# best_reference_frame as a second picture, with this added to the prompt: the clothing and background part 1 made
# stay the same in every part, also when the prompt asks for a new background (2026-11-15: with "make the background
# nvidia office" the parts, made on their own, showed an open office, the source room and a large logo). The input
# image stays the first picture: with the frame of part 1 as the only picture and a sentence about the person and
# face, the swap went back to the source face in the middle of a part (the FaceSwap LoRA needs its face picture, and
# longer identity text in the prompt makes the swap fade, see reference_prompt). Those parts do not also start from
# the last frames of the part before.
FOLLOW_PROMPT = '\n\nThe clothing, background and lighting are exactly as in <Picture 2>.'
# A part is made one more time when it does not hold what part 1 set:
# - the face: in a checked frame the made face is the source face again (face_lost). The made face is compared with
#   the face in the same frame of the source, so a covered or turned face is not a lost face. A swap that went back
#   to the source face measured 0.88 to 0.96 to the source face and 0.02 to 0.10 to the input image; parts that
#   kept the swap measured at most 0.27 to the source face, and at most 0.51 in a video where objects cover half
#   the face. (2026-11-16: a check that compared the frames of a part with each other made part 1 of that video
#   four times.)
# - the scene: its still picture (scene_plate) differs from part 1's by more than SCENE_LIMIT beyond what the source
#   itself changed between the two parts (2026-11-15: the short last part of a video came out in a dark jacket where
#   parts 1 to 15 had a white T-shirt; made on their own, parts came out with other backgrounds).
# The second try starts from the last frames of the part before, which already has the face and the scene, next to
# the input image, with QUALITY_PROMPT added (one such start is a small step; only a chain of them lost quality).
# Part 1 has no part before it: its second try is the next seed. The better of the two tries is kept.
FACE_LOST = 0.7
SAME_PERSON = 0.363  # two faces this alike are one person (the SFace threshold, as reference_shots.SAME_PERSON)
SCENE_LIMIT = 3.0
# A part whose source still picture (scene_plate) is further than this from part 1's source is another scene (a cut
# to another place): it is not anchored to part 1 (no frame of part 1, no FOLLOW_PROMPT, no look or scene match to
# part 1). Measured 2026-12-02: parts of one continuous scene 1.6 to 7.0, parts after a cut to another place 13.3 and
# 20.3. The anchors were made on one-scene videos; on a balcony, street and store source, part 2 took part 1's light.
SOURCE_SCENE_LIMIT = 10.0
QUALITY_PROMPT = '\n\nHigh quality, sharp details.'
# The input image shown as a shot of its own counts as a lost face too: a made frame this like the input image is
# the image itself (2026-11-16: three videos ended with the input photo, frame by frame 0.91 to 0.96 like it; made
# faces measured 0.86 at most).
PHOTO_SHOWN = 0.89
# How many parts in a row start from the last frames of the part before; the part after them is made on its own
# again. Measured on 8 parts in a row (2026-11-16, one video, the same seed as its run with every part on its own):
# the step into each part was 0.7 to 1.4 times the normal step between two frames (1.7 to 2.9 on their own), the
# face detail of parts 2 to 8 was 5.35 to 7.28 (4.73 to 6.99 on their own, part 1: 6.41) with no fall along the
# row, and the likeness to the input image was the same. Longer rows are not measured. A whole video of such
# starts lost quality by its fifth part on 2026-11-15, before the input image and the frame of part 1 were the
# pictures of every part. The request field continue_run sets another number; 0 is no limit.
CONTINUE_RUN = 8


SEAM_SOURCE_GAP = 0.15


def closer_to_source(held, ahead, source):
    """'held' or 'ahead' when that version of the overlap frames follows the source clearly better than the other
    (mean correlation of small grey frames, at least SEAM_SOURCE_GAP apart), else None. On 2026-12-02 the previous
    part still showed the shot before a source cut in the overlap while the new part showed the right shot; the
    morph between them was a double image, a fade that is not in the source."""
    import torch
    import torch.nn.functional as F

    def small(frames):
        grey = frames[..., :3].float().mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
        grey = F.interpolate(grey, size=(64, 36), mode='area').flatten(1)
        grey = grey - grey.mean(dim=1, keepdim=True)
        norm = grey.norm(dim=1, keepdim=True)
        return torch.where(norm > 1e-3, grey / norm.clamp_min(1e-3), torch.zeros_like(grey))

    target = small(source)
    held_match = (small(held) * target).sum(dim=1).mean().item()
    ahead_match = (small(ahead) * target).sum(dim=1).mean().item()
    if ahead_match - held_match >= SEAM_SOURCE_GAP:
        return 'ahead'
    if held_match - ahead_match >= SEAM_SOURCE_GAP:
        return 'held'
    return None


def seam_morph(held, ahead):
    """The seam frames between two parts: held is the previous part's version of the overlap frames, ahead the new
    part's version of the same frames ([N, H, W, 3] in 0..1). Each output frame moves both versions toward each other
    along the motion measured between them (dense optical flow) and then mixes them, from held to ahead. A plain mix
    of two versions that differ showed two faces at once, and a cut showed a jump (2026-11-15). The mix keeps the
    detail of the two versions (_with_detail)."""
    import cv2
    import numpy as np
    import torch
    count, height, width = held.shape[0], held.shape[1], held.shape[2]
    first = (held.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    second = (ahead.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    flow_finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    out = np.empty_like(first)
    for index in range(count):
        weight = (index + 1) / (count + 1)
        gray_first, gray_second = cv2.cvtColor(first[index], cv2.COLOR_RGB2GRAY), cv2.cvtColor(second[index], cv2.COLOR_RGB2GRAY)
        # Where each point of the first version is in the second one: the mean of both directions, smoothed.
        flow = 0.5 * (flow_finder.calc(gray_first, gray_second, None) - flow_finder.calc(gray_second, gray_first, None))
        flow = cv2.GaussianBlur(flow, (0, 0), 3)
        moved_first = cv2.remap(first[index], xs - weight * flow[..., 0], ys - weight * flow[..., 1], cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
        moved_second = cv2.remap(second[index], xs + (1 - weight) * flow[..., 0], ys + (1 - weight) * flow[..., 1],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mixed = cv2.addWeighted(moved_first, 1 - weight, moved_second, weight, 0)
        out[index] = _with_detail(mixed, first[index], second[index], weight)
    return torch.from_numpy(out.astype(np.float32) / 255).to(held.dtype)


# The most a detail band of a mixed frame is raised to the level of the two versions it mixes.
MIX_DETAIL_GAIN = 1.6


def _with_detail(mixed, first, second, weight):
    """mixed (uint8 RGB): the mix of two versions of one frame, weight of it from second. Two versions differ in
    their fine texture, so their mix has less detail than either: 10 to 14 percent less in the middle of a join,
    seen as five soft frames (2026-11-16, 2026-12-03). Each detail band of the lightness (LookMatcher._split) is
    raised to the level the two versions have at this weight. Detail is never turned down here."""
    import cv2
    import numpy as np
    lab = lambda image: cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    mixed_lab = lab(mixed)
    bands, rest = LookMatcher._split(mixed_lab[..., 0])
    of_first, of_second = LookMatcher._split(lab(first)[..., 0])[0], LookMatcher._split(lab(second)[..., 0])[0]
    gains = [float(np.clip(((1 - weight) * float(a.std()) + weight * float(b.std())) / max(float(band.std()), 1e-3),
                           1.0, MIX_DETAIL_GAIN)) for a, b, band in zip(of_first, of_second, bands)]
    mixed_lab[..., 0] = np.clip(rest + sum(gain * band for gain, band in zip(gains, bands)), 0, 255)
    return cv2.cvtColor(mixed_lab.round().astype(np.uint8), cv2.COLOR_LAB2RGB)


def _face_embedder():
    """embed(bgr uint8 image) -> unit face embedding (SFace) of the largest face, or None without a face."""
    import cv2
    import numpy as np
    from .reference_people import ensure_recognizer, face_detector
    recognizer = cv2.FaceRecognizerSF.create(str(ensure_recognizer()), '')
    detector = face_detector()

    def embed(bgr):
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = detector.detect(bgr)
        if faces is None:
            return None
        face = max(faces, key=lambda item: item[2] * item[3])
        embedding = recognizer.feature(recognizer.alignCrop(bgr, face)).flatten().astype(np.float32)
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm else None

    return embed


def scene_plate(frames, count=12):
    """The still picture of a part: the median of count evenly spaced frames ([N, H, W, 3] in 0..1), small, in Lab.
    The median keeps what stays in place (background, clothing) and drops what moves."""
    import cv2
    import numpy as np
    picks = sorted({round(i * (frames.shape[0] - 1) / max(1, count - 1)) for i in range(count)})
    small = [cv2.cvtColor(cv2.resize((frames[i].clamp(0, 1).numpy() * 255).round().astype(np.uint8), (64, 36),
                                     interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32) for i in picks]
    return np.median(np.stack(small), axis=0)


# A part whose motion runs behind or ahead of its source by more than this many frames (median over its last frames,
# counted only where the match is clear) is made once more with another seed. The model slowed a walk in one run of a
# part and kept time in another (2026-12-02: 13 frames behind at the end of a 125-frame street shot).
TIMING_LIMIT = 4


def timing_lag(made, source, tail=24, window=20, margin=0.05):
    """Median frame lag of made against source over the last tail frames (negative: made is behind), from the
    frames where the best match within window is clearly better than the frame at the same time; 0 when fewer
    than half of them are clear."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    count = min(made.shape[0], source.shape[0])
    if count < tail:
        return 0

    def small(frames):
        grey = frames[:count, ..., :3].float().mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
        grey = F.interpolate(grey, size=(64, 36), mode='area').flatten(1)
        grey = grey - grey.mean(dim=1, keepdim=True)
        norm = grey.norm(dim=1, keepdim=True)
        # A flat frame (one color, black) has no picture to match: it counts as no match, not as noise.
        return torch.where(norm > 1e-3, grey / norm.clamp_min(1e-3), torch.zeros_like(grey)).numpy()

    similarity = small(made) @ small(source).T
    lags = []
    for index in range(count - tail, count):
        low, high = max(0, index - window), min(count, index + window + 1)
        best = low + int(np.argmax(similarity[index, low:high]))
        if similarity[index, best] - similarity[index, index] > margin:
            lags.append(best - index)
    return int(np.median(lags)) if len(lags) >= tail // 2 else 0


def face_lost(frames, source, reference, count=12):
    """True when, in one of count evenly spaced frames, the made face is the source face again: at least FACE_LOST
    like the face in the same frame of source, and more like it than like the face in reference (a PIL image).
    frames and source: [N, H, W, 3] in 0..1. False when a frame has no face to compare, and when the check itself
    fails: the check is an addition to the model's work and never stops a video."""
    try:
        import numpy as np
        embed = _face_embedder()

        def face(frame):
            pixels = (frame.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
            return embed(np.ascontiguousarray(pixels[..., ::-1]))

        target = embed(np.ascontiguousarray(np.asarray(reference.convert('RGB'))[..., ::-1]))
        if target is None:
            return False
        total = min(frames.shape[0], source.shape[0])
        for index in sorted({round(i * (total - 1) / max(1, count - 1)) for i in range(count)}):
            made = face(frames[index])
            if made is not None and float(np.dot(made, target)) >= PHOTO_SHOWN:
                return True
            original = face(source[index]) if made is not None else None
            if original is None:
                continue
            # A source that already shows the reference person (a video made from the same photo) has no other face
            # to come back to: there the made face is like the source face by design, and every part was made twice
            # (2026-12-03: source 0.56 to 0.69 like the photo).
            if float(np.dot(original, target)) > SAME_PERSON:
                continue
            alike = float(np.dot(made, original))
            if alike >= FACE_LOST and alike > float(np.dot(made, target)):
                return True
    except Exception:
        pass
    return False


def best_reference_frame(frames, reference):
    """The frame of frames ([N, H, W, 3] in 0..1) that moves least and whose face is most like the face in reference
    (a PIL image): among the stillest third of the frames, the one with the highest face likeness (SFace).
    Returns (PIL image, frame index, likeness), or None when no frame has the face. When reference has no face
    (the input image is an object), the stillest frame with likeness 0."""
    import cv2
    import numpy as np
    from PIL import Image
    embed = _face_embedder()
    target = embed(np.ascontiguousarray(np.asarray(reference.convert('RGB'))[..., ::-1]))
    pixels = (frames.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    gray = np.stack([cv2.cvtColor(cv2.resize(f, (256, 144), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                     for f in pixels]).astype(np.float32)
    motion = np.zeros(len(pixels), np.float32)
    if len(pixels) > 1:
        steps = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
        motion[:-1] += steps
        motion[1:] += steps
        motion[1:-1] /= 2
    if target is None:
        # The input image has no face (an object, a place): the frame that moves least.
        still = int(np.argmin(motion))
        return Image.fromarray(pixels[still]), still, 0.0
    best = None
    for index in sorted(np.argsort(motion, kind='stable')[:max(1, len(pixels) // 3)]):
        embedding = embed(np.ascontiguousarray(pixels[index][..., ::-1]))
        if embedding is not None:
            likeness = float(np.dot(embedding, target))
            if best is None or likeness > best[1]:
                best = (int(index), likeness)
    if best is None:
        return None
    return Image.fromarray(pixels[best[0]]), best[0], best[1]


class LookMatcher:
    """Keeps every part of a long video in the look of its first part.

    Part 1 sets the reference: its color statistics (Lab mean and spread) and the strength of its fine, medium and
    coarse detail (the spread of each band of the brightness), and those of its source. Each later part is mapped to
    part 1's statistics shifted by the change in its own source, so a real change of light in the source carries
    through while the drift a chain of parts adds does not. A detail band stronger than part 1's is turned down to
    it; detail is never added. The face area gets the same match on its own, frame by frame, under a soft oval mask.

    The model makes its output sharper and more contrasty than its input, so in a chain each part did that again to
    the part before (2026-11-15: the wall broke into blocks, the face turned orange and crunchy by part 15). Turning
    down only the finest detail (a blur) brought the measured sharpness back but left the stronger wrinkles and
    local contrast, which sit in the medium band; each band is therefore matched.
    """
    BAND_SIGMAS = (1.0, 2.5, 6.0)
    # A detail band is never turned down below half, and only when stronger than part 1's by more than 3%.
    MIN_GAIN = 0.5
    # Limits of the change a source can carry through to the targets, and of one face color correction.
    SOURCE_RATIO = (0.8, 1.25)
    FACE_SCALE = (0.7, 1.3)
    FACE_SHIFT = 15.0

    def __init__(self):
        self.reference = None
        self.face = None

    @staticmethod
    def _uint8(frames):
        return (frames.clamp(0, 1).numpy() * 255).round().astype('uint8')

    @staticmethod
    def _each(function, items):
        """function over items on 8 CPU threads, results in order: the GPU waits while a part is matched (one
        thread: 13 s of each 124-frame part)."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(function, items))

    @classmethod
    def _split(cls, lum):
        """Detail bands (fine to coarse) and the rest of a float brightness image."""
        import cv2
        blurred = [lum] + [cv2.GaussianBlur(lum, (0, 0), s) for s in cls.BAND_SIGMAS]
        return [blurred[i] - blurred[i + 1] for i in range(len(cls.BAND_SIGMAS))], blurred[-1]

    @classmethod
    def _bands(cls, images):
        """Mean spread of each detail band over uint8 RGB images (frames or face crops)."""
        import cv2
        import numpy as np
        values = []
        for image in images:
            bands, _ = cls._split(cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32))
            values.append([float(b.std()) for b in bands])
        return np.mean(values, 0) if values else None

    @classmethod
    def _gains(cls, current, reference, source, reference_source):
        """Gain of each detail band (MIN_GAIN to 1) that brings current to reference, shifted by the source change."""
        import numpy as np
        low, high = cls.SOURCE_RATIO
        change = np.clip(np.where(reference_source > 1e-3, source / np.maximum(reference_source, 1e-3), 1.0), low, high)
        gains = np.clip(reference * change / np.maximum(current, 1e-3), cls.MIN_GAIN, 1.0)
        return np.where(gains > 0.97, 1.0, gains)

    @classmethod
    def _apply_gains(cls, lab, gains):
        """lab (float Lab image) with its detail bands scaled by gains."""
        import numpy as np
        bands, rest = cls._split(lab[..., 0])
        lab = lab.copy()
        lab[..., 0] = np.clip(rest + sum(g * b for g, b in zip(gains, bands)), 0, 255)
        return lab

    @classmethod
    def look(cls, frames):
        """(Lab mean, Lab spread, detail bands) of [N, H, W, 3] frames in 0..1."""
        import cv2
        import numpy as np
        pixels = cls._uint8(frames)
        lab = np.stack([cv2.cvtColor(cv2.resize(f, (256, 144), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
                        for f in pixels[::4]]).astype(np.float32).reshape(-1, 3)
        return lab.mean(0), lab.std(0), cls._bands(pixels[::6])

    @staticmethod
    def _face_boxes(pixels, step=2):
        """(x, y, w, h) of the largest face in each frame of uint8 RGB pixels, or None; found every step frames."""
        import numpy as np
        from .reference_people import face_detector
        detector = face_detector()
        boxes, box = [], None
        for index, frame in enumerate(pixels):
            if index % step == 0:
                bgr = np.ascontiguousarray(frame[..., ::-1])
                detector.setInputSize((bgr.shape[1], bgr.shape[0]))
                _, faces = detector.detect(bgr)
                box = None
                if faces is not None:
                    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])[:4]
                    if w >= 24 and h >= 24:
                        box = (int(x), int(y), int(w), int(h))
            boxes.append(box)
        return boxes

    @staticmethod
    def _crop(frame, box):
        x, y, w, h = box
        return frame[max(0, y):max(0, y) + h, max(0, x):max(0, x) + w]

    @classmethod
    def face_look(cls, pixels, boxes):
        """(Lab mean, Lab spread, detail bands) of the face area over the frames, or None without a face."""
        import cv2
        import numpy as np
        crops = [cls._crop(f, b) for f, b in zip(pixels, boxes) if b is not None]
        crops = [c for c in crops if c.size][::3]
        if len(crops) < 2:
            return None
        lab = np.concatenate([cv2.cvtColor(cv2.resize(c, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).reshape(-1, 3)
                              for c in crops]).astype(np.float32)
        # Detail measured on crops of one size, so a face nearer the camera does not count as more detailed.
        return lab.mean(0), lab.std(0), cls._bands([cv2.resize(c, (160, 160), interpolation=cv2.INTER_AREA) for c in crops])

    @staticmethod
    def _mask(shape, box):
        """Soft oval over the face, hair and jaw: 1 inside, fading to 0."""
        import cv2
        import numpy as np
        x, y, w, h = box
        mask = np.zeros(shape[:2], np.float32)
        cv2.ellipse(mask, (int(x + w / 2), int(y + h * 0.42)), (int(w * 0.72), int(h * 0.88)), 0, 0, 360, 1.0, -1)
        return cv2.GaussianBlur(mask, (0, 0), max(2.0, w * 0.12))[..., None]

    def set_reference(self, frames, source):
        self.reference = (self.look(frames), self.look(source))
        pixels, source_pixels = self._uint8(frames), self._uint8(source)
        try:
            face, source_face = self.face_look(pixels, self._face_boxes(pixels)), self.face_look(source_pixels, self._face_boxes(source_pixels))
        except Exception:
            # The face match is an addition: without it the parts are matched as whole frames only.
            face = source_face = None
        self.face = (face, source_face) if face is not None and source_face is not None else None

    def _match_face(self, pixels, source):
        """pixels (uint8, already matched as a whole) with the face area matched to part 1's face, frame by frame."""
        import cv2
        import numpy as np
        (ref_mean, ref_spread, ref_bands), (src0_mean, src0_spread, src0_bands) = self.face
        boxes = self._face_boxes(pixels)
        look, source_look = self.face_look(pixels, boxes), self.face_look(source, self._face_boxes(source))
        if look is None or source_look is None:
            return pixels
        mean, spread, bands = look
        src_mean, src_spread, src_bands = source_look
        low, high = self.SOURCE_RATIO
        target_mean = ref_mean + np.clip(src_mean - src0_mean, -self.FACE_SHIFT, self.FACE_SHIFT)
        target_spread = ref_spread * np.clip(np.where(src0_spread > 1.0, src_spread / np.maximum(src0_spread, 1e-3), 1.0), low, high)
        scale = np.clip(target_spread / np.maximum(spread, 1e-3), *self.FACE_SCALE)
        shift = np.clip(target_mean - mean, -self.FACE_SHIFT, self.FACE_SHIFT)
        gains = self._gains(bands, ref_bands, src_bands, src0_bands)
        def matched(pair):
            frame, box = pair
            if box is None:
                return frame
            lab = (cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32) - mean) * scale + mean + shift
            if (gains < 1.0).any():
                lab = self._apply_gains(lab, gains)
            fixed = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
            mask = self._mask(frame.shape, box)
            return np.clip(frame * (1 - mask) + fixed * mask, 0, 255).round().astype(np.uint8)

        return np.stack(self._each(matched, zip(pixels, boxes)))

    def apply(self, frames, source):
        """frames matched to the reference look; the first call sets the reference and returns frames unchanged."""
        import cv2
        import numpy as np
        import torch
        if self.reference is None:
            self.set_reference(frames, source)
            return frames
        (ref_mean, ref_spread, ref_bands), (ref_src_mean, ref_src_spread, ref_src_bands) = self.reference
        mean, spread, _ = self.look(frames)
        src_mean, src_spread, src_bands = self.look(source)
        ratio = np.where(ref_src_spread > 1.0, src_spread / np.maximum(ref_src_spread, 1e-3), 1.0)
        target_mean, target_spread = ref_mean + (src_mean - ref_src_mean), ref_spread * ratio
        scale = target_spread / np.maximum(spread, 1e-3)
        pixels = self._uint8(frames)
        labs = self._each(lambda frame: (cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32) - mean) * scale + target_mean, pixels)
        # Detail bands measured after the color match, on the frames as they will be.
        colored = np.stack(self._each(lambda lab: cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB), labs))
        gains = self._gains(self._bands(colored[::6]), ref_bands, src_bands, ref_src_bands)
        if (gains < 1.0).any():
            matched = np.stack(self._each(lambda lab: cv2.cvtColor(np.clip(self._apply_gains(lab, gains), 0, 255).astype(np.uint8),
                                                                   cv2.COLOR_LAB2RGB), labs))
        else:
            matched = colored
        if self.face is not None:
            try:
                matched = self._match_face(matched, self._uint8(source))
            except Exception:
                pass
        return torch.from_numpy(matched.astype(np.float32) / 255)


# A shorter last part joins the part before it: one longer pass (at most 192 frames, still mostly on the GPU)
# costs less than a part of its own, which pays the whole fixed cost of a part (about 65 s on the RTX 5090).
MIN_LAST_PART = 60


MAX_PASS_FRAMES = 362


def part_frames(request) -> int:
    """Frames per part: the request's choice, or PART_FRAMES for a job made before the choice existed."""
    return int(request.get('part_frames') or PART_FRAMES)


def part_plan(total_frames: int, part: int = PART_FRAMES, maximum: int = MAX_PASS_FRAMES) -> list[tuple[int, int]]:
    """[start, end) frame ranges of the parts, in order. Every part is one pass of `part` frames: the first part
    `part` frames, each later part part - 5 frames plus the 5 overlap frames. Only the last part is shorter; a last
    part under MIN_LAST_PART frames joins the part before it instead of paying a whole pass, when the joined part
    still fits in one pass of the model."""
    from .reference_shots import grid_length
    if total_frames < 1:
        raise ValueError('Select a longer video segment.')
    edges = [0, min(total_frames, part)]
    while edges[-1] < total_frames:
        edges.append(min(total_frames, edges[-1] + part - OVERLAP_FRAMES))
    if (len(edges) > 2 and edges[-1] - edges[-2] < MIN_LAST_PART
            and grid_length(edges[-1] - edges[-3] + (OVERLAP_FRAMES if len(edges) > 3 else 0)) <= maximum):
        edges.pop(-2)
    return list(zip(edges, edges[1:]))


# A planned border between parts moves onto a source cut within this many frames of it: the part ends at the cut and
# the next part starts there with no overlap, since a cut is a hard change in the source anyway. A border inside a
# shot is a morphed seam, and the few frames of a shot left at the end of a part were made as a shot of under 1 s
# (2026-12-02: a 22-frame shot at the end of part 1 came out up to 23 frames off the source).
CUT_SNAP = 48


def cut_plan(total_frames: int, part: int, cuts, maximum: int = MAX_PASS_FRAMES) -> list[tuple[int, int]]:
    """part_plan with its borders on the source cuts near them. A part that starts at a cut has no overlap frames."""
    from .reference_shots import grid_length
    if total_frames < 1:
        raise ValueError('Select a longer video segment.')
    cuts = sorted(set(cuts))
    edges = [0]
    while edges[-1] < total_frames:
        start = edges[-1]
        lead = 0 if start == 0 or start in cuts else OVERLAP_FRAMES
        end = min(total_frames, start + part - lead)
        if end < total_frames:
            near = [cut for cut in cuts if abs(cut - end) <= CUT_SNAP and cut > start + MIN_LAST_PART // 2
                    and grid_length(cut - start + lead) <= maximum]
            if near:
                end = min(near, key=lambda cut: abs(cut - end))
        edges.append(end)
    if len(edges) > 2 and edges[-1] - edges[-2] < MIN_LAST_PART:
        lead = 0 if edges[-3] == 0 or edges[-3] in cuts else OVERLAP_FRAMES
        if grid_length(edges[-1] - edges[-3] + lead) <= maximum:
            edges.pop(-2)
    return list(zip(edges, edges[1:]))


def source_cuts(path, clip_start: float, total_frames: int) -> list[int]:
    """Frame indexes (from the clip start, at FPS) where the source cuts to another shot, from 64 px frames; an empty
    list when the file cannot be read this way (the plan then ignores cuts; reading the parts reports the error)."""
    import av
    import numpy as np
    import torch
    from .reference_media import frame_clock, slots_filled
    from .reference_shots import shot_bounds
    try:
        small = []
        with av.open(str(path)) as media:
            stream = media.streams.video[0]
            rate, origin = frame_clock(stream)
            for frame in media.decode(stream):
                if frame.time is None:
                    continue
                # The slot rule of read_frames, so a cut index is the frame a part reads at that index. With its own
                # rule (the frame nearest to the index, the stream's start time not taken off) a cut of a 25 fps
                # source was planned one frame late at 4 of 7 borders: the part before ended with one frame of
                # the next shot, left as the source or made as a shot of its own (2026-12-03).
                filled = min(slots_filled(frame.time - origin, rate, clip_start, 1 / FPS), total_frames)
                if filled <= len(small):
                    continue
                picture = np.asarray(frame.to_image().resize((36, 64)), dtype=np.float32) / 255
                while len(small) < filled:
                    small.append(picture)
                if len(small) >= total_frames:
                    break
        if len(small) < 2:
            return []
        return [start for start, _ in shot_bounds(torch.from_numpy(np.stack(small)))][1:]
    except (OSError, ValueError, IndexError, av.error.FFmpegError):
        return []


# Video to video workflows that run in parts. Camera view builds the camera guide of each part from that part of
# the source; with its own guide video or with Replace subjects first (two passes) it keeps one pass.
PART_WORKFLOWS = ('faceswap', 'reference', 'crossview')


def runs_in_parts(request) -> bool:
    """The workflow, without its length: can this request run in parts?"""
    if request.get('kind') != 'reference-video' or request.get('workflow') not in PART_WORKFLOWS:
        return False
    return request['workflow'] != 'crossview' or not (request.get('warp_video') or request.get('replace_subjects_first'))


def plan_with_parts(total_frames: int, parts: int, part: int = PART_FRAMES) -> list[tuple[int, int]]:
    """The plan a finished job used: the current rule, or the earlier one (a last part under 17 frames joined)."""
    plan = part_plan(total_frames, part)
    if len(plan) == parts:
        return plan
    edges = [0, min(total_frames, part)]
    while edges[-1] < total_frames:
        edges.append(min(total_frames, edges[-1] + part - OVERLAP_FRAMES))
    if len(edges) > 2 and edges[-1] - edges[-2] < 17:
        edges.pop(-2)
    plan = list(zip(edges, edges[1:]))
    if len(plan) != parts:
        raise ValueError('The parts of the original video could not be matched. Run the whole video again.')
    return plan


def is_long_faceswap(request) -> bool:
    return runs_in_parts(request) and int(request['frames']) > part_frames(request)


class Mp4PartWriter:
    """An H.264 video written frame by frame; the audio is added in one pass at the end."""

    def __init__(self, path: Path, fps: int = FPS):
        import av
        self.path = Path(path)
        self.video_path = self.path.with_name(self.path.stem + '.video.mp4')
        self.fps = fps
        self.output = av.open(str(self.video_path), 'w')
        self.stream = None
        self.frames = 0
        self.size = None

    def add(self, frames):
        import av
        import numpy as np
        for pixels in frames:
            array = pixels.numpy()
            if not np.isfinite(array).all():
                raise RuntimeError('The model returned invalid video pixels. Retry the video.')
            if self.stream is None:
                height, width = array.shape[:2]
                self.size = (width, height)
                self.stream = self.output.add_stream('libx264', rate=self.fps)
                self.stream.width, self.stream.height = width, height
                self.stream.pix_fmt = 'yuv420p'
                self.stream.options = {'crf': '18', 'preset': 'medium'}
            frame = av.VideoFrame.from_ndarray((array.clip(0, 1) * 255).round().astype(np.uint8), format='rgb24')
            frame.pts, frame.time_base = self.frames, Fraction(1, self.fps)
            for packet in self.stream.encode(frame):
                self.output.mux(packet)
            self.frames += 1

    def finish(self, audio=None):
        """Close the video and write the final MP4 with the audio, if any."""
        import av
        import numpy as np
        if self.stream is None:
            self.output.close()
            raise RuntimeError('The model returned no video frames.')
        for packet in self.stream.encode():
            self.output.mux(packet)
        self.output.close()
        with av.open(str(self.video_path)) as source, av.open(str(self.path), 'w', options={'movflags': '+faststart'}) as output:
            video_in = source.streams.video[0]
            video_out = output.add_stream_from_template(video_in)
            audio_stream = None
            if audio:
                waveform = audio['waveform'][0].numpy()
                if not np.isfinite(waveform).all():
                    raise RuntimeError('The model returned invalid audio samples. Retry the video.')
                rate = int(audio['sample_rate'])
                target = round(self.frames / self.fps * rate)
                waveform = np.pad(waveform[:, :target], ((0, 0), (0, max(0, target - waveform.shape[1]))))
                layout = 'stereo' if waveform.shape[0] == 2 else 'mono'
                audio_stream = output.add_stream('aac', rate=rate)
                audio_stream.layout = layout
                audio_stream.bit_rate = 192000
            for packet in source.demux(video_in):
                if packet.dts is None:
                    continue
                packet.stream = video_out
                output.mux(packet)
            if audio_stream:
                for offset in range(0, waveform.shape[1], 1024):
                    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(waveform[:, offset:offset + 1024]), format='fltp', layout=layout)
                    frame.sample_rate = rate
                    frame.pts, frame.time_base = offset, Fraction(1, rate)
                    for packet in audio_stream.encode(frame):
                        output.mux(packet)
                for packet in audio_stream.encode():
                    output.mux(packet)
        self.video_path.unlink(missing_ok=True)


def swap_long(request, prompt, references, source_path, update, generate, destination, preview_directory=None, encoder=None):
    """Swap the whole selection part by part and write it to destination.

    references: the reference images (ref_image_n). encoder: a video_engine.ReferenceEncoder; with it every part is
    encoded first (one load of each encoder for the whole video) and then generated from its ready conditioning.
    Returns (frames written, first frame, has audio, size, sample rate).
    """
    import time
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from .reference_media import read_frames, read_audio
    from .reference_shots import grid_length, swap_by_shot, _fit_audio

    clip_start = float(request.get('source_start_seconds') or 0)
    total = int(request['frames'])
    # The cuts and the chosen people are found in the whole selection before the first part is read.
    update(stage='decoding_source', message='Reading the source video…')
    # Parts end on source cuts near their planned borders (cut_plan); a repair keeps its original parts below.
    cuts = set(source_cuts(source_path, clip_start, total))
    plan = cut_plan(total, part_frames(request), cuts)
    first_new, kept_frames, kept_audio = 0, None, None
    if request.get('repair_from_part'):
        # A repair: the parts before repair_from_part are taken from the original video as they are, the others are
        # made again with the original settings, on the original part boundaries.
        plan, first_new, kept_frames, kept_audio = _original_parts(request, total)
        # The original video can have a border one frame after its cut (its plan counted the cuts of a source that
        # is not 24 fps up to one frame late, until 2026-12-03). Such a border stays a border on a cut: the part
        # starts there with no overlap, as it was made.
        cuts |= {start for start, _ in plan if start - 1 in cuts}
    # Sent once the plan is final, so a part that has not started is shown with its real borders.
    update(part_ranges=[[round(start / FPS, 3), round(end / FPS, 3)] for start, end in plan])
    writer = Mp4PartWriter(destination)
    # Every finished part is also saved as a playable MP4 with its sound and a poster, next to the whole video:
    # a stopped run keeps its work, and each part can be watched on its own.
    parts_folder = Path(destination).with_name(Path(destination).stem + ' parts')
    parts_folder.mkdir(parents=True, exist_ok=True)
    sounds, first_frame, rate, held, tail, durations, saved_parts = [], None, None, None, None, [], []
    looks = LookMatcher()
    # The people chosen for replacement: parts and shots without them keep the source (reference_shots.chosen_faces).
    from .reference_shots import chosen_faces
    chosen = chosen_faces(request, source_path) if request['workflow'] == 'faceswap' else []
    from .reference_shots import frames_with_person
    seen = frames_with_person(source_path, clip_start, total, chosen) if chosen else None
    want_audio = request['source_audio'] or request['output_audio'] == 'source'
    # long_parts. By default, with one input image, parts 2 and later take their input image from part 1
    # (best_reference_frame, 'follow'): the background and clothing part 1 made stay in every part. Parts made only
    # from the input images and the source ('independent', also the default with more input images) kept the quality
    # but not always the background: one video came out the same in all 16 parts, another with a different
    # background in each of its first 3 parts, from the same prompt and settings. 'chain': each part starts from the
    # last frames of the part before; every chain lost quality (a copy of a copy).
    # 'continue' (the default with one input image): as 'follow', and a part also starts from the last frames of
    # the part before, so the join is the same frames and not two versions of them (2026-11-16, two videos: the
    # step into a part made on its own was 1.3 to 4.6 times the normal step between two frames, the face changed
    # over the 5 seam frames; into a part that started from the frames before it the step was 1.2 times). The input
    # image and the frame of part 1 stay its pictures and QUALITY_PROMPT is added. Only CONTINUE_RUN parts in a row
    # start that way. A part that loses the face or the scene is made again on its own.
    mode = request.get('long_parts')
    follow = (mode in (None, 'follow', 'continue') and request['workflow'] != 'crossview'
              and len(request.get('reference_images') or []) == 1 and len(plan) > 1)
    continued = mode in (None, 'continue') and follow
    # Replace subjects with several input images: a part that starts inside a shot starts from the last frames of
    # the part before as well. Made on its own, such a part came out in the clothing of the input image where the
    # parts around it kept the source clothing: a jump at 15.08 s and back at 20.04 s of one video (2026-12-10).
    # Parts that start at a cut have no such frames, so rows stay short.
    joined = (mode in (None, 'continue') and request['workflow'] == 'faceswap'
              and len(request.get('reference_images') or []) > 1 and len(plan) > 1)
    run_limit = int(request.get('continue_run', CONTINUE_RUN))
    # Parts made since the last part that was made on its own, that part included.
    in_a_row = 0
    independent = mode != 'chain'
    # Parts that start from the frames of the part before get QUALITY_PROMPT, also when no frame of part 1 is picked
    # (follow_part_1 sets the prompt when one is).
    current = {'references': references, 'prompt': prompt + (QUALITY_PROMPT if continued else '')}
    base = {'references': references, 'prompt': prompt}
    first_plate, same_scene = {}, {}

    def anchor(index, frames):
        """What a later part follows: current in part 1's scene, else the input images and prompt alone."""
        import numpy as np
        if index <= first_made:
            return base
        if index not in same_scene:
            # Another scene needs a cut in the source on the way to this part or inside it. One shot that changes
            # slowly (a zoom from a full figure to a close-up measured over the limit, 2026-12-03) is one scene: its
            # parts were made on their own, without the frames of the part before, and each join showed a jump.
            cut_between = any(plan[first_made][0] < cut < plan[index][1] for cut in cuts)
            same_scene[index] = (not first_plate or frames is None or not cut_between
                                 or float(np.abs(scene_plate(frames) - first_plate['plate']).mean()) <= SOURCE_SCENE_LIMIT)
            if not same_scene[index]:
                update(other_scene_parts=sorted(i + 1 for i, same in same_scene.items() if not same))
        return current if same_scene[index] else base
    # The face and the scene of every part are checked when the video has one input image.
    guard = (request['workflow'] != 'crossview' and len(request.get('reference_images') or []) == 1
             and references.get('ref_image_1') is not None)
    retries = 0
    # The still pictures of part 1 and of its source (scene_plate).
    scene = {}

    def scene_change(made, source_frames):
        """How far this part's still picture is from part 1's, beyond the change in the source itself."""
        import numpy as np
        return float(np.abs(scene_plate(made) - scene['made']).mean() - np.abs(scene_plate(source_frames) - scene['source']).mean())

    def follow_part_1(frames):
        """Parts 2 and later: part 1's stillest frame most like the input image becomes their second picture."""
        if not follow or references.get('ref_image_1') is None:
            return
        try:
            chosen = best_reference_frame(frames, references['ref_image_1'])
        except Exception:
            # Without the frame the later parts keep the input image alone; the video is still made.
            chosen = None
        if chosen is None:
            return
        image, frame, likeness = chosen
        if preview_directory is not None:
            image.save(Path(preview_directory) / 'reference-from-part-1.png')
        current.update(references={**references, 'ref_image_2': image}, frame=frame,
                       prompt=prompt + FOLLOW_PROMPT + (QUALITY_PROMPT if continued else ''))
        update(reference_frame=frame, reference_likeness=round(likeness, 3))

    def bounds(index):
        start, end = plan[index]
        # Every part after the first starts OVERLAP_FRAMES early: those frames become the seam with the previous part.
        # A part that starts at a source cut needs no seam.
        lead = OVERLAP_FRAMES if index and start not in cuts else 0
        length = grid_length(end - start + lead)
        part_start = clip_start + (start - lead) / FPS
        return lead, length, part_start, part_start + length / FPS

    custom_sound = None
    if request.get('audio_guide'):
        from .common import resolve_audio
        custom_sound = resolve_audio(request['audio_guide'])

    def read_sound(seconds, start_seconds, end_seconds):
        """The sound of a stretch of the clip: the source's, or the user's own file counted from the clip start."""
        if custom_sound is not None:
            return read_audio(custom_sound, seconds, start_seconds=start_seconds - clip_start, end_seconds=end_seconds - clip_start)
        return read_audio(source_path, seconds, start_seconds=start_seconds, end_seconds=end_seconds)

    def read_part(index):
        _, length, part_start, part_end = bounds(index)
        frames = read_frames(source_path, length, start_seconds=part_start, end_seconds=part_end)
        audio = read_sound(length / FPS, start_seconds=part_start, end_seconds=part_end) if want_audio else None
        return frames, audio

    def source_parts(wanted=None):
        """Each part's source frames and sound, in order (all parts, or the wanted ones); the next part is read on
        the CPU while the GPU works. A part kept from the original video (a repair) needs no source and gives
        (None, None)."""
        reader = ThreadPoolExecutor(max_workers=1)
        wanted = list(range(len(plan))) if wanted is None else list(wanted)
        indices = [index for index in wanted if index >= first_new]
        pending = reader.submit(read_part, indices[0]) if indices else None
        try:
            for index in wanted:
                if index < first_new:
                    yield index, (None, None)
                    continue
                result = pending.result()
                position = indices.index(index) + 1
                if position < len(indices):
                    pending = reader.submit(read_part, indices[position])
                yield index, result
        finally:
            reader.shutdown(cancel_futures=True)

    def part_images(index, frames, source_audio):
        images = {**anchor(index, frames)['references'], 'source_video': frames}
        if request['source_audio'] and source_audio is not None:
            images['source_audio'] = source_audio
            if custom_sound is not None:
                images['audio_guide'] = source_audio
        if chosen:
            images['chosen_faces'] = chosen
        return images

    measured = {}

    def part_request(index):
        lead, length, part_start, part_end = bounds(index)
        # used_frames: where the part's own frames end. The read goes on to a 17k+5 length, up to 16 frames past the
        # part's end; a shot that starts there is not made (reference_shots.swap_by_shot).
        part = {**request, 'frames': length, 'source_start_seconds': part_start, 'source_end_seconds': part_end,
                'used_frames': lead + plan[index][1] - plan[index][0],
                # The prompt of every part names the people by their times from the start of the selection.
                'prompt_start_seconds': clip_start}
        if index and 'frame' in current and same_scene.get(index, True):
            # The frame of part 1 is the second picture of the later parts.
            part['reference_images'] = [*request['reference_images'], 'frame-of-part-1']
        if measured:
            # The working memory the part before used, scaled to this part's length, with 2 GB of margin.
            part['working_memory_gb'] = round(measured['gb'] * max(1.0, length / measured['frames']) + 2.0, 2)
        return part

    # Replace subjects and Reference-guided run shot by shot (reference_shots): a part sent whole with its cuts drifted
    # (Reference-guided, 2026-12-02: part 3 ended 30 frames behind the source).
    by_shot = swap_by_shot if request['workflow'] in ('faceswap', 'reference') else (
        lambda shot_request, shot_prompt, shot_images, progress, make, preview_directory=None:
        make(shot_request, shot_prompt, shot_images, progress, preview_directory=preview_directory))
    def prepare_parts(wanted, extra=''):
        """Passes 1 and 2 for the wanted parts: their references through the VAE, then their prompts (with extra
        added) through the text encoder (video_engine.ReferenceEncoder). swap_by_shot runs as in pass 3, so each shot
        gets its own entry."""
        units = []
        for index, (frames, source_audio) in source_parts(wanted):
            if index < first_new:
                continue
            # part: the stage times of a preparation are kept under the part that is prepared (worker.update).
            update(parts_phase='prepare', preparing_part=index + 1, part=index + 1, total_parts=len(plan), stage='preparing_parts',
                   message=f'Preparing part {index + 1} of {len(plan)}: reading and encoding the source video…')

            def prepare(shot_request, shot_prompt, shot_images, progress, preview_directory=None):
                units.append({**encoder.prepare(shot_request, shot_prompt, shot_images), 'part': index + 1, 'parts': len(plan)})
                return torch.zeros(shot_request['frames'], shot_request['height'], shot_request['width'], 3), None

            def relay_prepare(**values):
                values.update(parts_phase='prepare', preparing_part=index + 1, part=index + 1, total_parts=len(plan))
                values.pop('step', None)
                update(**values)

            if index == first_made and not first_plate:
                # anchor() compares every later part with this picture, also the parts prepared in this same call.
                first_plate['plate'] = scene_plate(frames)
            followed = anchor(index, frames)
            by_shot(part_request(index), (followed['prompt'] if index else prompt) + extra,
                    part_images(index, frames, source_audio), relay_prepare, prepare)
            del frames, source_audio
        update(parts_phase='prepare', preparing_part=wanted[-1] + 1, total_parts=len(plan))
        return iter(zip(units, encoder.encode_all(units)))

    def present(index):
        """A chosen person is in this part (its overlap frames included); True when nobody is chosen."""
        if seen is None:
            return True
        start, end = plan[index]
        return any(start - bounds(index)[0] <= frame < end for frame in seen)

    new_parts = [index for index in range(first_new, len(plan)) if present(index)]
    # The other parts are kept (the source, or the original video of a repair) and take about a second each.
    update(parts_to_generate=[index + 1 for index in new_parts])
    # The part the later parts follow (its look, scene and picked frame): part 1, or the first part with a chosen
    # person when the parts before it are left as the source.
    first_made = 0 if first_new or not new_parts else new_parts[0]
    if first_new:
        # A repair keeps part 1, so the new parts follow the kept part 1.
        follow_part_1(kept_frames[plan[0][0]:plan[0][1]].float() / 255)
        # The kept part 1 is not read as a part to make, so its source picture (scene_plate) is read here: without
        # it every part made again counted as part 1's scene.
        _, length, part_start, part_end = bounds(0)
        first_plate['plate'] = scene_plate(read_frames(source_path, length, start_seconds=part_start, end_seconds=part_end))
    # Without a kept part 1, the later parts are prepared once part 1 is made (their input image comes from it), so
    # part 1 is prepared alone and starts first. (Until 2026-11-16 all parts were also prepared before part 1 and
    # that work was thrown away: 186 s of a 17-part video, before its first step. Prepared alone, the same seed can
    # give another part 1 than a run that prepared all parts first.)
    split = follow and not first_new
    ready = None
    if encoder is not None and new_parts:
        ready = prepare_parts(new_parts[:1] if split else new_parts)

    # The prepared conditioning a part used, kept so the part can be made again from it with another seed.
    used, replay = [], []

    def run(shot_request, shot_prompt, shot_images, progress, preview_directory=None):
        if ready is not None:
            unit, positive = replay.pop(0) if replay else next(ready)
            used.append((unit, positive))
            if unit['frames'] != shot_request['frames']:
                raise RuntimeError('The prepared parts do not match the video. Retry the video.')
            shot_images = {**shot_images, 'precomputed_positive': positive}
        return generate(shot_request, shot_prompt, shot_images, progress, preview_directory=preview_directory)

    for index, (frames, source_audio) in source_parts():
        start, end = plan[index]
        began = time.monotonic()
        keep = end - start
        lead, length, part_start, part_end = bounds(index)
        # The source of the part is read by now (source_parts). A part kept from the original video is only saved.
        update(part=index + 1, total_parts=len(plan), stage='saving_part' if index < first_new else 'decoding_source',
               parts_phase='generate', shot=0, total_shots=0, shots=[],
               part_start_seconds=round(clip_start + start / FPS, 3), part_end_seconds=round(clip_start + end / FPS, 3),
               message=f"{'Saving' if index < first_new else 'Starting'} part {index + 1} of {len(plan)}…")
        if index < first_new:
            # Kept from the original video, frames and sound as they are.
            pixels = kept_frames[start:end].float() / 255
            if index == 0:
                # The kept part 1 sets the look the new parts are matched to, and what the new parts must hold.
                first_source = read_part(0)[0]
                looks.set_reference(pixels, first_source)
                if guard:
                    scene.update(made=scene_plate(pixels), source=scene_plate(first_source[:pixels.shape[0]]))
                del first_source
            if first_frame is None:
                first_frame = pixels[0].clone()
            if held is not None:
                writer.add(held)
            hold = 0 if keep <= OVERLAP_FRAMES or index == len(plan) - 1 or not bounds(index + 1)[0] else OVERLAP_FRAMES
            writer.add(pixels[:keep - hold])
            held = pixels[keep - hold:].clone() if hold else None
            tail = pixels[-OVERLAP_FRAMES:].clone() if keep >= OVERLAP_FRAMES else None
            audio = None
            if request['output_audio'] == 'source':
                audio = read_sound(keep / FPS, start_seconds=clip_start + start / FPS, end_seconds=clip_start + end / FPS)
            elif request['output_audio'] != 'mute' and kept_audio is not None:
                kept_rate = int(kept_audio['sample_rate'])
                audio = {'waveform': kept_audio['waveform'][..., round(start / FPS * kept_rate):round(end / FPS * kept_rate)],
                         'sample_rate': kept_rate}
            if audio is not None:
                rate = rate or int(audio['sample_rate'])
                sounds.append((keep, _fit_audio(audio, rate, round(keep / FPS * rate))))
            else:
                sounds.append((keep, None))
            _save_part(parts_folder, index, pixels, sounds[-1][1], rate)
            saved_parts.append({'index': index + 1, 'start_seconds': round(start / FPS, 3), 'end_seconds': round(end / FPS, 3)})
            update(parts_saved=index + 1, parts_folder=str(parts_folder), part_seconds=durations, parts=saved_parts)
            continue
        if not present(index):
            # Nobody chosen for replacement is in this part: the source frames and sound, as they are.
            made = torch.nn.functional.interpolate(frames.permute(0, 3, 1, 2), size=(request['height'], request['width']),
                                                   mode='bicubic', antialias=True).clamp(0, 1).permute(0, 2, 3, 1)
            audio = source_audio if source_audio is not None or request['output_audio'] == 'mute' else read_sound(
                length / FPS, start_seconds=part_start, end_seconds=part_end)
            passed = True
        else:
            passed = False
        if index == first_made and frames is not None and not passed:
            first_plate['plate'] = scene_plate(frames)
        followed = anchor(index, frames)
        images = part_images(index, frames, source_audio)
        # Camera view anchors its camera guide on every frame; the other workflows start from the previous part's end,
        # unless they follow a frame of part 1.
        # A part of another scene that does not start at a cut continues the part before it in that scene too, and so
        # does a part without a frame of part 1 (no face found in part 1's stillest frames): the face and scene
        # checks below cover it as well.
        starts_from_before = (continued or joined) and (not run_limit or in_a_row < run_limit)
        if tail is not None and lead and request['workflow'] != 'crossview' and (
                starts_from_before or ('frame' not in followed and not independent)):
            images['continuity_guide'] = tail
        in_a_row = in_a_row + 1 if 'continuity_guide' in images else 1

        def relay(**values):
            values.setdefault('part', index + 1)
            values.setdefault('total_parts', len(plan))
            if 'preview_step' in values:
                values['preview_part'] = index + 1
            if values.get('sampling_working_gb'):
                measured.update(gb=max(values['sampling_working_gb'], measured.get('gb', 0)), frames=length)
            if 'shots' in values:
                shot_plan[:] = values['shots']
            update(**values)

        attempt, part_prompt, retried, best = part_request(index), followed['prompt'] if index > first_made else prompt, False, None
        shot_plan, tries = [], 0
        # The checks look at the part's own frames. The frames read past its end are cut away below, and where they
        # are a shot of their own they are source frames, which would count as a kept scene and as in time.
        own = lead + keep
        while not passed:
            used.clear()
            shot_plan.clear()
            made, audio = by_shot(attempt, part_prompt, images, relay, run, preview_directory=preview_directory)
            update(stage='checking_part', message=f'Checking part {index + 1} of {len(plan)}…')
            # Shots of this part that were left as the source (no chosen person in them) are not checked: there the
            # face is the source face by design.
            checked = [i for shot in shot_plan if shot['swap'] for i in range(shot['start'], min(shot['end'], own))] if shot_plan else None
            face_kept = not (guard and (checked is None or checked) and face_lost(
                made[:own] if checked is None else made[checked], frames[:own] if checked is None else frames[checked], references['ref_image_1']))
            change = scene_change(made[:own], frames[:own]) if guard and scene and same_scene.get(index, True) else 0.0
            scene_kept = change <= SCENE_LIMIT
            # Only a face swap keeps the rest of the frame, so only there does the frame match measure time reliably:
            # a Reference-guided close-up in sync by eye measured 8 frames behind (2026-12-02).
            lag = timing_lag(made[:own], frames[:own]) if request['workflow'] == 'faceswap' else 0
            timing_kept = abs(lag) <= TIMING_LIMIT
            rank = (face_kept and scene_kept and timing_kept, face_kept, timing_kept, -change, -abs(lag))
            if best is None or rank > best[0]:
                best = (rank, made, audio, 'continuity_guide' in images)
            # A part that only runs off its source's time gets two more tries (the same street walk came out 13
            # frames behind in two runs in a row and in time in others, 2026-12-03); other failures get one.
            if (face_kept and scene_kept and timing_kept) or tries >= (2 if face_kept and scene_kept else 1):
                made, audio, from_before = best[1], best[2], best[3]
                break
            # The face or the scene of part 1 is lost in this part: the part one more time (see FACE_LOST).
            retried = True
            tries += 1
            retries += 1
            # Why the part is made again: which check did not hold, with the measured scene change and lag. Reported
            # here, before the part is prepared again (17 s in one run), and kept in the log.
            update(part_retries=retries, part_retry={
                'part': index + 1, 'attempt': tries + 1, 'face_kept': face_kept, 'scene_kept': scene_kept,
                'timing_kept': timing_kept, 'scene_change': round(change, 2), 'timing_lag': lag})
            if 'continuity_guide' in images and not (face_kept and scene_kept):
                # It started from the frames of the part before and lost the face or the scene: once more on its own.
                # A part that only runs off time keeps that start and gets another seed (the last branch): the start
                # has nothing to do with the lag at its end, and without it the two versions of the join frames are
                # made apart and differ far more.
                images = {name: value for name, value in images.items() if name != 'continuity_guide'}
                replay[:] = list(used)
                in_a_row = 1
            elif tail is not None and lead and timing_kept:
                images = {**images, 'continuity_guide': tail}
                part_prompt += QUALITY_PROMPT
                if ready is not None:
                    replay[:] = list(prepare_parts([index], QUALITY_PROMPT))
                    update(parts_phase='generate')
            else:
                attempt = {**attempt, 'seed': int(request['seed']) + tries}
                replay[:] = list(used)
        best = None
        if passed:
            from_before = False
        if index == first_made and guard and not scene and not passed:
            scene.update(made=scene_plate(made[:own]), source=scene_plate(frames[:own]))
        if same_scene.get(index, True) and not passed:
            matched = looks.apply(made, frames[:made.shape[0]])
            ease = min(FPS, keep - OVERLAP_FRAMES)
            if (from_before and held is not None and lead and ease > 0
                    and (held - made[:lead]).abs().mean() < (held - matched[:lead]).abs().mean()):
                # The part continues the frames of the part before at their level, and the match then moves the whole
                # part by one correction: a step between the last frame of the seam and the part's first frame
                # (2026-12-03, made-up frames of a zoom with lighter clothing: 23 levels of 255 where a normal step
                # is under 1). Where the unmatched overlap frames are the ones nearer to the held frames, the
                # correction comes in over the first second. The last frames stay fully matched: the next part
                # starts from them.
                weight = torch.cat([torch.zeros(lead), torch.linspace(0, 1, ease + 1)[:-1]]).view(-1, 1, 1, 1)
                matched[:lead + ease] = made[:lead + ease] * (1 - weight) + matched[:lead + ease] * weight
            made = matched
        pixels = made[lead:lead + keep]
        if index == first_made and split and not passed:
            follow_part_1(pixels)
        update(stage='saving_part', message=f'Saving part {index + 1} of {len(plan)}…')
        if first_frame is None:
            first_frame = pixels[0].clone()
        if held is not None and not lead:
            writer.add(held)
        if held is not None and lead:
            # The seam: the previous part's version of the overlap frames morphs into this part's version. Also in
            # a part that started from those frames: it renders its own version of them and goes on from that one,
            # so the previous part's frames followed by this part's next frame were a jump (4.1 and 4.5 levels of
            # 255 where the steps around were 2.9 and 3.3, 2026-12-03).
            ahead = made[:lead].to(held.dtype)
            # The version that follows the source wins whole when the other one does not (closer_to_source).
            better = closer_to_source(held, ahead, frames[:lead])
            writer.add(ahead if better == 'ahead' else held if better == 'held' else seam_morph(held, ahead))
            if better:
                update(seam_choice={'part': index + 1, 'version': better})
        last = index == len(plan) - 1
        # The last frames wait for the next part's seam; a next part that starts at a source cut has none.
        hold = 0 if last or keep <= OVERLAP_FRAMES or not bounds(index + 1)[0] else OVERLAP_FRAMES
        writer.add(pixels[:keep - hold])
        held = pixels[keep - hold:].clone() if hold else None
        # Matched to part 1 above, so the next part starts from frames at part 1's level.
        tail = pixels[-OVERLAP_FRAMES:].clone() if keep >= OVERLAP_FRAMES and not passed else None
        if request['output_audio'] == 'source':
            audio = source_audio
        elif request['output_audio'] == 'mute':
            audio = None
        if audio is not None:
            rate = rate or int(audio['sample_rate'])
            overlap = round(lead / FPS * rate)
            piece = _fit_audio(audio, rate, overlap + round(keep / FPS * rate))
            before = sounds[-1][1] if sounds and overlap else None
            if before is not None and before.shape[-1] >= overlap:
                # The seam in the sound: the previous part's sound of the overlap frames fades into this part's sound
                # of the same frames. Joined with a hard cut, the sound jumped at every seam.
                fade = torch.linspace(0, 1, overlap + 2)[1:-1].to(before.dtype)
                mixed = before[..., -overlap:] * (1 - fade) + piece[..., :overlap] * fade
                sounds[-1] = (sounds[-1][0], torch.cat([before[..., :-overlap], mixed], dim=-1))
            sounds.append((keep, piece[..., overlap:]))
        else:
            sounds.append((keep, None))
        _save_part(parts_folder, index, pixels, sounds[-1][1], rate)
        if not passed:
            # part_seconds: the time of each generated part. A part left as the source takes about a second and
            # would pull the estimate of the time left down (8 s shown with 442 s to go).
            durations.append(round(time.monotonic() - began, 1))
        saved_parts.append({'index': index + 1, 'start_seconds': round(start / FPS, 3), 'end_seconds': round(end / FPS, 3)})
        update(parts_saved=index + 1, parts_folder=str(parts_folder), part_seconds=durations, parts=saved_parts)
        del frames, made, pixels, images, source_audio, audio
        torch.cuda.empty_cache()
        if index == first_made and split and not passed and encoder is not None and new_parts[1:]:
            # After part 1 is saved: a run stopped while the other parts are prepared keeps its finished part 1.
            ready = prepare_parts(new_parts[1:])
    combined = None
    if rate:
        pieces = [piece if piece is not None else torch.zeros(1, 2, round(keep / FPS * rate)) for keep, piece in sounds]
        combined = {'waveform': torch.cat(pieces, dim=-1), 'sample_rate': rate}
    update(stage='saving', message='Saving MP4…')
    writer.finish(combined)
    # The whole video is written: the joined file of the parts so far (parts_video) is not needed any more.
    for joined in parts_folder.glob('parts-001-to-*.mp4'):
        joined.unlink(missing_ok=True)
    return writer.frames, first_frame, combined is not None, writer.size, rate


def _save_part(folder, index, pixels, sound, rate):
    """A finished part as its own MP4 with its sound, and a poster."""
    from PIL import Image
    from .video_worker import save_mp4
    save_mp4(folder / f'part-{index + 1:03d}.mp4', pixels, {'waveform': sound, 'sample_rate': rate} if sound is not None else None)
    Image.fromarray((pixels[0].numpy().clip(0, 1) * 255).round().astype('uint8')).save(folder / f'part-{index + 1:03d}.jpg', quality=88)


def _original_parts(request, total):
    """For a repair: the original job's plan, the index of the first part made again, and the kept frames and sound
    (frames 0 up to that part, read from the original video)."""
    import av
    import numpy as np
    import torch
    from .common import JOBS_DIR, read_json
    from .reference_media import read_audio
    original = read_json(JOBS_DIR / request['repair_of'] / 'status.json')
    if int(original['request']['frames']) != total or original.get('status') != 'succeeded':
        raise ValueError('The original video does not match this repair. Run the whole video again.')
    parts = original.get('parts') or []
    if len(parts) == original.get('total_parts') and parts:
        plan = [(round(part['start_seconds'] * FPS), round(part['end_seconds'] * FPS)) for part in parts]
    else:
        plan = plan_with_parts(total, int(original.get('total_parts') or len(part_plan(total, part_frames(original['request'])))),
                               part_frames(original['request']))
    first_new = int(request['repair_from_part']) - 1
    if not 1 <= first_new < len(plan):
        raise ValueError(f'Choose a part from 2 to {len(plan)} to make again.')
    count = plan[first_new][0]
    video = Path(original['output_path'])
    frames = []
    with av.open(str(video)) as container:
        for frame in container.decode(container.streams.video[0]):
            frames.append(frame.to_ndarray(format='rgb24'))
            if len(frames) == count:
                break
    if len(frames) != count:
        raise ValueError('The original video is shorter than its parts. Run the whole video again.')
    # The last frames of the last kept part are a seam in the original video, already morphed toward the part that is
    # made again; its own version of them is in its saved part file.
    part_file = Path(original.get('parts_folder') or '') / f'part-{first_new:03d}.mp4'
    if original.get('parts_folder') and part_file.is_file():
        with av.open(str(part_file)) as container:
            own = [frame.to_ndarray(format='rgb24') for frame in container.decode(container.streams.video[0])]
        if len(own) == plan[first_new - 1][1] - plan[first_new - 1][0] and own[0].shape == frames[0].shape:
            frames[-OVERLAP_FRAMES:] = own[-OVERLAP_FRAMES:]
    kept = torch.from_numpy(np.stack(frames))  # 8-bit; each kept part is converted when it is written
    audio = read_audio(video, count / FPS, start_seconds=0, end_seconds=count / FPS) if original.get('has_audio') else None
    return plan, first_new, kept, audio
