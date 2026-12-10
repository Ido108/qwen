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
    After fast motion, a change twice the frames before it that is followed by a still picture (four times
    the next two changes) is a cut too: on 2026-12-02 a cut of 0.186 after motion of 0.068 was missed, the part
    was swapped as one shot, the model slowed the action around the cut and the part ended 13 frames behind the
    source, a jump at the seam to the next part.
    The smallest change that counts follows the brightness of the two frames (0.1 from a brightness of 0.45 up):
    in a night scene (brightness 0.12 to 0.24) 17 of 31 cuts changed 0.06 to 0.098 and were missed with a fixed
    0.1, so a 15 s part with two shots and two chosen people ran as one pass (2026-12-10).
    With 2.5 times the frames before, a cut of 0.062 after motion of 0.027 into a still picture (0.011) was missed
    and the part ended two seconds behind its source (2026-12-10); twice adds that cut and no other in that video.
    """
    import torch
    count = frames.shape[0]
    if count < 2:
        return [(0, count)]
    small = torch.nn.functional.interpolate(frames.permute(0, 3, 1, 2), size=(64, 36), mode='area')
    change = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3)).tolist()
    typical = sorted(change)[len(change) // 2]
    level = small.mean(dim=(1, 2, 3)).tolist()
    def cut(index, value):
        before = max(change[max(0, index - 3):index] + [typical])
        after = change[index + 1:index + 3]
        least = min(0.1, max(0.02, 0.22 * max(level[index], level[index + 1])))
        return value >= least and (value >= 3 * before or (value >= 2 * before and bool(after) and value >= 4 * max(after)))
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


# Two faces are the same person from this SFace likeness (the value the people scan groups faces with).
SAME_PERSON = 0.363


def chosen_faces(request, source_path):
    """Face embeddings of the source people the user chose to replace (person_assignments with a reference), read
    from the source at each person's own time and box; [] when nobody is chosen or the faces cannot be read. A part
    or shot without any of these people is not swapped: with one person chosen who enters after 15 s, the parts
    before that swapped whoever was in them (2026-12-03)."""
    chosen = {name for name, reference in (request.get('person_assignments') or {}).items() if reference}
    people = [person for person in request.get('source_people') or [] if person.get('id') in chosen and person.get('box')]
    if not people:
        return []
    import av
    import cv2
    import numpy as np
    from .reference_people import ensure_recognizer, face_detector
    recognizer, detector = cv2.FaceRecognizerSF.create(str(ensure_recognizer()), ''), face_detector()
    found = []
    try:
        with av.open(str(source_path)) as media:
            stream = media.streams.video[0]
            origin = float(stream.start_time * stream.time_base) if stream.start_time is not None and stream.time_base else 0.0
            for person in sorted(people, key=lambda item: item['time']):
                media.seek(int(max(0.0, person['time'] - 0.5 + origin) / float(stream.time_base)), stream=stream, backward=True)
                for frame in media.decode(stream):
                    if frame.time is None or frame.time - origin + 1 / 48 < person['time']:
                        continue
                    bgr = frame.to_ndarray(format='bgr24')
                    height, width = bgr.shape[:2]
                    detector.setInputSize((width, height))
                    _, faces = detector.detect(bgr)
                    if faces is not None and len(faces):
                        x, y, w, h = person['box']
                        center = np.array([(x + w / 2) * width, (y + h / 2) * height])
                        face = min(faces, key=lambda item: float(np.linalg.norm(np.array([item[0] + item[2] / 2, item[1] + item[3] / 2]) - center)))
                        embedding = recognizer.feature(recognizer.alignCrop(bgr, face)).flatten().astype(np.float32)
                        norm = np.linalg.norm(embedding)
                        if norm:
                            found.append(embedding / norm)
                    break
    except (OSError, ValueError, IndexError, av.error.FFmpegError):
        return []
    # Every chosen person must be read; with one missing, nothing is skipped (the swap runs as it did).
    return found if len(found) == len(people) else []


def sample_count(total: int) -> int:
    """How many evenly spaced frames of a shot are searched for the chosen people: every third frame, 8 to 48.
    With 8 frames a shot, 2 of 36 shots of one video that show a chosen person were left as the source, a close-up
    among them: the person was recognized in other frames of those shots (2026-12-10)."""
    return min(48, max(8, total // 3))


def has_person(frames, faces, count=None) -> bool:
    """True when one of the chosen faces (chosen_faces) is in one of count evenly spaced frames of the shot."""
    import cv2
    import numpy as np
    from .reference_people import ensure_recognizer, face_detector
    recognizer, detector = cv2.FaceRecognizerSF.create(str(ensure_recognizer()), ''), face_detector()
    total = frames.shape[0]
    count = count or sample_count(total)
    for index in sorted({round(i * (total - 1) / max(1, count - 1)) for i in range(count)}):
        bgr = np.ascontiguousarray((frames[index].numpy() * 255).astype(np.uint8)[..., ::-1])
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, detected = detector.detect(bgr)
        for face in detected if detected is not None else []:
            if face[2] < 16 or face[3] < 16:
                continue
            embedding = recognizer.feature(recognizer.alignCrop(bgr, face)).flatten().astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm and any(float(np.dot(embedding / norm, chosen)) > SAME_PERSON for chosen in faces):
                return True
    return False


def people_seen(frames, faces, count=None) -> set[int]:
    """Indexes of the chosen faces (chosen_faces) that are in the shot, from count evenly spaced frames. One face of
    the crowd behind a chosen person was as alike to the other chosen person as the line asks (0.37, in 1 of 40
    frames), and the shot ran with both people (2026-12-10): a person counts when found in two frames or more and in
    at least a sixth of the frames of the person found most. With nobody found twice, everybody found counts."""
    import cv2
    import numpy as np
    from .reference_people import ensure_recognizer, face_detector
    recognizer, detector = cv2.FaceRecognizerSF.create(str(ensure_recognizer()), ''), face_detector()
    total, found = frames.shape[0], [0] * len(faces)
    count = count or sample_count(total)
    for index in sorted({round(i * (total - 1) / max(1, count - 1)) for i in range(count)}):
        bgr = np.ascontiguousarray((frames[index].numpy() * 255).astype(np.uint8)[..., ::-1])
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, detected = detector.detect(bgr)
        here = set()
        for face in detected if detected is not None else []:
            if face[2] < 16 or face[3] < 16:
                continue
            embedding = recognizer.feature(recognizer.alignCrop(bgr, face)).flatten().astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm:
                here.update(i for i, chosen in enumerate(faces) if float(np.dot(embedding / norm, chosen)) > SAME_PERSON)
        for i in here:
            found[i] += 1
    return people_counted(found)


def people_counted(found: list[int]) -> set[int]:
    """The people that count as seen, from the number of searched frames each was found in (people_seen)."""
    most = max(found, default=0)
    if most < 2:
        return {i for i, frames in enumerate(found) if frames} if most else set()
    return {i for i, frames in enumerate(found) if frames >= 2 and frames * 6 >= most}


def chosen_ids(request) -> list[str]:
    """The ids of the source people chosen for replacement, in the order of chosen_faces (by time)."""
    chosen = {name for name, reference in (request.get('person_assignments') or {}).items() if reference}
    people = [person for person in request.get('source_people') or [] if person.get('id') in chosen and person.get('box')]
    return [person['id'] for person in sorted(people, key=lambda item: item['time'])]


def for_one_person(request, prompt, images, person_id, whole=None):
    """The request, prompt and pictures of a shot that shows one of several chosen people: that person and that
    person's pictures only, which is the plain 'Faceswap' request of one identity. With both identities and the
    assignment text in every shot, a shot of one person changed between the two faces (2026-12-10: the person
    chosen for the first shot came out as the other reference after 1 s, and the close-up of the second person
    showed both references in turn). (request, prompt, images) unchanged when the prompt is not the one this
    request builds (an enhanced prompt) or a part follows a frame of part 1. whole: the request the prompt was
    built from, when the shot's own request starts at another time."""
    from .reference_prompt import build_reference_prompt
    pictures = request.get('reference_images') or []
    if 'frame-of-part-1' in pictures:
        return request, prompt, images
    try:
        whole = whole or request
        # A part of a long video starts later than the selection its prompt was built for (prompt_start_seconds):
        # compared with the prompt of the part's own start, no part after the first matched and those parts ran
        # with both identities (2026-12-10).
        base = build_reference_prompt({**whole, 'source_start_seconds': whole.get('prompt_start_seconds', whole.get('source_start_seconds'))})
    except ValueError:
        return request, prompt, images
    if not prompt.startswith(base):
        return request, prompt, images
    reference = request['person_assignments'][person_id]
    group = next((person for person in request.get('reference_people') or [] if person['id'] == reference), None)
    kept = list(group['images']) if group else [reference]
    if any(name not in pictures or f'ref_image_{pictures.index(name) + 1}' not in images for name in kept):
        return request, prompt, images
    one = {**request, 'reference_images': kept, 'reference_people': [group] if group else [],
           'person_assignments': {person_id: reference}}
    try:
        text = build_reference_prompt(one)
    except ValueError:
        return request, prompt, images
    shown = {name: value for name, value in images.items() if not name.startswith('ref_image_')}
    for index, name in enumerate(kept):
        shown[f'ref_image_{index + 1}'] = images[f'ref_image_{pictures.index(name) + 1}']
    return one, text + prompt[len(base):], shown


def frames_with_person(source_path, clip_start: float, total_frames: int, faces, every=6) -> list[int]:
    """Frame indexes (from the clip start, at FPS) where a chosen face (chosen_faces) is seen, looking at every
    sixth frame of the clip."""
    import av
    import cv2
    import numpy as np
    from .reference_people import ensure_recognizer, face_detector
    recognizer, detector = cv2.FaceRecognizerSF.create(str(ensure_recognizer()), ''), face_detector()
    seen, looked = [], -every
    with av.open(str(source_path)) as media:
        stream = media.streams.video[0]
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None and stream.time_base else 0.0
        if clip_start > 0 and stream.time_base:
            media.seek(int(max(0.0, clip_start - 0.5 + origin) / float(stream.time_base)), stream=stream, backward=True)
        for frame in media.decode(stream):
            if frame.time is None:
                continue
            index = round((frame.time - origin - clip_start) * FPS)
            if index < 0 or index - looked < every:
                continue
            if index >= total_frames:
                break
            looked = index
            bgr = frame.to_ndarray(format='bgr24')
            scale = min(1.0, 1280 / max(bgr.shape[:2]))
            if scale < 1:
                bgr = cv2.resize(bgr, None, fx=scale, fy=scale)
            detector.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, detected = detector.detect(bgr)
            for face in detected if detected is not None else []:
                if face[2] < 16 or face[3] < 16:
                    continue
                embedding = recognizer.feature(recognizer.alignCrop(bgr, face)).flatten().astype(np.float32)
                norm = np.linalg.norm(embedding)
                if norm and any(float(np.dot(embedding / norm, chosen)) > SAME_PERSON for chosen in faces):
                    seen.append(index)
                    break
    return seen


def nearest_grid(frames: int) -> int:
    """The 17k+5 length a shot is made at: the nearest one that holds all its frames (at least 22). The shot is
    resampled to it, not padded. A shorter length made the shot with fewer frames, and the way back to the shot's
    length showed frames twice (2026-12-03: a 113-frame shot made as 107 frames had 6 frozen frames, and after a
    join the first frame repeated the last frame of the part before)."""
    return grid_length(max(22, frames))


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
    # The people chosen for replacement (chosen_faces); a shot without any of them keeps its source frames.
    chosen = images.get('chosen_faces') or []
    images = {name: value for name, value in images.items() if name != 'chosen_faces'}
    # A part of a long video is read to a 17k+5 length, up to 16 frames past its own end (used_frames). A shot that
    # starts there is not in the video: it keeps its source frames and gets no pass (it took a 22-frame pass).
    used = int(request.get('used_frames') or 0)
    # Which chosen people each shot shows (people_seen); a shot with one of several gets that person only.
    plan = [(start, end, (not used or start < used) and end - start >= 5 and has_face(source[start:end])
             and (not chosen or has_person(source[start:end], chosen)))
            for start, end in shots]
    swapped = [shot for shot in plan if shot[2]]
    ids = chosen_ids(request) if len(chosen) > 1 else []
    whole = request
    seen = {(start, end): people_seen(source[start:end], chosen) if ids and (swap or len(shots) == 1) else set()
            for start, end, swap in plan}
    def narrowed(start, end, shot_request, shot_images):
        here = seen[(start, end)]
        if len(ids) == len(chosen) and len(here) == 1:
            return for_one_person(shot_request, prompt, shot_images, ids[next(iter(here))], whole)
        return shot_request, prompt, shot_images
    if (len(shots) == 1 or not swapped) and not (chosen and len(swapped) < len(shots)):
        if len(shots) == 1:
            request, prompt, images = narrowed(*shots[0], request, images)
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
        # The shot is resampled evenly up to its 17k+5 length and the result back to the shot's length. Padded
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
        if images.get('audio_guide') is not None:
            shot_images['audio_guide'] = resample_audio(_audio_slice(images['audio_guide'], start, end, end - start), length / FPS)
        shot_request = {**request, 'frames': length, 'source_start_seconds': clip_start + start / FPS,
                        'source_end_seconds': clip_start + end / FPS}
        progress(shot=swapped.index((start, end, swap)) + 1, total_shots=len(swapped))
        shot_request, shot_prompt, shot_images = narrowed(start, end, shot_request, shot_images)
        pixels, audio = generate(shot_request, shot_prompt, shot_images, relay, preview_directory=preview_directory)
        parts.append(resample_frames(pixels[:length], end - start))
        sounds.append(resample_audio(audio, (end - start) / FPS) if audio is not None else None)
    frames = torch.cat(parts)
    made = [audio for audio in sounds if audio is not None]
    if not made:
        # No shot was swapped (none has a chosen person): the source frames with the source sound.
        kept = images.get('source_audio')
        return frames, ({'waveform': _fit_audio(kept, kept['sample_rate'], round(frames.shape[0] / FPS * kept['sample_rate'])),
                         'sample_rate': kept['sample_rate']} if kept is not None else None)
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
