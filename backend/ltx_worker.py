"""Reference images media preparation (LTX 2.5 MSR or MiniMax H3 Ref2VA) and common MP4 output."""
from pathlib import Path
import time
from .common import resolve_image, resolve_audio, resolve_audio_guide, write_json


def run(request, job, directory, update):
    import torch
    import av
    from PIL import Image
    from .ltx_settings import MultiReferenceRequest, required_ltx, is_ref2va
    from .video_worker import save_mp4
    from .reference_media import read_audio
    from .models import entry
    settings = MultiReferenceRequest(**request)
    required_ltx(settings)
    if not torch.cuda.is_available():
        raise RuntimeError('An NVIDIA GPU is required. Use RunPod on macOS.')
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(8)
    images, voices = {}, {}
    update(stage='reading_references', message='Preparing reference images and voices...')
    slots = [(f'pic{i+1}', value) for i, value in enumerate(settings.reference_images)]
    if settings.background:
        slots.append(('background', settings.background))
    if settings.first_frame:
        slots.append(('first_frame', settings.first_frame))
    for name, value in slots:
        with Image.open(resolve_image(value)) as source:
            images[name] = source.convert('RGB')
        images[name].save(directory / (name + '.png'))
    for index, value in enumerate(settings.audio_references):
        if not value:
            continue
        path = resolve_audio(value)
        with av.open(str(path)) as media:
            stream = next(s for s in media.streams if s.type == 'audio')
            duration = float(stream.duration * stream.time_base) if stream.duration else float(media.duration or 5e6) / 1e6
        duration = min(5.0, duration)
        audio = read_audio(path, duration, end_seconds=duration)
        if audio is None:
            raise ValueError('This voice reference has no readable audio.')
        voices[f'audio_ref{index+1}'] = audio
    from .lora_prompts import internal_prompt
    settings.prompt, lora_words = internal_prompt(settings.prompt, settings.model_dump())
    update(lora_prompt_words=lora_words)
    from . import sent_prompts
    sent_prompts.clear()

    def output_path():
        return Path(settings.output_dir) / (time.strftime('%Y-%m-%d_%H-%M-%S') + '_' + job['id'][:8] + '.mp4')

    written = None
    if is_ref2va(entry(settings.model_id)):
        destination = output_path()
        frames, audio, prompt, written = run_ref2va(settings, images, voices, update, directory, destination)
    else:
        from .ltx_engine import generate
        frames, audio = generate(settings.model_dump(), images, voices, update, directory)
        prompt = settings.prompt
        if settings.audio_guide:
            # LTX 2.5 does not take an audio guide: the user's file is the video's sound.
            from .reference_media import read_audio
            audio = read_audio(resolve_audio_guide(settings.audio_guide), settings.frames / settings.fps)
    update(sent_prompt={'label': 'Prompt sent to the video model (after LoRA words)', 'text': prompt})
    sent_prompts.flush(update)
    if written:
        # Made in parts: run_ref2va wrote the MP4 part by part and checked its length.
        count, first_frame, (width, height) = written
    else:
        if len(frames) != settings.frames:
            raise RuntimeError(f'The decoder returned {len(frames)} frames; expected {settings.frames}.')
        update(stage='saving', message='Saving MP4...')
        destination = output_path()
        save_mp4(destination, frames, audio, settings.fps)
        count, first_frame, width, height = len(frames), frames[0], int(frames.shape[2]), int(frames.shape[1])
    Image.fromarray((first_frame.numpy().clip(0, 1)*255).round().astype('uint8')).save(directory/'poster.png')
    update(status='succeeded', stage='complete', message='Video saved.', output_path=str(destination),
        video_url=f'/api/jobs/{job["id"]}/video', poster_url=f'/api/jobs/{job["id"]}/poster',
        finished_at=time.time(), elapsed_seconds=round(time.time()-job['started_at'], 1),
        duration_seconds=round(count/settings.fps, 3), fps=settings.fps, frames=count,
        width=width, height=height, has_audio=audio is not None,
        actual_prompt=prompt, model_revision=entry(settings.model_id)['revision'])
    write_json(destination.with_suffix('.json'), job)


# One pass of MiniMax H3 Ref2VA, and the frames a later part of a longer video continues from (H3 anchors 17k+5 frame clips).
LONGEST_PASS = 362
CONTINUE_FRAMES = 5


def first_frame_guide(picture, width, height):
    """The picture as one video frame (1, height, width, 3) in 0..1, cut to the video's shape from its center."""
    import numpy as np
    import torch
    from PIL import ImageOps
    fitted = ImageOps.fit(picture.convert('RGB'), (width, height), method=3)
    return torch.from_numpy(np.asarray(fitted, dtype=np.float32) / 255).unsqueeze(0)


def run_ref2va(settings, images, voices, update, directory, destination):
    """MiniMax H3 Ref2VA from reference images (and voices) only, as in the official r2v template.

    One pass returns (frames, audio, prompt, None) and the caller saves it. A longer video is made in parts and
    written to destination part by part, so its length is limited by time, not by memory; it returns
    (None, audio, prompt, (frames written, first frame, (width, height)))."""
    from .ltx_settings import ref2va_prompt
    from .models import entry
    from .reference_sampling import reference_sampling
    from .video_engine import generate
    data = settings.model_dump()
    profile = reference_sampling(entry(settings.model_id), settings.quality, settings.steps)
    ordered = [*settings.reference_images, *([settings.background] if settings.background else [])]
    prompt = ref2va_prompt(data)
    work = {**data, 'kind': 'reference-video', 'workflow': 'reference', 'reference_images': ordered,
            'reference_image_size': 'match', 'quality': profile['quality'], 'steps': profile['steps']}
    pictures = [images[f'pic{i+1}'] for i in range(len(settings.reference_images))]
    if settings.background:
        pictures.append(images['background'])
    media = {f'ref_image_{i+1}': picture for i, picture in enumerate(pictures)}
    # H3 numbers standalone audio separately: <Audio 1>, <Audio 2> in slot order.
    media['ref_audios'] = {f'ref_audio_{i+1}': voice for i, (_, voice) in enumerate(sorted(voices.items()))}
    update(actual_prompt=prompt, sampling_profile=profile)
    guide = None
    if settings.audio_guide:
        from .reference_media import read_audio
        guide = media['audio_guide'] = read_audio(resolve_audio_guide(settings.audio_guide), settings.frames / 24)
    from .long_create import part_plan
    longest = min(settings.part_frames or LONGEST_PASS, LONGEST_PASS)
    plan = part_plan(settings.frames, longest - (longest - 5) % 17, 17, 5, overlap=CONTINUE_FRAMES)
    if len(plan) == 1:
        if 'first_frame' in images:
            # The video opens on this picture: the same frame-0 guide a later part of a long video continues from.
            media['continuity_guide'] = first_frame_guide(images['first_frame'], settings.width, settings.height)
        frames, audio = generate(work, prompt, media, update, preview_directory=directory)
        if guide is not None:
            return frames, guide, prompt, None  # the user's file itself is the sound
        return frames, (audio if settings.audio else None), prompt, None
    # Longer than one pass: each later part continues the last frames of the part before (the same references
    # and prompt), and gets its own piece of the user's soundtrack.
    import time
    import torch
    from .long_faceswap import Mp4PartWriter, _save_part
    from .part_look import hold_look, join, look_of
    from .reference_shots import _fit_audio
    from .video_engine import ReferenceEncoder
    parts_media, done = [], 0
    for index, (render, keep) in enumerate(plan):
        skip = CONTINUE_FRAMES if index else 0
        part_media = dict(media)
        if guide is not None:
            guide_rate = int(guide['sample_rate'])
            first = round((done - skip) / 24 * guide_rate)
            piece = guide['waveform'][..., first:first + round(render / 24 * guide_rate)]
            part_media.pop('audio_guide', None)
            if piece.shape[-1] > guide_rate // 10:
                part_media['audio_guide'] = {'waveform': piece, 'sample_rate': guide_rate}
        parts_media.append(part_media)
        done += keep
    # The prompt and the references are the same in every part, and a pass per part loads the text encoder for
    # every part. They are encoded ahead with one load of each encoder (ReferenceEncoder): once for all parts, or
    # once per part when each part anchors its own piece of the user's soundtrack.
    encoder = ReferenceEncoder(update)
    ahead = parts_media if guide is not None else parts_media[:1]
    positives = encoder.encode_all([{**encoder.prepare({**work, 'frames': plan[index][0]}, prompt, part_media),
                                     'part': index + 1, 'parts': len(plan)} for index, part_media in enumerate(ahead)])
    del encoder
    writer = Mp4PartWriter(destination, settings.fps)
    # Every finished part is also saved as its own MP4 (as in Replace subject), so it can be watched while the
    # video runs and is kept when the run stops or fails (parts_video joins them).
    parts_folder = destination.with_name(destination.stem + ' parts')
    parts_folder.mkdir(parents=True, exist_ok=True)
    first_frame, sounds, tail, done, rate, durations, saved_parts = None, [], None, 0, None, [], []
    try:
        for index, (render, keep) in enumerate(plan):
            began = time.monotonic()
            skip = CONTINUE_FRAMES if index else 0
            part_media = {**parts_media[index], 'precomputed_positive': positives[index if guide is not None else 0]}
            if tail is not None:
                part_media['continuity_guide'] = tail

            def relay(**values):
                values.update(part=index + 1, total_parts=len(plan))
                if 'preview_step' in values:
                    values['preview_part'] = index + 1
                update(**values)

            update(part=index + 1, total_parts=len(plan), parts_phase='generate',
                   part_start_seconds=round(done / 24, 3), part_end_seconds=round((done + keep) / 24, 3))
            made, sound = generate({**work, 'frames': render}, prompt, part_media, relay, preview_directory=directory)
            if len(made) != render:
                raise RuntimeError(f'The decoder returned {len(made)} frames; expected {render}.')
            if tail is not None:
                # The join (part_look): the part is brought to the look of the frames it continued, and those frames
                # are written as a move from the part before to this part's own version of them.
                between, made = join(made, tail)
                # Each part also ends eased back to the look of part 1, so the color does not grow part by part.
                made = hold_look(made, first_look, CONTINUE_FRAMES)
            else:
                between = None
                first_look = look_of(made)
            kept = made[skip:skip + keep]
            if first_frame is None:
                first_frame = kept[0].clone()
            # The last frames wait for the join with the next part, which also continues from them.
            hold = CONTINUE_FRAMES if index < len(plan) - 1 else 0
            # What this part adds to the MP4: the join with the part before, then its own frames.
            pixels = kept[:keep - hold] if between is None else torch.cat([between.to(kept.dtype), kept[:keep - hold]])
            start = writer.frames
            if between is not None:
                writer.add(between)
            writer.add(kept[:keep - hold])
            tail = kept[keep - hold:].clone() if hold else None
            if sound is not None:
                rate = rate or int(sound['sample_rate'])
                sounds.append(_fit_audio(sound, rate, round((skip + keep) / 24 * rate))[..., round(skip / 24 * rate):])
            done += keep
            # The part file has the sound of its own frames: the user's soundtrack, or the sound made so far.
            if guide is not None:
                track, track_rate = guide['waveform'], int(guide['sample_rate'])
            elif settings.audio and sounds and len(sounds) == index + 1:
                track, track_rate = torch.cat(sounds, dim=-1), rate
            else:
                track, track_rate = None, None
            piece = None
            if track is not None:
                piece = track[..., round(start / 24 * track_rate):round(writer.frames / 24 * track_rate)]
                missing = round(len(pixels) / 24 * track_rate) - piece.shape[-1]
                if missing > 0:
                    piece = torch.nn.functional.pad(piece, (0, missing))
            _save_part(parts_folder, index, pixels, piece, track_rate)
            saved_parts.append({'index': index + 1, 'start_seconds': round(start / 24, 3), 'end_seconds': round(writer.frames / 24, 3)})
            # The part is in the MP4: only the frames the next part continues from stay in memory.
            del made, kept, sound, pixels, between, piece, track
            # part_seconds: the time of every part, for the time left of the whole video.
            durations.append(round(time.monotonic() - began, 1))
            update(parts_saved=index + 1, parts_folder=str(parts_folder), part_seconds=durations, parts=saved_parts)
        if writer.frames != settings.frames:
            raise RuntimeError(f'The decoder returned {writer.frames} frames; expected {settings.frames}.')
        audio = {'waveform': torch.cat(sounds, dim=-1), 'sample_rate': rate} if sounds and len(sounds) == len(plan) else None
        # With the user's soundtrack, the file itself is the sound.
        audio = guide if guide is not None else (audio if settings.audio else None)
        update(stage='saving', message='Saving MP4...')
        writer.finish(audio)
        # The whole video is written: the joined file of the parts so far (parts_video) is not needed any more.
        for joined in parts_folder.glob('parts-001-to-*.mp4'):
            joined.unlink(missing_ok=True)
    except BaseException:
        # A part or the save failed: the unfinished video file does not stay in the output folder.
        writer.output.close()
        writer.video_path.unlink(missing_ok=True)
        raise
    return None, audio, prompt, (writer.frames, first_frame, writer.size)
