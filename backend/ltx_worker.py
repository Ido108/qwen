"""Reference images media preparation (LTX 2.5 MSR or MiniMax H3 Ref2VA) and common MP4 output."""
from pathlib import Path
import time
from .common import resolve_image, resolve_audio, write_json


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
    if is_ref2va(entry(settings.model_id)):
        frames, audio, prompt = run_ref2va(settings, images, voices, update, directory)
    else:
        from .ltx_engine import generate
        frames, audio = generate(settings.model_dump(), images, voices, update, directory)
        prompt = settings.prompt
    update(sent_prompt={'label': 'Prompt sent to the video model (after LoRA words)', 'text': prompt})
    sent_prompts.flush(update)
    if len(frames) != settings.frames:
        raise RuntimeError(f'The decoder returned {len(frames)} frames; expected {settings.frames}.')
    update(stage='saving', message='Saving MP4...')
    destination = Path(settings.output_dir) / (time.strftime('%Y-%m-%d_%H-%M-%S') + '_' + job['id'][:8] + '.mp4')
    save_mp4(destination, frames, audio, settings.fps)
    Image.fromarray((frames[0].numpy().clip(0, 1)*255).round().astype('uint8')).save(directory/'poster.png')
    update(status='succeeded', stage='complete', message='Video saved.', output_path=str(destination),
        video_url=f'/api/jobs/{job["id"]}/video', poster_url=f'/api/jobs/{job["id"]}/poster',
        finished_at=time.time(), elapsed_seconds=round(time.time()-job['started_at'], 1),
        duration_seconds=round(len(frames)/settings.fps, 3), fps=settings.fps, frames=len(frames),
        width=int(frames.shape[2]), height=int(frames.shape[1]), has_audio=audio is not None,
        actual_prompt=prompt, model_revision=entry(settings.model_id)['revision'])
    write_json(destination.with_suffix('.json'), job)


# One pass of MiniMax H3 Ref2VA, and the frames a later part of a longer video continues from (H3 anchors 17k+5 frame clips).
LONGEST_PASS = 362
CONTINUE_FRAMES = 5


def run_ref2va(settings, images, voices, update, directory):
    """MiniMax H3 Ref2VA from reference images (and voices) only, as in the official r2v template."""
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
        guide = media['audio_guide'] = read_audio(resolve_audio(settings.audio_guide), settings.frames / 24)
    from .long_create import part_plan
    plan = part_plan(settings.frames, LONGEST_PASS, 17, 5, overlap=CONTINUE_FRAMES)
    if len(plan) == 1:
        frames, audio = generate(work, prompt, media, update, preview_directory=directory)
    else:
        # Longer than one pass: each later part continues the last frames of the part before (the same references
        # and prompt), and gets its own piece of the user's soundtrack.
        import torch
        from .reference_shots import _fit_audio
        pieces, sounds, tail, done, rate = [], [], None, 0, None
        for index, (render, keep) in enumerate(plan):
            skip = CONTINUE_FRAMES if index else 0
            part_media = dict(media)
            if tail is not None:
                part_media['continuity_guide'] = tail
            if guide is not None:
                guide_rate = int(guide['sample_rate'])
                first = round((done - skip) / 24 * guide_rate)
                piece = guide['waveform'][..., first:first + round(render / 24 * guide_rate)]
                part_media.pop('audio_guide', None)
                if piece.shape[-1] > guide_rate // 10:
                    part_media['audio_guide'] = {'waveform': piece, 'sample_rate': guide_rate}

            def relay(**values):
                values.update(part=index + 1, total_parts=len(plan))
                if 'preview_step' in values:
                    values['preview_part'] = index + 1
                update(**values)

            update(part=index + 1, total_parts=len(plan), parts_phase='generate',
                   part_start_seconds=round(done / 24, 3), part_end_seconds=round((done + keep) / 24, 3))
            made, sound = generate({**work, 'frames': render}, prompt, part_media, relay, preview_directory=directory)
            kept = made[skip:skip + keep]
            pieces.append(kept)
            tail = kept[-CONTINUE_FRAMES:].clone()
            if sound is not None:
                rate = rate or int(sound['sample_rate'])
                sounds.append(_fit_audio(sound, rate, round((skip + keep) / 24 * rate))[..., round(skip / 24 * rate):])
            done += keep
            update(parts_saved=index + 1)
        frames = torch.cat(pieces)
        audio = {'waveform': torch.cat(sounds, dim=-1), 'sample_rate': rate} if sounds and len(sounds) == len(plan) else None
    if guide is not None:
        return frames, guide, prompt  # the user's file itself is the sound
    return frames, (audio if settings.audio else None), prompt
