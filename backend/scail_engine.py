"""SCAIL-2 motion transfer and character replacement with the pinned ComfyUI nodes.

It follows the official template video_wan21_scail2_character_replacement_int8.json: chunks of 81 frames that move
on by 76, SAM 3.1 colour masks of the people in each driving slice and in the character picture
(SCAIL2ColoredMask), WanSCAILToVideo with the 5 last frames of the chunk before as its anchor, and a colour match of
each later chunk to the last frame before it.
"""
from __future__ import annotations
from .models import entry
from .wan_engine import _grid, load_loras

PART_FRAMES, ANCHOR = 81, 5  # the template's chunk and the frames each later chunk repeats from the one before
PEOPLE = 'human'             # what SAM 3.1 tracks in the template, in the video and in the picture


def part_plan(total: int, part: int = PART_FRAMES, anchor: int = ANCHOR) -> list[int]:
    """Frames of each chunk. Each later chunk starts with the last `anchor` frames of the one before it (dropped after
    decoding), so it adds `anchor` frames less than its length."""
    plan, made = [], 0
    while made < total:
        length = min(part, _grid(total - made + (anchor if plan else 0)))
        made += length - (anchor if plan else 0)
        plan.append(length)
    return plan


def animate(request, prompt, images, progress, preview_directory=None):
    import numpy as np
    import torch
    from .video_engine import _runtime
    from .reference_sampling import reference_sampling, profile_loras
    path_of, read_weights, release = _runtime(progress)
    import comfy.sd
    import comfy.utils
    import comfy.sample
    import comfy.clip_vision
    import comfy.model_management as memory
    from comfy_extras.nodes_scail import WanSCAILToVideo, SCAIL2ColoredMask
    from comfy_extras.nodes_sam3 import SAM3_VideoTrack
    from comfy_extras.nodes_post_processing import ColorTransfer
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3
    from .video_timing import gpu_load_stage
    from .gpu_memory import GIB
    selected = entry(request['model_id'])
    sampling = reference_sampling(selected, request.get('quality'), request.get('steps'))
    loras = profile_loras(sampling)
    width, height, total = request['width'], request['height'], request['frames']
    replace = bool(request.get('replace_person'))

    def fit(frames):  # (N,H,W,3) to the output size, centre crop like the template's resize node
        return comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, 'area', 'center').movedim(1, -1)
    source = fit(images['source_video'].float())
    picture = fit(torch.from_numpy(np.asarray(images['ref_image_1'].convert('RGB'), dtype=np.float32) / 255).unsqueeze(0))
    plan = part_plan(total)
    from .file_prefetch import prefetch
    prefetch(*(path_of(i) for i in ('sam3-1', 'wan-umt5-fp8', 'wan-clip-vision-h', 'wan21-vae', selected['id'],
                                    *(lora for lora, _ in loras))))

    with torch.no_grad():
        # SAM 3.1 first, then it leaves memory before the video model loads.
        progress(stage='tracking_people', message='Finding the people in the video…')
        weights, metadata = read_weights('sam3-1')
        tracker, tracker_clip, _, _ = comfy.sd.load_state_dict_guess_config(weights, output_vae=False, metadata=metadata)
        del weights, metadata
        people = tracker_clip.encode_from_tokens_scheduled(tracker_clip.tokenize(PEOPLE))

        def track(frames):
            return SAM3_VideoTrack.execute(frames, tracker, conditioning=people, detection_threshold=0.5, max_objects=4,
                                           detect_interval=1).result[0]
        reference_track = track(picture)
        masks, start = [], 0
        for index, length in enumerate(plan):
            progress(stage='tracking_people', message=f'Finding the people in part {index + 1} of {len(plan)}…',
                     part=index + 1)
            mask, reference_mask = SCAIL2ColoredMask.execute(track(source[start:start + length]), '', 'left_to_right',
                                                             replace, ref_track_data=reference_track).result
            masks.append((start, length, mask, reference_mask))
            start += length - ANCHOR
        del tracker, tracker_clip, people, reference_track
        release()

        progress(stage='loading_encoder', message='Loading the video text encoder…')
        weights, metadata = read_weights('wan-umt5-fp8')
        weights, _ = comfy.utils.convert_old_quants(weights, model_prefix='', metadata=metadata)
        clip = comfy.sd.load_text_encoder_state_dicts([weights], clip_type=comfy.sd.CLIPType.WAN,
            model_options={'initial_device': torch.device('cpu')}, disable_dynamic=True)
        del weights, metadata
        with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_encoder_gpu', 'Moving text encoder to GPU…',
                            'encoding_prompt', 'Encoding prompt…'):
            progress(stage='encoding_prompt', message='Encoding prompt…')
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            negative = clip.encode_from_tokens_scheduled(clip.tokenize(''))  # the template's negative is empty
        del clip
        release()

        progress(stage='encoding_reference_image', message='Reading the character picture…')
        weights, _ = read_weights('wan-clip-vision-h')
        vision_model = comfy.clip_vision.load_clipvision_from_sd(weights)
        del weights
        vision = vision_model.encode_image(picture, crop=False)
        del vision_model
        release()

        progress(stage='loading_video_vae', message='Loading the video encoder…')
        weights, _ = read_weights('wan21-vae')
        vae = comfy.sd.VAE(sd=weights)
        del weights

        progress(stage='loading_model', message='Loading the video model…')
        weights, metadata = read_weights(selected['id'])
        model = comfy.sd.load_diffusion_model_state_dict(weights, model_options={'dtype': torch.bfloat16},
                                                         metadata=metadata, disable_dynamic=True)
        del weights, metadata
        if model is None:
            raise RuntimeError(f'{selected["title"]} is not a compatible SCAIL-2 model.')
        model = load_loras(model, loras, progress)
        model = ModelSamplingSD3().patch(model, sampling['video_shift'])[0]
        progress(model_format=selected['format'], model_weight_gb=round(model.model_size() / GIB, 2),
                 video_sigma_shift=sampling['video_shift'])

        steps, cfg = sampling['steps'], sampling['guidance']
        from .video_preview import LiveVideoPreview
        preview = LiveVideoPreview(preview_directory, model.model.latent_format, progress, total / 24)
        progress(preview_url=None, preview_step=0, preview_unavailable=not preview.enabled, part_count=len(plan),
                 guidance=cfg, sampler=sampling['sampler'], scheduler=sampling['scheduler'])
        made, offset, previous = [], 0, None
        torch.cuda.reset_peak_memory_stats()
        for index, (start, length, mask, reference_mask) in enumerate(masks):
            part = index + 1
            progress(stage='preparing_conditioning', message=f'Preparing part {part} of {len(plan)}…', part=part)
            cond, uncond, latent, offset = WanSCAILToVideo.execute(
                positive, negative, vae, width, height, length, 1, 1.0, 0.0, 1.0, offset, ANCHOR,
                replacement_mode=replace, reference_image=picture, clip_vision_output=vision,
                pose_video=source[start:start + length], pose_video_mask=mask, reference_image_mask=reference_mask,
                previous_frames=previous).result
            samples = latent['samples']
            noise = comfy.sample.prepare_noise(samples, request['seed'] + index)

            def callback(step, x0, x, steps_total, part=part):
                torch.cuda.synchronize()
                progress(stage='generating', message=f'Generating part {part} of {len(plan)}…', step=step + 1,
                         total_steps=steps_total, part=part)
                preview.publish(x0, step + 1)
            with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_model_gpu', 'Moving video model to GPU…',
                                'generating', f'Generating part {part} of {len(plan)}…'):
                samples = comfy.sample.sample(model, noise, steps, cfg, sampling['sampler'], sampling['scheduler'],
                                              cond, uncond, samples, callback=callback, seed=request['seed'] + index,
                                              noise_mask=latent.get('noise_mask'))
            del cond, uncond, noise
            progress(stage='decoding', message=f'Decoding part {part} of {len(plan)}…', part=part)
            with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_decoder_gpu', 'Moving video decoder to GPU…',
                                'decoding', f'Decoding part {part} of {len(plan)}…'):
                pixels = vae.decode(samples)
            if pixels.ndim == 5:
                pixels = pixels.reshape(-1, *pixels.shape[-3:])
            pixels = pixels.float().cpu()
            if previous is None:
                made.append(pixels)
            else:  # the repeated anchor frames go, and the new frames match the colour of the last frame before them
                made.append(ColorTransfer.execute(pixels[ANCHOR:], previous[-1:], 'reinhard_lab', {'source_stats': 'per_frame'}, 1.0).result[0])
            previous = pixels
            del samples, latent
        del model, vae
        release()
    frames = torch.cat(made)[:total]
    if len(frames) < total:  # never: each plan covers the request
        raise RuntimeError(f'SCAIL-2 made {len(frames)} frames; expected {total}.')
    progress(peak_vram_gb=round(torch.cuda.max_memory_allocated() / GIB, 2), engine='ComfyUI', actual_steps=steps)
    return frames, None
