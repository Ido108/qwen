"""Wan Animate 2 motion transfer with the pinned ComfyUI nodes.

animate(): the character of one picture does the motion of the source video. It follows the official templates
video_wan_animate2.json (INT8 with the lightx2v step-distill LoRA) and video_wan_animate2_distilled.json: passes of
81 frames, each later pass continued from the last frame of the pass before it (WanAnimate2ToVideo continue_motion).
"""
from __future__ import annotations
import time
from .models import entry, local_path

# The negative prompt of the official templates.
NEGATIVE = ('色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，'
            '残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，'
            '三条腿，背景人很多，倒着走')
PART_FRAMES = 81  # one pass of the templates


def _grid(frames: int) -> int:
    """The smallest 4k+1 frame count that holds `frames`."""
    return 4 * ((max(frames, 1) + 2) // 4) + 1


def part_plan(total: int, part: int = PART_FRAMES) -> list[int]:
    """Frames of each pass. The first gives all its frames; each later pass starts with the last frame of the pass
    before it (dropped after decoding), so it adds one frame less than its length."""
    plan, made = [], 0
    while made < total:
        length = min(part, _grid(total - made + (1 if plan else 0)))
        made += length - (1 if plan else 0)
        plan.append(length)
    return plan


def load_loras(model, loras, progress):
    """The profile's LoRAs on the model, each at its own strength."""
    checks = []
    if loras:
        from .lora_loading import read_lora_weights, load_model_lora
    for lora_id, strength in loras:
        item = entry(lora_id)
        model, check = load_model_lora(model, read_lora_weights(local_path(item, item['files'][0])), strength, item['title'])
        checks.append({'id': item['id'], 'title': item['title'], **check})
    progress(lora_checks=checks)
    return model


def animate(request, prompt, images, progress, preview_directory=None):
    if entry(request['model_id'])['family'] == 'scail2':
        from .scail_engine import animate as scail
        return scail(request, prompt, images, progress, preview_directory)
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
    from comfy_extras.nodes_wan import WanAnimate2ToVideo, WanAnimate2Cache
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3
    from .video_timing import gpu_load_stage
    from .gpu_memory import GIB
    selected = entry(request['model_id'])
    sampling = reference_sampling(selected, request.get('quality'), request.get('steps'))
    width, height, total = request['width'], request['height'], request['frames']
    source = images['source_video']
    picture = torch.from_numpy(np.asarray(images['ref_image_1'].convert('RGB'), dtype=np.float32) / 255).unsqueeze(0)
    from .file_prefetch import prefetch
    prefetch(*(path_of(i) for i in ('wan-umt5-fp8', 'wan-clip-vision-h', 'wan21-vae', selected['id'],
                                    *(lora for lora, _ in profile_loras(sampling)))))

    with torch.no_grad():
        progress(stage='loading_encoder', message='Loading the video text encoder…')
        weights, metadata = read_weights('wan-umt5-fp8')
        weights, _ = comfy.utils.convert_old_quants(weights, model_prefix='', metadata=metadata)
        clip = comfy.sd.load_text_encoder_state_dicts([weights], clip_type=comfy.sd.CLIPType.WAN,
            model_options={'initial_device': torch.device('cpu')}, disable_dynamic=True)
        del weights, metadata

        def encode(text):
            return clip.encode_from_tokens_scheduled(clip.tokenize(text))
        with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_encoder_gpu', 'Moving text encoder to GPU…',
                            'encoding_prompt', 'Encoding prompt…'):
            progress(stage='encoding_prompt', message='Encoding prompt…')
            positive, negative, pose_text = encode(prompt), encode(NEGATIVE), encode('')
        del clip
        release()

        progress(stage='encoding_reference_image', message='Reading the character picture…')
        weights, _ = read_weights('wan-clip-vision-h')
        vision_model = comfy.clip_vision.load_clipvision_from_sd(weights)
        del weights
        vision = vision_model.encode_image(picture, crop=False)
        vision_pose = vision_model.encode_image(source[:1], crop=False)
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
            raise RuntimeError(f'{selected["title"]} is not a compatible Wan Animate 2 model.')
        model = load_loras(model, profile_loras(sampling), progress)
        model = ModelSamplingSD3().patch(model, sampling['video_shift'])[0]
        # The pose branch runs once per pass instead of on every step (WanAnimate2Cache), kept in RAM.
        model = WanAnimate2Cache.execute(model, 'cpu', 'int8').result[0]
        progress(model_format=selected['format'], model_weight_gb=round(model.model_size() / GIB, 2),
                 video_sigma_shift=sampling['video_shift'])

        plan = part_plan(total)
        steps, cfg = sampling['steps'], sampling['guidance']
        from .video_preview import LiveVideoPreview
        preview = LiveVideoPreview(preview_directory, model.model.latent_format, progress, total / 24)
        progress(preview_url=None, preview_step=0, preview_unavailable=not preview.enabled, part_count=len(plan),
                 guidance=cfg, sampler=sampling['sampler'], scheduler=sampling['scheduler'])
        made, offset, previous = [], 0, None
        torch.cuda.reset_peak_memory_stats()
        for index, length in enumerate(plan):
            part = index + 1
            progress(stage='preparing_conditioning', message=f'Preparing part {part} of {len(plan)}…', part=part)
            cond, uncond, latent, trim_latent, trim_image, offset = WanAnimate2ToVideo.execute(
                positive, negative, vae, width, height, length, 1, offset, reference_image=picture, pose_video=source,
                clip_vision_output=vision, positive_pose=pose_text, clip_vision_output_pose=vision_pose,
                continue_motion=previous).result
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
                                              cond, uncond, samples, callback=callback, seed=request['seed'] + index)
            del cond, uncond, latent, noise
            progress(stage='decoding', message=f'Decoding part {part} of {len(plan)}…', part=part)
            with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_decoder_gpu', 'Moving video decoder to GPU…',
                                'decoding', f'Decoding part {part} of {len(plan)}…'):
                pixels = vae.decode(samples[:, :, trim_latent:])
            if pixels.ndim == 5:
                pixels = pixels.reshape(-1, *pixels.shape[-3:])
            pixels = pixels.float().cpu()
            previous = pixels
            made.append(pixels[trim_image:])
            del samples
        del model, vae
        release()
    frames = torch.cat(made)[:total]
    if len(frames) < total:  # never: each plan covers the request
        raise RuntimeError(f'Wan Animate 2 made {len(frames)} frames; expected {total}.')
    progress(peak_vram_gb=round(torch.cuda.max_memory_allocated() / GIB, 2), engine='ComfyUI', actual_steps=steps)
    return frames, None
