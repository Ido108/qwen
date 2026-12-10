"""Bernini-R video editing with the pinned ComfyUI nodes.

It follows the official template video_bernini_r_video_editing.json: the edit prompt after the template's system
line for the task, BerniniConditioning with the source video and the reference pictures as in-context streams, and
two Wan 2.2 experts on one sigma schedule: the high-noise expert samples the first steps with noise, the low-noise
expert the rest without new noise. One pass (the template's is 81 frames; the page's grid gives up to 73).
"""
from __future__ import annotations
from .models import entry
from .wan_engine import NEGATIVE, _grid, load_loras

# The system line of each edit task (the template's RegexExtract list; the authors' bernini/prompt_enhancer.py).
SYSTEM = {'general': 'You are a helpful assistant specialized in video editing.',
          'propagate': 'You are a helpful assistant specialized in video editing on content propagation.',
          'reference': 'You are a helpful assistant specialized in video editing with reference.',
          'insert': 'You are a helpful assistant specialized in ads insertion.',
          'action': "You are a helpful assistant for editing. You may need to adjust the subject's action or position.",
          'style': "You are a helpful assistant for editing. You might need to adjust the video's style, lighting, colors, "
                   "textures, and the subject's pose or action."}


def edit_text(prompt: str, references: int, edit_type: str = 'auto') -> str:
    """The template joins the system line and the user's text with an empty delimiter."""
    return SYSTEM[edit_type if edit_type in SYSTEM else 'reference' if references else 'general'] + prompt


def low_expert(item: dict) -> str:
    """The low-noise expert of a high-noise checkpoint: the first file it depends on."""
    return item['dependencies'][0]


def edit(request, prompt, images, progress, preview_directory=None):
    import numpy as np
    import torch
    from .video_engine import _runtime
    from .reference_sampling import reference_sampling, profile_loras
    path_of, read_weights, release = _runtime(progress)
    import comfy.sd
    import comfy.utils
    import comfy.sample
    import comfy.samplers
    import comfy.model_management as memory
    from comfy_extras.nodes_bernini import BerniniConditioning
    from .video_timing import gpu_load_stage
    from .gpu_memory import GIB
    selected = entry(request['model_id'])
    sampling = reference_sampling(selected, request.get('quality'), request.get('steps'))
    width, height, total = request['width'], request['height'], request['frames']
    length = _grid(total)  # the model's 4k+1 grid; the source's last frame fills the frames past its end
    source = images['source_video'].float()[:total]
    source = torch.cat([source, source[-1:].expand(length - len(source), -1, -1, -1)]) if len(source) < length else source
    pictures = {f'reference_image_{i}': torch.from_numpy(np.asarray(images[key].convert('RGB'), dtype=np.float32) / 255).unsqueeze(0)
                for i, key in enumerate(sorted((k for k in images if k.startswith('ref_image_')), key=lambda k: int(k.rsplit('_', 1)[1])))}
    experts = [(selected['id'], 'high'), (low_expert(selected), 'low')]
    from .file_prefetch import prefetch
    prefetch(*(path_of(i) for i in ('wan-umt5-fp8', 'wan21-vae', selected['id'], low_expert(selected),
                                    *(lora for lora, _ in profile_loras(sampling)))))

    with torch.no_grad():
        progress(stage='loading_encoder', message='Loading the video text encoder…')
        weights, metadata = read_weights('wan-umt5-fp8')
        weights, _ = comfy.utils.convert_old_quants(weights, model_prefix='', metadata=metadata)
        clip = comfy.sd.load_text_encoder_state_dicts([weights], clip_type=comfy.sd.CLIPType.WAN,
            model_options={'initial_device': torch.device('cpu')}, disable_dynamic=True)
        del weights, metadata
        with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_encoder_gpu', 'Moving text encoder to GPU…',
                            'encoding_prompt', 'Encoding prompt…'):
            progress(stage='encoding_prompt', message='Encoding prompt…')
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(edit_text(prompt, len(pictures), request.get('edit_type') or 'auto')))
            negative = clip.encode_from_tokens_scheduled(clip.tokenize(NEGATIVE))
        del clip
        release()

        progress(stage='loading_video_vae', message='Loading the video encoder…')
        weights, _ = read_weights('wan21-vae')
        vae = comfy.sd.VAE(sd=weights)
        del weights
        progress(stage='preparing_conditioning', message='Reading the source video and the pictures…')
        positive, negative, latent = BerniniConditioning.execute(positive, negative, vae, width, height, length, 1,
                                                                 source_video=source, reference_images=pictures or None).result
        samples = latent['samples']
        noise = comfy.sample.prepare_noise(samples, request['seed'])
        steps, cfg, split = sampling['steps'], sampling['guidance'], sampling['split_step']
        progress(preview_url=None, preview_step=0, preview_unavailable=True, part_count=1, guidance=cfg,
                 sampler=sampling['sampler'], scheduler=sampling['scheduler'])
        torch.cuda.reset_peak_memory_stats()
        sigmas = None
        for model_id, expert in experts:
            item = entry(model_id)
            progress(stage='loading_model', message=f'Loading the video model ({expert} noise)…')
            weights, metadata = read_weights(model_id)
            model = comfy.sd.load_diffusion_model_state_dict(weights, model_options={'dtype': torch.bfloat16},
                                                             metadata=metadata, disable_dynamic=True)
            del weights, metadata
            if model is None:
                raise RuntimeError(f'{item["title"]} is not a compatible Bernini-R model.')
            model = load_loras(model, [(lora, strength) for lora, strength, part in expert_loras(sampling) if part == expert],
                               progress)
            if sigmas is None:  # the template's BasicScheduler reads the schedule off the low-noise expert; both match
                sigmas = comfy.samplers.calculate_sigmas(model.get_model_object('model_sampling'), sampling['scheduler'], steps).cpu()
            part = sigmas[:split + 1] if expert == 'high' else sigmas[split:]

            def callback(step, x0, x, steps_total, offset=0 if expert == 'high' else split):
                torch.cuda.synchronize()
                progress(stage='generating', message='Generating…', step=offset + step + 1, total_steps=steps)
            with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_model_gpu', 'Moving video model to GPU…',
                                'generating', 'Generating…'):
                # the low-noise expert continues the same latent: no new noise (the template's add_noise off)
                samples = comfy.sample.sample(model, noise if expert == 'high' else torch.zeros_like(samples), steps, cfg, sampling['sampler'], sampling['scheduler'],
                                              positive, negative, samples, sigmas=part, callback=callback,
                                              seed=request['seed'])
            del model
            release()
        progress(stage='decoding', message='Decoding…')
        with gpu_load_stage(memory, progress, torch.cuda.synchronize, 'loading_decoder_gpu', 'Moving video decoder to GPU…',
                            'decoding', 'Decoding…'):
            pixels = vae.decode(samples)
        if pixels.ndim == 5:
            pixels = pixels.reshape(-1, *pixels.shape[-3:])
        frames = pixels.float().cpu()[:total]
        del vae, samples
        release()
    progress(peak_vram_gb=round(torch.cuda.max_memory_allocated() / GIB, 2), engine='ComfyUI', actual_steps=steps)
    return frames, None


def expert_loras(profile):
    """The profile's LoRAs with the expert each goes on: (id, strength, 'high' | 'low')."""
    return [(item['id'], float(item.get('strength', 1.0)), item['expert']) for item in profile.get('loras', [])]
