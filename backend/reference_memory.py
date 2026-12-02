"""Include H3 reference tokens in ComfyUI's working-memory estimate."""
from math import prod


def reference_latent_elements(conditioning):
    # ComfyUI's base estimate sees the output's packed video/audio length only.
    # H3 also attends to every reference frame and guide frame at every step.
    maximum = 0
    for _, info in conditioning:
        seen = set()
        count = 0
        for key in ('minimax_refs', 'minimax_keyframes'):
            for item in info.get(key) or []:
                for name in ('latent', 'audio_latent'):
                    tensor = item.get(name)
                    if tensor is not None and id(tensor) not in seen:
                        seen.add(id(tensor))
                        count += prod(tensor.shape[1:])
        maximum = max(maximum, count)
    return maximum


def account_for_reference_memory(model, conditioning):
    elements = reference_latent_elements(conditioning)
    if not elements:
        return 0
    original = model.memory_required

    def memory_required(input_shape, cond_shapes=None):
        shapes = cond_shapes or {}
        # Use the same upstream formula and dtype, with references packed in the
        # same units as the output. This does not change or downsize any inputs.
        reference_shape = [input_shape[0], 1, elements]
        return original(input_shape, shapes) + original(reference_shape, {})

    model.memory_required = memory_required
    return elements


# The working memory measured for a sampling, by model and token count, so the next job of the same shape plans
# with it. ComfyUI's estimate for the first part of a job was 9.29 GB against 5.47 GB measured (2026-12-02); with
# the estimate, 9 GB of weights stayed in RAM although they fit on the GPU.
MEASURED_MARGIN_GB = 2.0


def _measured_path():
    from .common import DATA_DIR
    return DATA_DIR / 'video-working-memory.json'


def measured_key(model_id, packed_elements, reference_elements):
    return f'{model_id}|{packed_elements}|{reference_elements}'


def recall_working_memory(key):
    """The measured working memory for this shape plus a margin, in GB, or None when it was never measured."""
    import json
    try:
        value = json.loads(_measured_path().read_text(encoding='utf-8')).get(key)
    except (OSError, ValueError):
        return None
    return round(float(value) + MEASURED_MARGIN_GB, 2) if value else None


def remember_working_memory(key, gb):
    import json
    from .common import write_json
    path = _measured_path()
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        saved = {}
    if gb > 0 and gb > float(saved.get(key) or 0):
        saved[key] = round(float(gb), 2)
        write_json(path, saved)
