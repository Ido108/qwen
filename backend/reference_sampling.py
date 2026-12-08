"""Resolve a Ref2VA checkpoint's sampling contract from the model list."""


def reference_sampling(item, quality=None, steps=None):
    if item.get('family') not in ('minimax-h3-ref2va', 'wan-animate2', 'scail2', 'bernini-r'):
        raise ValueError('Choose a MiniMax H3 Ref2VA model for this workflow.')
    defaults = item['generation_defaults']
    quality = quality or defaults['quality']
    profiles = defaults['profiles']
    if quality not in profiles:
        if item['format'] == 'GGUF':
            raise ValueError('This GGUF model is not distilled. Choose Standard quality.')
        if quality != 'turbo':
            raise ValueError('This model has no such generation mode. Choose Standard quality.')
        if 'turbo' not in profiles:
            raise ValueError('This model has no Turbo quality. Choose Standard quality.')
        raise ValueError('The selected transformer has Turbo merged. Choose Turbo or a standard model.')
    profile = dict(profiles[quality])
    profile.update(quality=quality, default_steps=profile['steps'])
    if steps is not None:
        if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 60:
            raise ValueError('Steps must be a whole number from 1 to 60.')
        profile['steps'] = steps
    return profile


def profile_loras(profile):
    """The LoRAs a profile loads, each with its strength: a list of {id, strength}, or the single lora_id at 1.0."""
    if profile.get('loras'):
        return [(item['id'], float(item.get('strength', 1.0))) for item in profile['loras']]
    return [(profile['lora_id'], 1.0)] if profile.get('lora_id') else []
