"""Translate UI person/reference tags into MiniMax H3's documented media tags."""
from __future__ import annotations

import re

TAG = re.compile(r'@(?:Person\d+|Ref\d+|Source\d+|SourceVideo)\b', re.IGNORECASE)


def reference_instructions(request: dict, *, replacement=False) -> str:
    """Resolve optional user instructions without losing structured selections."""
    field = 'replacement_prompt' if replacement else 'prompt'
    context = {**request, 'person_assignments': {}}
    if request['workflow'] == 'crossview' and not replacement:
        context['reference_images'] = []
        context['reference_people'] = []
    return render_reference_prompt((request.get(field) or '').strip(), context, include_groups=False)


def build_reference_prompt(request: dict, instructions: str | None = None, *, replacement=False) -> str:
    """Compile every workflow from controls; text is only an optional addition.

    Append person choices after enhancement so local and remote enhancement cannot
    drop the selected identities or people marked Keep.
    """
    workflow = 'faceswap' if replacement else request['workflow']
    if workflow == 'animate':
        return animate_prompt((request.get('prompt') or '') if instructions is None else instructions)
    if workflow == 'edit':  # Bernini-R reads the edit as plain text; it has no @ tags
        return re.sub(r'[ \t]{2,}', ' ', TAG.sub('', (request.get('prompt') or '') if instructions is None else instructions)).strip()
    if workflow == 'faceswap' and request.get('replace_mode') == 'character' and single_identity(request):
        return character_swap_prompt(request, reference_instructions(request, replacement=replacement) if instructions is None else instructions.strip())
    if workflow == 'faceswap' and single_identity(request):
        # The FaceSwap LoRA author's workflows send only the trigger word. With the
        # longer identity text the swap faded back to the source face mid-shot and
        # <Picture 1> appeared as a shot of its own (measured 2026-10-30).
        extra = reference_instructions(request, replacement=replacement) if instructions is None else instructions.strip()
        return 'Faceswap' + ('\n\n' + extra if extra else '')
    if workflow == 'faceswap':
        base = ('Faceswap. Change only the selected identities in <Video 1>. '
                'Preserve the source actions, expressions, motion, clothing, timing, '
                'camera, lighting and background throughout the video.')
        if not request.get('reference_images'):
            raise ValueError('Add a reference image for subject replacement.')
        if not request.get('person_assignments'):
            if request.get('reference_people'):
                pictures=group_pictures(request['reference_people'][0],request['reference_images'])
                base += f' Replace the main person with the identity in {pictures}. Keep all other people unchanged.'
            else:
                base += (' Replace the main person with the identity in <Picture 1>. '
                         'Use additional reference images as views of that same identity. '
                         'Keep all other people unchanged.')
        elif not any(request['person_assignments'].values()):
            raise ValueError('Choose a reference image for at least one detected person.')
    elif workflow == 'crossview':
        # The CrossView LoRA was trained with the single caption 'crossview' and no scene description (its workflow
        # README); the user's own text, if any, follows it.
        extra = reference_instructions(request, replacement=replacement) if instructions is None else instructions.strip()
        return 'crossview' + ('\n\n' + extra if extra else '')
    elif reference_edit(request):
        return reference_edit_prompt(request, reference_instructions(request) if instructions is None else instructions.strip())
    else:
        base = ('Follow the movement, actions, camera and timing of <Video 1>. '
                'Use the supplied reference images to guide the subjects and keep '
                'their appearance consistent throughout the video.')
    extra = reference_instructions(request, replacement=replacement) if instructions is None else instructions.strip()
    if extra:
        base += '\n\nAdditional instructions: ' + extra
    if workflow == 'faceswap':
        base += '\n\nThe selected person assignments take priority over any conflicting identity instructions.'
        base += (' Scene preservation takes priority over any conflicting additional instructions: '
                 'retain the exact source camera angle, camera movement, framing, perspective, '
                 'shot boundaries, subject positions and background. Do not introduce a new '
                 'viewpoint, zoom, pan, crop, cut or camera motion. Change identities only.')
        return render_reference_prompt(base, request)
    return render_reference_prompt(base,request) if workflow=='reference' else base


ANIMATE_DEFAULT = ('Character Description: the character in the reference picture, with the same face, hair, body and clothing.\n'
                   'Background description: the background of the reference picture.')


def animate_prompt(text: str) -> str:
    """Wan Animate 2 reads a description of the character and the background (official template). The page's @ tags
    name nothing this model reads, so they are dropped."""
    text = re.sub(r'[ \t]{2,}', ' ', TAG.sub('', text)).strip()
    return text or ANIMATE_DEFAULT


def reference_edit(request: dict) -> bool:
    """Reference-guided with one reference identity and no person choices: the main person of the source video
    becomes that identity."""
    groups = request.get('reference_people') or []
    return (request['workflow'] == 'reference' and bool(request.get('reference_images'))
            and not request.get('person_assignments') and (len(groups) == 1 or not groups and len(request['reference_images']) == 1))


def reference_edit_prompt(request: dict, extra: str = '') -> str:
    """The MiniMax H3 Ref2VA prompt structure for editing a source video (VIDEO_PROMPT_WRITING_GUIDE_ref_en.md: six
    sections, a [video editing] summary that starts "The target video is an edited version of <Video 1>.", and an
    attribute_transfer subject whose appearance comes from a picture and whose motion comes from the video). The
    earlier text ("Follow the movement ... of <Video 1>. Use the supplied reference images to guide the subjects")
    reads as reference generation, and the model kept the source person (face likeness 0.198, 2026-12-02)."""
    groups = request.get('reference_people') or []
    images = request['reference_images']
    pictures = group_pictures(groups[0], images) if groups else '<Picture 1>'
    views = ' (different views of the same identity)' if ' and ' in pictures else ''
    audio = bool(request.get('source_audio', True))
    lines = ['subject_definitions:',
             f'<Subject 1> is the person whose face, hair and identity come from {pictures}{views}, and whose motion, '
             'pose, expressions and position come from the main person in <Video 1>.',
             '<Video 1> is the source video that is edited; it gives the camera, framing, shots, timing, background, '
             'lighting and every other person.']
    if audio:
        lines.append('<Audio 1> is the original soundtrack of <Video 1>.')
    lines += ['', 'summary:',
              f"[video editing{' + audio reuse' if audio else ''}] The target video is an edited version of <Video 1>. "
              'The main person in <Video 1> is replaced by <Subject 1>, who performs the same actions at the same moments.',
              '', 'retention_analysis:',
              f'<Subject 1> (appears in every shot): attribute_transfer - the face, hair and identity from {pictures} are '
              'transferred to the main person of <Video 1>; motion, pose, expressions and timing follow <Video 1>.',
              '<Video 1> (camera, shots, timing and background): fully_preserved - the camera angle and movement, '
              'framing, cut timing, background, lighting, clothing and other people are kept.']
    if audio:
        lines.append('<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the audio track of the target video.')
    lines += ['', 'detailed_description:',
              'The target video follows <Video 1> frame for frame, with the same shots, camera movement, timing, '
              'background and lighting, and <Subject 1> in place of the main person.' + (' ' + extra if extra else ''),
              '', 'overall_soundscape:', 'The original sound of <Video 1>.' if audio else 'N/A',
              '', 'non_diegetic_music:', 'N/A']
    return '\n'.join(lines)


def character_swap_prompt(request: dict, extra: str = '') -> str:
    """The Character Swap LoRA card's prompt: the person of <Video 1> becomes the character of the picture, with the
    character's face, hair and clothing, and the source performance, scene and other people stay."""
    groups = request.get('reference_people') or []
    pictures = group_pictures(groups[0], request['reference_images']) if groups else '<Picture 1>'
    text = (f'Replace the selected person in <Video 1> with the character in {pictures}. Keep the reference '
            "character's face, hair and clothing. Follow the source performance's pose, gaze, expression and movement. "
            'Preserve the scene and the other people.')
    return text + (' ' + extra if extra else '')


def single_identity(request: dict) -> bool:
    """One source person (or none detected) becomes one reference identity; nobody to keep. Source people that all
    get the same reference person count as one: the scan can find one person twice (another angle, a covered
    face), and two entries for one person sent the long identity text that makes the swap fade."""
    if not request.get('reference_images'):
        raise ValueError('Add a reference image for subject replacement.')
    assignments = request.get('person_assignments') or {}
    if assignments and not any(assignments.values()):
        raise ValueError('Choose a reference image for at least one detected person.')
    if len(set(assignments.values())) > 1:
        return False
    groups = request.get('reference_people') or []
    if assignments:
        render_reference_prompt('', request)  # validates the assignment
        chosen = next(iter(assignments.values()))
        pictures = next((person['images'] for person in groups if person['id'] == chosen), [chosen])
        # Every picture must show the chosen person; otherwise the model sees two identities.
        return set(pictures) == set(request['reference_images'])
    return len(groups) <= 1 if groups else len(request['reference_images']) == 1


def group_pictures(person:dict,images:list[str])->str:
    if any(image not in images for image in person['images']):
        raise ValueError('A person has a removed reference image. Add the image again.')
    return ' and '.join(f'<Picture {images.index(image)+1}>' for image in person['images'])


def render_reference_prompt(prompt: str, request: dict, *, include_groups=True) -> str:
    images = request.get('reference_images') or []
    people = {person['id']: person for person in (request.get('source_people') or [])}
    assignments = request.get('person_assignments') or {}
    groups=request.get('reference_people') or []
    groups_by_id={person['id']:person for person in groups}
    clip_start = float(request.get('source_start_seconds') or 0)
    def source_person(person: dict) -> str:
        location = ''
        if person.get('box'):
            x,y,w,h = person['box']
            center = x+w/2
            side = 'left' if center < 0.38 else 'right' if center > 0.62 else 'center'
            location = f' on the {side} side of the frame'
        return f'the source person first seen at {max(0,person["time"]-clip_start):.1f}s{location} in <Video 1>'
    for person_id, image_id in assignments.items():
        if person_id not in people:
            raise ValueError(f'Person {person_id} was not detected in this source segment. Scan people again.')
        if image_id is not None and image_id not in groups_by_id and image_id not in images:
            raise ValueError('A person is linked to a removed reference image. Choose a reference again.')

    def replace(match: re.Match) -> str:
        tag = match.group().lower()
        if tag == '@sourcevideo':
            return '<Video 1>'
        if tag.startswith('@ref'):
            index = int(tag[4:])
            if index < 1 or index > len(images):
                raise ValueError(f'{match.group()} has no uploaded reference image.')
            return f'<Picture {index}>'
        if tag.startswith('@person') and groups:
            index=int(tag[7:])
            if not 1<=index<=len(groups):
                raise ValueError(f'{match.group()} has no uploaded person.')
            return 'the person shown in '+group_pictures(groups[index-1],images)
        index = int(tag[7:])
        person = people.get(f'person-{index}')
        if not person:
            raise ValueError(f'{match.group()} was not detected in the source segment. Scan people again.')
        return source_person(person)

    resolved = TAG.sub(replace, prompt)
    if groups and include_groups:
        descriptions=[f'Person {index+1}: {group_pictures(person,images)} show different views of the same identity.' for index,person in enumerate(groups)]
        resolved+='\n\nReference people: '+' '.join(descriptions)+' Each person group is a separate identity. Use all images within a group together, not as separate people.'
    if not assignments:return resolved
    directions = []
    for person_id, image_id in assignments.items():
        person = people[person_id]
        location = source_person(person)
        if image_id is None:
            directions.append(f'Keep {location} unchanged.')
        else:
            pictures=group_pictures(groups_by_id[image_id],images) if image_id in groups_by_id else f'<Picture {images.index(image_id)+1}>'
            directions.append(f'Replace only {location} with the identity in {pictures}. Preserve that person\'s motion, clothing and position.')
    directions.append('Keep all other people in <Video 1> unchanged. Preserve the source video timing, camera and background.')
    return resolved.strip() + '\n\nPerson assignments: ' + ' '.join(directions)
