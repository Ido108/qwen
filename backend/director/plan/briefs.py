"""The system and user text of every planning LLM call: the playbook sections, the content level, the task, and a
DATA block with the artifacts and the pending notes. The answer schema goes to LlmClient.call_json separately."""
from __future__ import annotations
import json
from .playbooks import Playbook

LEVEL_TEXT = {
    'clean': 'Content level: clean. No innuendo at all; kisses and hugs are allowed.',
    'implied': ('Content level: implied. Innuendo the way a TV cartoon does it (blushing, heart eyes, a cutaway to '
                'fireworks or a window light going off, a bed or tent rocking with hearts, silhouettes behind a frosted '
                'door, bodies under a blanket, shoulders-up framing). Undressed shots chest-up or tighter with a towel, '
                'a blanket or loose shorts. Never crotch, hip or butt framing. Nobody in the background of an intimate '
                'shot.'),
    'bold': ('Content level: bold. Lines about the act are shown implied by framing (shoulders-up in bed, sweaty faces, '
             'cropped close-ups, a cutaway on the climax), always inside the hard limits.'),
}
WRITE_SECTIONS = ('Role', 'What this format is', 'Story and structure', 'Shots', 'Cast, voices and lip sync',
                  'Prompt format', 'Hard limits', 'Checklist')
JSON_ONLY = 'Return ONLY one JSON object that matches the schema. No other text.'


def _data(obj) -> str:
    return 'DATA:\n' + json.dumps(obj, ensure_ascii=False, indent=1)


def _notes(notes: list[str]) -> dict:
    return {'notes_from_the_user': notes} if notes else {}


def classify(pb: Playbook, data: dict) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role'), (
        'Task: decide which kind of piece this is from the content and the brief. Formats: music_clip (a song), '
        'podcast_interview (a podcast or an interview), dialogue_scene (people talking: a sketch, a phone call, news, '
        'a trailer), cartoon_scene (a cartoon, also an episode of a known show), story_ad (a story or an ad told by a '
        'narration). Give your confidence (0 to 1), why in one sentence, and the main language code.'), JSON_ONLY])
    return system, _data(data)


def structure(pb: Playbook, data: dict, issues: list[str] = ()) -> tuple[str, str]:
    labels = ('intro, verse, pre_chorus, chorus, bridge, solo, instrumental, outro' if pb.name == 'music_clip'
              else 'act' if pb.name == 'story_ad' else 'segment')
    system = '\n\n'.join([pb.section('Role', 'What this format is'), (
        f'Task: split the piece into its sections, with the labels {labels}. The sections are contiguous, start at 0, '
        'end at the duration and cover the whole audio. Use the lyric tags when given, the gaps between words and the '
        'loudness. Add the story beats (a moment and what happens) and the hooks (the strongest lines, by topic, never '
        'quoted).'), JSON_ONLY])
    if issues:
        data = {**data, 'your_last_answer_had_these_problems': list(issues)}
    return system, _data(data)


def cast(pb: Playbook, data: dict) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role', 'What this format is', 'Cast, voices and lip sync', 'Hard limits'), (
        'Task: decide the cast. Every voice that is a character on screen or a narrator becomes a character with an id '
        'C1, C2, ... in order of importance. Use the brief, the names said in the audio, the voice traits and the '
        'reference images. A reference image with a People match is that real person (kind real_person). A known show '
        'character keeps its show look in words (kind cartoon). An unknown voice becomes an invented character whose '
        'gender and look follow the lines. A narrator with no reference image is on_screen false; a character with a reference image is on screen. Every character is an adult. Map every '
        'speaker id to its character in speaker_map; backing vocals map "choir" to "group". Give a confidence and why '
        'for each character. identity_marks are the 1 or 2 visible features that must never be lost (a beard, a '
        'mustache, a hair color).'), JSON_ONLY])
    return system, _data(data)


def script_write(pb: Playbook, data: dict) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role', 'What this format is', 'Hard limits'), '## Script\n' +
                          pb.sections.get('Script', ''), JSON_ONLY])
    return system, _data(data)


def voice_cast(pb: Playbook, data: dict) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role'), (
        'Task: give each speaking character one voice from the list of voice names, by gender, age and tone. Use a '
        'voice once only, unless there are more characters than voices.'), JSON_ONLY])
    return system, _data(data)


def design_pick(pb: Playbook, data: dict) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role', 'What this format is'), (
        'Task: the pictures are numbered character designs. For each character pick the design that fits the brief and '
        'the style best: one character only, clearly an adult, no text, on style with the others.'
        + (' Pick the design that is most on style AND looks most like the person in the photo: the same face shape, '
           'hair, skin tone, age, body type and marks.' if data.get('photo') else '')), JSON_ONLY])
    return system, _data(data)


def coverage_music(pb: Playbook, data: dict, notes: list[str]) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role', 'What this format is', 'Story and structure', 'Shots'), (
        'Task: plan each part of the song. For every part give the number of shots inside the allowed range, a '
        'line_plan with one short phrase per shot in the order of the lines ("lead: Kai alone ...", "choir: group ..."), '
        'a setting that follows the meaning of its lines, solo (a solo moment) and back_and_forth.'), JSON_ONLY])
    return system, _data({**data, **_notes(notes)})


def coverage_speech(pb: Playbook, data: dict, notes: list[str], issues: list[str] = ()) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role', 'What this format is', 'Story and structure', 'Shots'), (
        'Task: plan the camera coverage of the whole piece. Stage first: blocking (one line per person: place, posture, '
        'whom they face). Then the setups: code, location, shot size, angle, lens, move and which character ids are '
        'visible. Then an ordered shot list for the whole piece: each shot a setup and its start in seconds. A shot '
        'starts only at a cut candidate or at a line start; the first shot starts at 0. Shots last 2.5 to 10 seconds.'),
        JSON_ONLY])
    if issues:
        data = {**data, 'your_last_answer_had_these_problems': list(issues)}
    return system, _data({**data, **_notes(notes)})


def story(pb: Playbook, data: dict, notes: list[str]) -> tuple[str, str]:
    system = '\n\n'.join([pb.section('Role', 'What this format is', 'Story and structure', 'Hard limits'), (
        'Task: decide the story of the whole piece once, before the shots are written. Give the arc in one sentence, '
        'the peak parts, and for every part one idea and one setting. Neighboring parts are never in the same place. '
        'Ideas show what the lines are about, by meaning, never quoted.'), JSON_ONLY])
    return system, _data({**data, **_notes(notes)})


def write(pb: Playbook, level: str, data: dict, notes: list[str]) -> tuple[str, str]:
    system = '\n\n'.join([pb.section(*WRITE_SECTIONS), LEVEL_TEXT[level], (
        'Task: write the prompt of every part in `parts`. Keep each part inside its story idea and setting. Parts in '
        '`fixed` are already written; never change them, only stay consistent with them. Return every part of `parts` '
        'with its index, shots, setting, solo, tropes, back_and_forth, line_plan, lipsync (the given lip-sync '
        'character id or null), idea and prompt.'), JSON_ONLY])
    return system, _data({**data, **_notes(notes)})


def check(pb: Playbook, level: str, data: dict, draft: list[dict], notes: list[str]) -> tuple[str, str]:
    system = '\n\n'.join([pb.section(*WRITE_SECTIONS), LEVEL_TEXT[level], (
        'Task: check and fix this draft against every rule and every item of the checklist. Return the corrected '
        'parts, all of them, in the same shape.'), JSON_ONLY])
    return system, _data({**data, 'draft': draft, **_notes(notes)})


def critic(pb: Playbook, level: str, data: dict, notes: list[str]) -> tuple[str, str]:
    limits = pb.config.get('limits', {})
    system = '\n\n'.join([pb.section(*WRITE_SECTIONS), LEVEL_TEXT[level], (
        'Task: read all the parts at once and enforce the limits across the whole piece: at most '
        f'{limits.get("crowd_parts_max")} crowd parts, {limits.get("sky_shots_max")} sky shots, '
        f'{limits.get("silhouettes_max")} silhouettes, a place at most {limits.get("place_repeat_max")} times, '
        f'back-and-forth in {limits.get("back_and_forth")} parts. Return ONLY the parts you changed (an empty list when '
        'nothing needs a change), each complete.'), JSON_ONLY])
    return system, _data({**data, **_notes(notes)})


def fix(pb: Playbook, level: str, data: dict, notes: list[str]) -> tuple[str, str]:
    system = '\n\n'.join([pb.section(*WRITE_SECTIONS), LEVEL_TEXT[level], (
        'Task: each part in `parts` has a list of problems. Fix the exact problems and keep everything else of the '
        'part. Return every part of `parts`, complete.'), JSON_ONLY])
    return system, _data({**data, **_notes(notes)})
