"""Reference pictures (design 8.7): local faces (YuNet), FairFace gender and a People match by SFace embeddings on the
CPU, then one vision LLM call for kind, look, wardrobe, show and adult."""
from __future__ import annotations
import io
import json
from pathlib import Path
import numpy as np
from ...common import DATA_DIR, resolve_image, write_json
from ...llm.api import Attachment
from ..schemas import llm_schema

SFACE_THRESHOLD = 0.363
MARGIN = 0.05
PEOPLE_FACES = DATA_DIR / 'director' / '.people_faces.json'
MAX_SIDE = 1024

DESCRIBE_SYSTEM = """You look at the reference pictures of a video project. For every picture (numbered as named) give:
index (the picture number: 1 for Image 1), kind (real_photo, drawn_character, product, place or logo), look (the people or the subject in plain words: face,
hair, build, colors), wardrobe (the clothes), show (the name of the cartoon or show when the picture is a known
character, else null), adult (false when any person in it looks under 18) with adult_reason, and count (how many
people or characters it shows). Never guess the name of a real person. Answer with JSON only."""


def faces(path: Path) -> dict:
    """{width, height, faces: [{box [x, y, w, h] in pixels, gender, gender_score}]} from the existing still-image scan."""
    from ...image_people import analyze_image
    found = analyze_image(path)
    width, height = found['width'], found['height']
    return {'width': width, 'height': height, 'faces': [
        {'box': [round(f['box'][0] * width), round(f['box'][1] * height), round(f['box'][2] * width),
                 round(f['box'][3] * height)], 'gender': f.get('gender'), 'gender_score': f.get('gender_confidence')}
        for f in found['faces']]}


def embedding(path: Path) -> list[float] | None:
    """The SFace embedding (unit length) of the largest face in the picture, None without a face."""
    import cv2
    from PIL import Image, ImageOps
    from ...reference_people import ensure_recognizer, face_detector
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert('RGB')
    photo.thumbnail((1600, 1600))
    bgr = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
    detector = face_detector()
    detector.setInputSize(photo.size)
    _, found = detector.detect(bgr)
    if found is None:
        return None
    face = max(found, key=lambda f: f[2] * f[3])
    recognizer = cv2.FaceRecognizerSF.create(str(ensure_recognizer()), '')
    vector = recognizer.feature(recognizer.alignCrop(bgr, face)).flatten().astype(np.float64)
    norm = np.linalg.norm(vector)
    return (vector / norm).tolist() if norm else None


def people_embeddings(people: list[dict]) -> dict[str, tuple[str, list[list[float]]]]:
    """{person_id: (name, [embedding per photo])}; embeddings are cached in DATA_DIR/director/.people_faces.json by
    image id (a photo without a face is cached as null)."""
    try:
        cache = json.loads(PEOPLE_FACES.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        cache = {}
    changed = False
    out = {}
    for person in people:
        vectors = []
        for image_id in person.get('image_ids', []):
            if image_id not in cache:
                try:
                    cache[image_id] = embedding(resolve_image(image_id))
                except (ValueError, OSError):
                    cache[image_id] = None
                changed = True
            if cache[image_id]:
                vectors.append(cache[image_id])
        if vectors:
            out[person['id']] = (person.get('name', ''), vectors)
    if changed:
        PEOPLE_FACES.parent.mkdir(parents=True, exist_ok=True)
        write_json(PEOPLE_FACES, cache)
    return out


def match(vector: list[float] | None, people: dict[str, tuple[str, list[list[float]]]]) -> dict | None:
    """The person whose best photo is nearest: cosine >= 0.363 (the SFace threshold) and 0.05 above the next person."""
    if not vector or not people:
        return None
    v = np.asarray(vector)
    scores = sorted(((max(float(np.dot(v, np.asarray(e))) for e in vectors), pid, name)
                     for pid, (name, vectors) in people.items()), reverse=True)
    best, pid, name = scores[0]
    second = scores[1][0] if len(scores) > 1 else -1.0
    if best < SFACE_THRESHOLD or best - second < MARGIN:
        return None
    return {'person_id': pid, 'name': name, 'cosine': round(best, 3)}


def analyze(references: list[dict], people: list[dict]) -> list[dict]:
    """The local part of refs.json per reference: image_id, faces, face_boxes, gender of the largest face and the
    People match (skipped when the page already says who it is)."""
    known = None
    out = []
    for ref in references:
        path = resolve_image(ref['image_id'])
        found = faces(path)
        largest = max(found['faces'], key=lambda f: f['box'][2] * f['box'][3], default=None)
        item = {'image_id': ref['image_id'], 'faces': len(found['faces']),
                'face_boxes': [f['box'] for f in found['faces']],
                'gender': largest['gender'] if largest and largest['gender'] else None,
                'gender_score': largest['gender_score'] if largest else None, 'person_match': None}
        if ref.get('person_id'):
            person = next((p for p in people if p['id'] == ref['person_id']), None)
            item['person_match'] = {'person_id': ref['person_id'], 'name': (person or {}).get('name', ref.get('name', '')),
                                    'cosine': 1.0}
        elif found['faces']:
            if known is None:
                known = people_embeddings(people)
            item['person_match'] = match(embedding(path), known)
        out.append(item)
    return out


def picture(path: Path) -> bytes:
    """A JPEG of at most 1024 px for the vision call."""
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert('RGB')
    photo.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    photo.save(buffer, format='JPEG', quality=88)
    return buffer.getvalue()


def describe(llm, references: list[dict], brief: str) -> dict[int, dict]:
    """One vision call (role check) over all pictures: {picture number: RefDescription dict}."""
    attachments = tuple(Attachment('image', 'image/jpeg', picture(resolve_image(r['image_id'])), f'Image {n}')
                        for n, r in enumerate(references, start=1))
    rows = [f"Image {n}: name {r.get('name') or '-'}, label {r.get('label') or '-'}, role {r.get('role_hint') or '-'}"
            for n, r in enumerate(references, start=1)]
    user = f'Brief: {brief or "(none)"}\n\n' + '\n'.join(rows)
    answer, _ = llm.call_json('check', 'refs_analysis', DESCRIBE_SYSTEM, user, llm_schema('refs_analysis'), attachments)
    return {item['index']: item for item in answer['images']}
