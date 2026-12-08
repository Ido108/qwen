"""The reference picture of a part (design 10.5, 12.3): one stamped lineup (clip3 lineup.py port) or separate faces."""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..plan.composer import unsung
from ..plan.parts import designed, with_pictures
from ..schemas import Cast, Character, Options, PartReference, ScriptPart
from ..steps.base import canonical_json, sha256_bytes
from .files import edits, path, project_input
from .pieces import file_hash

BACKGROUND = (250, 250, 250)
STAMP = (220, 30, 60)
FONT = Path('C:/Windows/Fonts/arialbd.ttf')
GAP, MARGIN, TOP = 50, 60, 150
FACE_SIDE = 1024
TOKEN = re.compile(r'\{(C\d+)\}')


@dataclass(frozen=True)
class CastRef:
    image: Path               # the design or photo
    real_photo: bool = False  # photos of real people are placed uncut (a face crop), never trimmed


def _font(size: int = 64):
    try:
        return ImageFont.truetype(str(FONT), size)
    except OSError:
        return ImageFont.load_default()


def flat(image: Image.Image) -> bool:
    """True when the border is one plain color; a textured backdrop (a studio photo) cannot be cut out by color."""
    a = np.asarray(image.convert('RGB')).astype(int)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return (np.abs(border - a[5, 5]).sum(-1) <= 40).mean() >= 0.95


def trimmed(image: Image.Image, height: int) -> Image.Image:
    """A design cut out of its background: border-connected background painted off-white, cropped, scaled.
    A picture on a textured backdrop keeps its backdrop whole."""
    from scipy.ndimage import label
    im = image.convert('RGB')
    a = np.asarray(im).astype(int)
    mask = np.abs(a - a[5, 5]).sum(-1) > 40
    if not mask.any() or not flat(im):
        return im.resize((round(im.width * height / im.height), height), Image.LANCZOS)
    ys, xs = np.where(mask)
    lab, _ = label(~mask)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    out = np.asarray(im).copy()
    out[np.isin(lab, list(edge))] = BACKGROUND
    im = Image.fromarray(out).crop((max(0, xs.min() - 8), max(0, ys.min() - 8),
                                    min(im.width, xs.max() + 8), min(im.height, ys.max() + 8)))
    return im.resize((round(im.width * height / im.height), height), Image.LANCZOS)


def face_crop(image: Image.Image, margin: float = 0.3) -> Image.Image:
    """The largest face with a 30% margin on every side; the whole picture when no face is found."""
    from ...reference_people import face_detector
    rgb = image.convert('RGB')
    bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
    detector = face_detector()
    detector.setInputSize((rgb.width, rgb.height))
    _, faces = detector.detect(bgr)
    if faces is None:
        return rgb
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])[:4]
    return rgb.crop((round(max(0, x - w * margin)), round(max(0, y - h * margin)),
                     round(min(rgb.width, x + w * (1 + margin))), round(min(rgb.height, y + h * (1 + margin)))))


def _cache_name(prefix: str, cast_refs: list[CastRef], extra) -> str:
    content = [[file_hash(Path(r.image)), r.real_photo] for r in cast_refs]
    return f'{prefix}_{sha256_bytes(canonical_json({"refs": content, "extra": extra}).encode())[7:19]}.png'


def lineup(cast_refs: list[CastRef], heights: list[int], stamps: list[str], logo: Path | None = None,
           folder: Path = Path('.')) -> Path:
    """<folder>/lineup_<hash>.png: the pictures bottom-aligned on off-white, each under a red stamp with its label.
    Cached by content (pictures, heights, stamps, logo), never by cast names (clip3 caching gotcha)."""
    extra = [heights, stamps, file_hash(logo) if logo else None]
    framed = []
    for ref in cast_refs:
        with Image.open(ref.image) as source:
            framed.append(not ref.real_photo and not flat(source))
    if any(framed):
        extra.append(framed)
    out = Path(folder) / _cache_name('lineup', cast_refs, extra)
    if out.is_file():
        return out
    pieces = []
    for ref, height in zip(cast_refs, heights):
        with Image.open(ref.image) as source:
            picture = face_crop(source) if ref.real_photo else source.convert('RGB')
            pieces.append(picture.resize((round(picture.width * height / picture.height), height), Image.LANCZOS)
                          if ref.real_photo else trimmed(picture, height))
    width = sum(piece.width for piece in pieces) + GAP * (len(pieces) - 1) + 2 * MARGIN
    height = max(piece.height for piece in pieces) + 2 * MARGIN
    sheet = Image.new('RGB', (max(width, 700), height + TOP), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = _font()
    x = (sheet.width - (width - 2 * MARGIN)) // 2
    for label, piece in zip(stamps, pieces):
        y = TOP + height - MARGIN - piece.height
        sheet.paste(piece, (x, y))
        w = draw.textlength(label, font=font)
        cx = x + piece.width // 2
        draw.rounded_rectangle((cx - w / 2 - 26, y - 118, cx + w / 2 + 26, y - 30), radius=22, fill=STAMP)
        draw.text((cx - w / 2, y - 112), label, font=font, fill=(255, 255, 255))
        x += piece.width + GAP
    if logo:
        with Image.open(logo) as mark:
            mark = mark.convert('RGBA')
            w = int(sheet.width * 0.9)
            mark = mark.resize((w, round(mark.height * w / mark.width)), Image.LANCZOS)
            framed = Image.new('RGB', (sheet.width, sheet.height + mark.height + 60), BACKGROUND)
            framed.paste(mark, ((sheet.width - w) // 2, 30), mark)
            framed.paste(sheet, (0, mark.height + 60))
            sheet = framed
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.tmp.png')
    sheet.save(temp)
    temp.replace(out)
    return out


def faces(cast_refs: list[CastRef], folder: Path = Path('.')) -> list[Path]:
    """<folder>/face_<hash>.png per reference: head and shoulders (crop_to_face), the longer side 1024 px."""
    from ...reference_people import crop_to_face
    paths = []
    for ref in cast_refs:
        out = Path(folder) / _cache_name('face', [ref], FACE_SIDE)
        if not out.is_file():
            with Image.open(ref.image) as source:
                face = crop_to_face(source.convert('RGB'))
                scale = FACE_SIDE / max(face.size)
                face = face.resize((round(face.width * scale), round(face.height * scale)), Image.LANCZOS)
                out.parent.mkdir(parents=True, exist_ok=True)
                temp = out.with_name(out.stem + '.tmp.png')
                face.save(temp)
                temp.replace(out)
        paths.append(out)
    return paths


def _real(character: Character) -> bool:
    return not designed(character) and (character.kind == 'real_person' or bool(character.reference.person_id))


def _image(image_id: str) -> Path:
    from ...common import resolve_image
    # design:<job id> is the picture of that image job (plan/store.py cast_of).
    return resolve_image(f'job-{image_id[7:]}.png' if image_id.startswith('design:') else image_id)


def _referenced(cast: Cast) -> dict[str, Character]:
    return {c.id: c for c in cast.characters if c.reference.image_ids and c.on_screen}


def mode_for(part: ScriptPart, cast: Cast, options: Options) -> str:
    """auto: separate faces when a real person of the part has a reference, else one lineup of the leads."""
    if part.reference:
        return part.reference.mode
    if options.reference_mode != 'auto':
        return options.reference_mode
    referenced = _referenced(cast)
    return 'separate' if any(_real(referenced[c]) for c in part.cast if c in referenced) else 'leads_lineup'


def part_reference(p, part: ScriptPart, cast: Cast, options: Options) -> PartReference:
    """The reference picture(s) of a part, written under refs/ (relative paths in `files`).
    leads_lineup: every on-screen character with a picture and a stamp number, by stamp ("1  KAI").
    part_cast_lineup: the part's referenced cast in ScriptPart.cast order, numbered 1..4.
    separate: one face per referenced character of the part, in the order of first mention, labels man/woman/person."""
    cast = with_pictures(cast, part.pictures)         # this part's own pictures of a character, if any
    mode = mode_for(part, cast, options)
    referenced = _referenced(cast)
    heights = {cid: (edit.height_px or 1000) for cid, edit in edits(p).cast.items()}
    folder = path(p, 'refs')
    if mode == 'separate':
        mentioned = list(dict.fromkeys([c for c in TOKEN.findall(part.writer_prompt) if c in part.cast] + part.cast))
        chosen = [referenced[c] for c in mentioned if c in referenced][:4]
        labels_by_image = {r.image_id: r.label for r in project_input(p).references}
        files = faces([CastRef(_image(c.reference.image_ids[0]), _real(c)) for c in chosen], folder)
        labels = [labels_by_image.get(c.reference.image_ids[0]) or
                  {'male': 'man', 'female': 'woman'}.get(c.gender, 'person') for c in chosen]
    else:
        if mode == 'leads_lineup':
            chosen = sorted((c for c in referenced.values() if c.reference.stamp is not None),
                            key=lambda c: c.reference.stamp)
            numbers = [c.reference.stamp for c in chosen]
        else:
            chosen = [referenced[c] for c in part.cast if c in referenced][:4]
            numbers = list(range(1, len(chosen) + 1))
        refs = [CastRef(_image(c.reference.image_ids[0]), _real(c)) for c in chosen]
        files = [lineup(refs, [heights.get(c.id, 1000) for c in chosen],
                        [f'{n}  {unsung(c.name, Cast(characters=[c])).upper()}' for n, c in zip(numbers, chosen)], folder=folder)] if chosen else []
        labels = ['characters'] if chosen else []
    return PartReference(mode=mode, files=[f.relative_to(Path(p.root)).as_posix() for f in files], image_labels=labels)
