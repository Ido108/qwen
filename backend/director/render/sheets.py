"""The 8-frame sheet of a take for the vision check (the clip3 mt/cur sheet, design 13.2)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import ffmpeg as ff

TILE_W, TILE_H = 384, 219


def indexes(a: int, b: int) -> list[int]:
    return [round(a + (b - a - 1) * t / 7) for t in range(8)]


def qa_sheet(video: Path, a: int, b: int, keep: int, out: Path, part: int = 0, ffmpeg: str | None = None) -> Path:
    """8 frames inside the joined range [a, b), 4x2 tiles of 384x219, each labelled `part {k} @ {seconds}s` (time
    from the part start in the finished film)."""
    wanted = indexes(a, b)
    unique = sorted(set(wanted))
    select = '+'.join(rf'eq(n\,{i})' for i in unique)
    raw = ff.run(['-i', video, '-vf', f'select={select},scale={TILE_W}:{TILE_H},format=rgb24', '-fps_mode', 'passthrough',
                  '-f', 'rawvideo', '-'], ffmpeg).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, TILE_H, TILE_W, 3)
    found = dict(zip(unique, frames))
    sheet = Image.new('RGB', (TILE_W * 4, TILE_H * 2))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 20)
    except OSError:
        font = ImageFont.load_default()
    for slot, n in enumerate(wanted):
        x, y = TILE_W * (slot % 4), TILE_H * (slot // 4)
        if n in found:
            sheet.paste(Image.fromarray(found[n]), (x, y))
        seconds = (n - a) / max(1, b - a) * keep / 24
        draw.text((x + 6, y + 4), f'part {part} @ {seconds:.1f}s', font=font, fill=(255, 40, 60),
                  stroke_width=2, stroke_fill=(0, 0, 0))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.tmp.jpg')
    sheet.save(temp, quality=85)
    temp.replace(out)
    return out
