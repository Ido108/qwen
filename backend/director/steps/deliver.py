"""deliver: the film is copied into the normal videos folder with a .json next to it; final/final.json records it."""
from __future__ import annotations
import json
import shutil
import time
from pathlib import Path
from ..render import files, submit
from ..render import ffmpeg as ff
from ..render.status import chosen_takes
from .render import file_hashes


class DeliverStep:
    name = 'deliver'
    code_version = 1
    needs = ('assemble',)

    def applies(self, p) -> bool:
        return True

    def inputs(self, p) -> dict:
        return file_hashes(p, 'final/clean.mp4')

    def run(self, p, ctx) -> dict[str, Path]:
        film = files.path(p, 'final/clean.mp4')
        frames = ff.frame_count(film, ctx.ffmpeg)
        chosen = chosen_takes(p)
        takes_used = {str(i): t['take'] for i, t in sorted(chosen.items())}
        name = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(ctx.clock())) + f'_director_{p.id[-6:]}'
        folder = submit.videos_dir()
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f'{name}.mp4'
        temp = target.with_name(target.stem + '.tmp.mp4')
        shutil.copyfile(film, temp)
        temp.replace(target)
        script = files.script(p)
        side = {'project_id': p.id, 'title': files.project_input(p).title, 'parts': len(files.grid(p).parts),
                'takes_used': takes_used, 'models': sorted({t['payload']['model_id'] for t in chosen.values()}),
                'prompts': [part.final_prompt_hash for part in script.parts]}
        target.with_suffix('.json').write_text(json.dumps(side, ensure_ascii=False, indent=2), encoding='utf-8')
        final = {'path': str(film), 'frames': frames, 'seconds': round(frames / 24, 3), 'parts': side['parts'],
                 'takes_used': takes_used, 'copied_to': str(target)}
        ctx.log({'event': 'delivered', 'path': str(target), 'frames': frames})
        return {'final/final.json': files.write(p, 'final/final.json', final)}


STEP = DeliverStep()
