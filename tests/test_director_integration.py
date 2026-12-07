"""Integration test 1 (design 18.2, 19.8 step 4): the whole step graph with the real step modules, FakeLlm,
FakeJobApi (synthetic MP4s), on a 30 s music fixture and a 40 s two-speaker speech fixture (each one full mix, never
separated), to final/clean.mp4 with exact frame counts; then the resume and edit tests. No GPU, no network."""
import os
import tempfile
from pathlib import Path
TEMP = Path(__file__).resolve().parents[1] / '.engine-tests' / 'director-tests'
TEMP.mkdir(parents=True, exist_ok=True)
if 'QWEN_TEST_DATA_DIR' not in os.environ:      # one data folder for every director test module, removed at exit
    _data = tempfile.TemporaryDirectory(prefix='data-', dir=TEMP)
    os.environ['QWEN_TEST_DATA_DIR'] = _data.name
os.environ['QWEN_DATA_DIR'] = os.environ['QWEN_TEST_DATA_DIR']
import json
import re
import shutil
import unittest
import uuid
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw
from backend import common
from backend.director import pipeline, project as project_module
from backend.director.analysis import refs
from backend.director.plan import playbooks
from backend.director.project import Project
from backend.director.render import estimate, ffmpeg as ff, files, pieces, submit, wait
from backend.director.schemas import STEP_NAMES, CreateProjectBody, PartEdit
from backend.director.steps.base import Ctx
from tests.director_fakes import FakeJobApi, FakeLlm
from tests.fixtures.director.wp2.helpers import Router, http, own_key, scribe_answer, synth
from tests.test_director_plan_steps import Writer, data_of

RATE = 22050
MUSIC_SECONDS, SPEECH_SECONDS = 30.0, 40.0
MUSIC_LINES = [(1.9, 5.4), (6.3, 9.8), (10.8, 14.3), (15.6, 19.1), (20.4, 23.9), (25.0, 28.4)]
# (start, end, speaker): two people taking turns, with the pauses a cut can land in
SPEECH_TURNS = [(0.5, 4.6, 0), (5.3, 9.0, 1), (9.7, 14.2, 0), (14.9, 18.4, 1), (19.2, 23.8, 0), (24.5, 28.6, 1),
                (29.3, 33.9, 0), (34.6, 39.2, 1)]
F0 = {0: 120, 1: 210}
OK = {'verdict': 'ok', 'severity': None, 'problems': [], 'fix': ''}


def frames_of(path: Path) -> int:
    return ff.frame_count(path, 'ffmpeg')


def words_in(spans, speaker=None, per_second=2.2):
    """Scribe-like words evenly spread over each span: (text, start, end, speaker_id)."""
    out = []
    for start, end, *who in spans:
        count = max(2, int((end - start) * per_second))
        step = (end - start) / count
        for k in range(count):
            label = f'speaker_{who[0]}' if who else speaker
            out.append((f'word{len(out)}', round(start + k * step, 3), round(start + (k + 0.8) * step, 3), label))
    return out


def portrait(path: Path, color) -> Path:
    """A plain studio portrait: light background, a colored figure with a face shape."""
    picture = Image.new('RGB', (384, 512), (236, 236, 236))
    draw = ImageDraw.Draw(picture)
    draw.ellipse((132, 70, 252, 200), fill=(224, 180, 150))
    draw.rectangle((112, 210, 272, 500), fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path)
    return path


class DrawnJobs(FakeJobApi):
    """Image jobs leave a drawn figure as the job's saved picture (its status.json in the app's jobs folder)."""

    def video_path(self, job: dict) -> Path:
        return self.folder / f'{job["id"]}.png' if job['kind'] == 'image' else super().video_path(job)

    def tick(self, *_) -> None:
        super().tick()
        for job in self.jobs.values():
            if job['kind'] == 'image' and job['status'] == 'succeeded' and not self.video_path(job).is_file():
                portrait(self.video_path(job), (200, 80, 60))
                status = common.JOBS_DIR / job['id'] / 'status.json'
                status.parent.mkdir(parents=True, exist_ok=True)
                status.write_text(json.dumps({'status': 'succeeded', 'output_path': str(self.video_path(job))}),
                                  encoding='utf-8')


class Analyst:
    """FakeLlm handler: the analysis answers (voice traits, song lines, reference pictures), every planning answer
    from the WP3 Writer, and an OK verdict from every check."""

    def __init__(self, fmt: str, cast_answer: dict, verdict=None):
        self.writer = Writer(fmt, cast_answer)
        self.verdict = verdict or (lambda step, index: OK)

    def __call__(self, step, index, request):
        user = request['user']
        if step == 'voice_traits':
            ids = re.search(r'^Speakers: (.*)$', user, re.M)[1].split(', ')
            return {'speakers': [{'id': s, 'gender': 'female' if n % 2 else 'male', 'age_range': '30-40',
                                  'role': 'lead_singer' if 'song' in user.split('Kind: ')[1][:5] else 'host',
                                  'confidence': 0.9} for n, s in enumerate(ids) if s]}
        if step == 'song_lines':
            lines = re.findall(r'^(\d+) \d', user.split('Lines:', 1)[1], re.M)
            return {'lead_singers': 1, 'lines': [{'line': int(n), 'voice': 'lead', 'singer_gender': 'male',
                                                  'confidence': 0.9} for n in lines]}
        if step == 'refs_analysis':
            count = len(re.findall(r'^Image \d+:', user, re.M))
            return {'images': [{'index': n, 'kind': 'real_photo', 'look': 'short dark hair, a calm face',
                                'wardrobe': 'a plain shirt', 'show': None, 'adult': True,
                                'adult_reason': 'an adult face and build', 'count': 1} for n in range(1, count + 1)]}
        if step in ('qa', 'hard_check') or step.startswith('qa'):
            numbers = map(int, re.findall(r'^Part (\d+):', user, re.M))
            return {'parts': [{'index': n, **self.verdict(step, n)} for n in numbers]}
        return self.writer(step, index, request)


MUSIC_CAST = {'characters': [
    {'id': 'C1', 'name': 'Kai', 'kind': 'user_character', 'gender': 'male',
     'identity_marks': ['a thick dark brown beard'], 'reference': {'image_ids': ['@Kai']}},
    {'id': 'C2', 'name': 'Tal', 'kind': 'invented', 'gender': 'female', 'look': 'curly black hair'}],
    'speaker_map': {}}
SPEECH_CAST = {'characters': [
    {'id': 'C1', 'name': 'Noa', 'kind': 'user_character', 'gender': 'female', 'reference': {'image_ids': ['@Noa']},
     'voice': {'speaker': 'S1'}},
    {'id': 'C2', 'name': 'Amit', 'kind': 'user_character', 'gender': 'male', 'reference': {'image_ids': ['@Amit']},
     'voice': {'speaker': 'S2'}}],
    'speaker_map': {'S1': 'C1', 'S2': 'C2'}}


class Fixture:
    """One audio upload (the full mix), its Scribe answer, reference pictures and cast."""

    def __init__(self, folder: Path, kind: str):
        self.kind = kind
        tag = uuid.uuid4().hex
        self.upload_id = tag + '.wav'
        upload = common.AUDIO_UPLOADS_DIR / self.upload_id
        if kind == 'music':
            self.seconds = MUSIC_SECONDS
            music = synth.click_track(96, MUSIC_SECONDS, phase=0.25, sr=RATE) * 0.6
            voice = synth.speech_bursts([(s, e, 190) for s, e in MUSIC_LINES], MUSIC_SECONDS, sr=RATE)[:len(music)]
            words = words_in(MUSIC_LINES)
            names = {'Kai': (90, 60, 50)}
            cast = MUSIC_CAST
        else:
            self.seconds = SPEECH_SECONDS
            voice = synth.speech_bursts([(s, e, F0[w]) for s, e, w in SPEECH_TURNS], SPEECH_SECONDS, sr=RATE)
            music = np.zeros_like(voice)
            words = words_in(SPEECH_TURNS)
            names = {'Noa': (60, 90, 160), 'Amit': (150, 70, 60)}
            cast = SPEECH_CAST
        synth.write_wav(upload, (music + voice).astype(np.float32), RATE)
        self.scribe = scribe_answer(words)
        self.images = {}
        for n, (name, color) in enumerate(names.items()):
            image_id = f'{tag}_{n}.png'
            portrait(common.UPLOADS_DIR / image_id, color)
            self.images[name] = image_id
        text = json.dumps(cast)
        for name, image_id in self.images.items():
            text = text.replace(f'@{name}', image_id)
        self.cast = json.loads(text)

    def body(self, **options) -> CreateProjectBody:
        fmt = 'music_clip' if self.kind == 'music' else 'podcast_interview'
        brief = 'a night out in the city' if self.kind == 'music' else 'two speakers talk about their first studio'
        return CreateProjectBody.model_validate({
            'title': f'{self.kind} test', 'brief': brief, 'format': fmt,
            'audio': {'upload_id': self.upload_id, 'name': f'{self.kind}.wav', 'start': 0, 'end': self.seconds},
            'references': [{'image_id': image_id, 'name': name} for name, image_id in self.images.items()],
            'options': {'width': 448, 'height': 256, **options}})


class IntegrationCase(unittest.TestCase):
    fixtures: dict[str, Fixture] = {}

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix='integration-', dir=TEMP)
        root = Path(cls.folder.name)
        cls.fixtures = {kind: Fixture(root, kind) for kind in ('music', 'speech')}

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        pipeline.use_stubs(False)
        self.root = Path(tempfile.mkdtemp(prefix='case-', dir=self.folder.name))
        self.addCleanup(shutil.rmtree, self.root, True)
        project_module.ROOT = self.root / 'director'
        self.addCleanup(setattr, project_module, 'ROOT', None)
        self.jobs = FakeJobApi(self.root / 'renders-out', videos=True)
        self.events = []
        self.runs: dict[str, int] = {}
        face = lambda path: {'width': 384, 'height': 512, 'faces': [{'box': [132, 70, 120, 130], 'gender': None,
                                                                     'gender_score': None}]}
        for target, name, value in (
                (submit, 'videos_dir', lambda: self.root / 'videos'),
                (estimate, 'speed_file', lambda: self.root / '.speed.json'),
                (wait, 'sleep', lambda seconds: self.jobs.tick()),
                (refs, 'faces', face), (refs, 'embedding', lambda path: None)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        key = own_key()
        key.start()
        self.addCleanup(key.stop)
        for name, step in pipeline.STEPS.items():       # counts the real runs of every step
            patcher = patch.object(step, 'run', self.counted(name, step.run))
            patcher.start()
            self.addCleanup(patcher.stop)

    def counted(self, name, run):
        def wrapper(p, ctx):
            self.runs[name] = self.runs.get(name, 0) + 1
            return run(p, ctx)
        return wrapper

    def make(self, kind: str, **options) -> tuple[Project, Fixture]:
        fixture = self.fixtures[kind]
        return Project.create(fixture.body(**options)), fixture

    def ctx(self, fixture: Fixture, llm=None, cancelled=lambda: False) -> Ctx:
        llm = llm or FakeLlm(handler=Analyst('music_clip' if fixture.kind == 'music' else 'podcast_interview',
                                             fixture.cast))
        self.llm = llm
        ctx = Ctx(llm=llm, jobs=self.jobs, log=self.events.append, clock=lambda: self.jobs.now, cancelled=cancelled)
        ctx.sleep = lambda seconds: self.jobs.tick()
        return ctx

    def run_pipeline(self, p: Project, fixture: Fixture, **kwargs) -> str:
        self.router = Router([('POST', '/v1/speech-to-text', fixture.scribe)])
        with http(self.router):
            return pipeline.run(p, self.ctx(fixture, **kwargs))

    def assert_full_mix(self, p: Project) -> None:
        """Every step used the full mix: one Scribe pass on audio/source.wav, no separated track anywhere."""
        sent = self.router.calls('/v1/speech-to-text')
        self.assertTrue(sent)
        self.assertTrue(all(b'filename="source.wav"' in r.read() for r in sent))
        self.assertEqual(p.read('analysis/words.json')['source'], 'mix')
        names = {f.name.lower() for f in p.folder.rglob('*')}
        self.assertFalse(names & {'stems', 'stems.json', 'vocals.wav', 'music.wav'}, 'a separated track was written')
        self.assertNotIn('stems', p.manifest().steps)

    def takes(self, p: Project) -> dict[int, list[dict]]:
        return {int(k): v for k, v in p.takes().items()}

    def assert_film(self, p: Project, fixture: Fixture) -> None:
        states = pipeline.status(p)
        self.assertTrue(all(s in ('done', 'skipped') for s in states.values()), states)
        grid = p.read('plan/grid.json')['parts']
        keep = sum(part['keep'] for part in grid)
        self.assertEqual(keep, round(fixture.seconds * 24))
        film = p.path('final/clean.mp4')
        self.assertEqual(frames_of(film), keep)
        self.assertEqual(p.read('final/final.json')['frames'], keep)
        media = ff.probe(film)
        self.assertEqual((media['width'], media['height'], media['has_audio']), (448, 256, True))
        self.assertAlmostEqual(media['audio_seconds'], keep / 24, delta=0.05)
        chosen = files.takes(p)
        self.assertEqual(sorted(int(k) for k in chosen), [part['index'] for part in grid])
        for history in chosen.values():
            self.assertEqual(sum(1 for t in history if t.get('chosen')), 1)

    def failure(self, p: Project) -> str:
        bad = {n: s for n, s in p.manifest().steps.items() if s.state == 'failed'}
        return json.dumps({n: s.error for n, s in bad.items()}) + '\n' + '\n'.join(
            str(e)[:400] for e in self.events if e.get('type') not in ('step', 'llm')) + '\n' + json.dumps(p.takes())[:3000]

    def take_report(self, p: Project) -> str:
        return json.dumps({k: [(t['take'], t['status'], t.get('reason'), t.get('checks'), (t.get('qa') or {}).get('problems'))
                               for t in v] for k, v in p.takes().items()}, default=str)[:4000]


class EndToEndTests(IntegrationCase):
    def test_music_clip_to_the_film(self):
        p, fixture = self.make('music')
        self.assertEqual(self.run_pipeline(p, fixture), 'done', self.failure(p))
        self.assert_film(p, fixture)
        script = p.read('plan/script.json')['parts']
        engines = {part['engine'] for part in script}
        self.assertEqual(engines, {'ref2va', 't2v'})
        self.assert_full_mix(p)
        self.assertAlmostEqual(p.read('analysis/beats.json')['bpm'], 96.0, delta=0.1)   # the beat of the full mix
        for part in script:
            self.assertEqual(part['audio_source'].split(':')[0], 'speaker' if part['lipsync'] else 'music')
        kinds = {self.jobs.jobs[t['job_id']]['kind'] for h in self.takes(p).values() for t in h}
        self.assertEqual(kinds, {'multi-reference', 'video'})
        self.assertEqual(len(self.jobs.order), len(script), self.take_report(p))   # one take per part

    def test_created_characters_from_a_photo_and_an_invented_one_to_the_film(self):
        self.jobs = DrawnJobs(self.root / 'renders-out', videos=True)
        p, fixture = self.make('music', create_characters=True, character_style='anime')
        self.assertEqual(self.run_pipeline(p, fixture), 'done', self.failure(p))
        self.addCleanup(lambda: [shutil.rmtree(common.JOBS_DIR / i, True) for i in self.jobs.jobs])
        self.assert_film(p, fixture)
        designs = p.read('plan/designs.json')['characters']
        self.assertEqual(sorted(designs), ['C1', 'C2'])
        kai = [self.jobs.jobs[j]['request'] for j in designs['C1']['jobs']]
        self.assertTrue(all(r['images'] == [fixture.images['Kai']] and 'anime' in r['prompt'] for r in kai))
        self.assertTrue(all(self.jobs.jobs[j]['request']['images'] == [] for j in designs['C2']['jobs']))
        design_pick = {c['attachments'][-1] for c in self.llm.calls('design')}
        self.assertEqual(design_pick, {'photo', 'design 4'})
        from backend.director.plan import store
        cast = store.cast_of(p)
        self.assertEqual([c.reference.image_ids for c in cast.characters],
                         [[f'design:{designs[c]["picked"]["job_id"]}'] for c in ('C1', 'C2')])
        self.assertEqual([c.reference.stamp for c in cast.characters], [1, 2])
        from backend.director.plan.stepkit import ANIME
        self.assertTrue(all(part['writer_prompt'].endswith(ANIME) for part in p.read('plan/script.json')['parts']))
        refs = [t for h in self.takes(p).values() for t in h if self.jobs.jobs[t['job_id']]['kind'] == 'multi-reference']
        self.assertTrue(refs)
        self.assertTrue(all(f.startswith('refs/lineup_') for t in refs for f in t['ref_files']), refs[0])

    def test_two_speaker_podcast_to_the_film(self):
        p, fixture = self.make('speech')
        self.assertEqual(self.run_pipeline(p, fixture), 'done', self.failure(p))
        self.assert_film(p, fixture)
        speakers = p.read('analysis/speakers.json')['speakers']
        self.assertEqual(len(speakers), 2)
        script = p.read('plan/script.json')['parts']
        lip = [part for part in script if part.get('lipsync')]
        self.assertTrue(lip)
        self.assertTrue(all(part['audio_source'].startswith('speaker:S') for part in lip))
        self.assert_full_mix(p)
        turns = p.read('analysis/speakers.json')['turns']
        grid = {g['index']: g for g in p.read('plan/grid.json')['parts']}
        from backend.director.schemas import GridPart
        for part in lip:                          # every word of the other speaker inside the piece is lowered
            gpart = GridPart.model_validate(grid[part['index']])
            speaker = part['audio_source'].split(':', 1)[1]
            low = pieces.lowered_spans(p, gpart, part['audio_source'])
            start, length = gpart.first_frame / 24, gpart.render / 24
            for turn in (t for t in turns if t['speaker'] != speaker):
                a, b = max(0.0, turn['start'] - start), min(length, turn['end'] - start)
                if b > a:
                    self.assertTrue(any(s <= a + 1e-3 and b <= e + 1e-3 for s, e in low), (part['index'], turn))
        self.assertEqual(len(self.jobs.order), len(script), self.take_report(p))


class RunnerTests(IntegrationCase):
    def test_the_runner_thread_takes_the_project_to_done_and_render_again_adds_one_take(self):
        from backend.director import runner
        p, fixture = self.make('music')
        runner.CTX_FACTORY = lambda project: self.ctx(fixture)
        self.addCleanup(setattr, runner, 'CTX_FACTORY', None)
        router = Router([('POST', '/v1/speech-to-text', fixture.scribe)])
        with http(router):
            self.assertTrue(runner.start(p.id))
            runner.wait(p.id, 300)
            self.assertEqual(p.manifest().state, 'done', self.failure(p))
            self.assert_film(p, fixture)
            counts = {i: len(h) for i, h in self.takes(p).items()}
            p.update_state(lambda s: {**s, 'rerender': {'0': {'at': 1.0, 'reason': None}}})
            self.assertTrue(runner.start(p.id))
            runner.wait(p.id, 300)
        self.assertEqual(p.manifest().state, 'done', self.failure(p))
        after = {i: len(h) for i, h in self.takes(p).items()}
        self.assertEqual({i: after[i] - counts[i] for i in counts if after[i] != counts[i]}, {0: 1})
        self.assertEqual(self.takes(p)[0][-1]['reason'], 'user')
        self.assert_film(p, fixture)


class ResumeTests(IntegrationCase):
    def test_a_crash_after_each_step_resumes_without_running_done_steps_or_submitting_twice(self):
        p, fixture = self.make('music')
        crashed = set()
        for name in STEP_NAMES:
            step = pipeline.STEPS[name]
            inner = step.run

            def crash(project, ctx, name=name, inner=inner):
                result = inner(project, ctx)
                if name not in crashed:
                    crashed.add(name)
                    raise RuntimeError(f'killed after {name}')
                return result
            patcher = patch.object(step, 'run', crash)
            patcher.start()
            self.addCleanup(patcher.stop)
        outcomes = []
        for _ in range(len(STEP_NAMES) + 1):
            outcome = self.run_pipeline(p, fixture)
            outcomes.append(outcome)
            if outcome == 'done':
                break
        self.assertEqual(outcomes[-1], 'done', outcomes)
        self.assert_film(p, fixture)
        applied = [n for n in STEP_NAMES if pipeline.status(p)[n] == 'done']
        for name in applied:
            # each step ran twice (the killed run and the run after it), never a third time
            self.assertEqual(self.runs.get(name), 2, (name, self.runs))
        parts = len(p.read('plan/grid.json')['parts'])
        self.assertEqual(len(self.jobs.order), parts)                 # no job submitted twice

    def test_a_second_run_skips_every_done_step(self):
        p, fixture = self.make('speech')
        self.assertEqual(self.run_pipeline(p, fixture), 'done')
        before = dict(self.runs)
        submitted = len(self.jobs.order)
        self.assertEqual(self.run_pipeline(p, fixture), 'done')
        self.assertEqual(self.runs, before)
        self.assertEqual(len(self.jobs.order), submitted)


class EditTests(IntegrationCase):
    def test_a_prompt_edit_with_render_again_renders_only_that_part(self):
        p, fixture = self.make('music')
        self.assertEqual(self.run_pipeline(p, fixture), 'done')
        counts = {i: len(h) for i, h in self.takes(p).items()}
        target = sorted(counts)[1]
        old = next(part for part in p.read('plan/script.json')['parts'] if part['index'] == target)
        new_prompt = old['writer_prompt'].replace('soft light', 'warm lamp light', 1)
        self.assertNotEqual(new_prompt, old['writer_prompt'])
        p.update_edits(lambda edits, extra: edits.parts.__setitem__(str(target), PartEdit(writer_prompt=new_prompt)))
        p.update_state(lambda s: {**s, 'rerender': {str(target): {'at': 1.0, 'reason': None}}})
        writes = self.runs.get('write', 0)
        self.assertEqual(pipeline.run(p, self.ctx(fixture), force=('render',)), 'done')
        after = {i: len(h) for i, h in self.takes(p).items()}
        self.assertEqual({i: after[i] - counts[i] for i in counts if after[i] != counts[i]}, {target: 1})
        newest = self.takes(p)[target][-1]
        self.assertIn('warm lamp light', self.jobs.jobs[newest['job_id']]['request']['prompt'])
        self.assertEqual(self.runs.get('write', 0), writes)          # the edit never re-ran the writer
        self.assertEqual(p.state().get('rerender'), {})
        self.assert_film(p, fixture)

    def test_a_note_on_one_part_rewrites_only_that_part_and_keeps_every_take(self):
        from backend.director import runner
        p, fixture = self.make('speech')
        self.assertEqual(self.run_pipeline(p, fixture), 'done')
        before = {part['index']: part['final_prompt_hash'] for part in p.read('plan/script.json')['parts']}
        submitted, writes = len(self.jobs.order), self.runs.get('write', 0)
        target = sorted(before)[2]
        analyst = Analyst('podcast_interview', fixture.cast)

        def laughing(step, index, request):
            answer = analyst(step, index, request)
            if step == 'fix':
                for part in answer['parts']:
                    part['prompt'] = part['prompt'].replace('soft light', 'warm light')
            return answer
        done = runner.rewrite_parts(p, self.ctx(fixture, llm=FakeLlm(handler=laughing)), [target],
                                    'Show the two of them laughing.')
        self.assertEqual(done, [target])
        fixes = self.llm.calls('fix')
        self.assertIn('Show the two of them laughing.', fixes[0]['user'])
        self.assertEqual([part['index'] for c in fixes for part in data_of(c)['parts']], [target])
        after = {part['index']: part['final_prompt_hash'] for part in p.read('plan/script.json')['parts']}
        self.assertEqual([i for i in before if before[i] != after[i]], [target])
        self.assertEqual(self.run_pipeline(p, fixture), 'done')
        self.assertEqual(self.runs.get('write', 0), writes)          # the rewrite never re-ran the writer
        self.assertEqual(len(self.jobs.order), submitted)            # a finished take stays until Render again
        self.assert_film(p, fixture)

    def test_a_playbook_change_shows_plan_out_of_date_without_rewriting(self):
        p, fixture = self.make('music')
        self.assertEqual(self.run_pipeline(p, fixture), 'done')
        writes, submitted = self.runs.get('write', 0), len(self.jobs.order)
        real = playbooks._read

        def newer(name):
            config, sections = real(name)
            return ({**config, 'version': config['version'] + 1} if name == 'music_clip' else config), sections
        with patch.object(playbooks, '_read', newer):
            self.assertEqual(self.run_pipeline(p, fixture), 'done')
        held = p.state().get('held') or {}
        self.assertTrue({'story', 'write'} & set(held), held)
        self.assertEqual(self.runs.get('write', 0), writes)
        self.assertEqual(len(self.jobs.order), submitted)


if __name__ == '__main__':
    unittest.main()
