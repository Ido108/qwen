"""No inference: dependency, request, queue, cloud, and schedule contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from backend import models, server, cloud
from backend.ltx_settings import MultiReferenceRequest, required_ltx, media_inputs, SIGMAS, REFINE_SIGMAS


class LtxTests(unittest.TestCase):
    def test_your_audio_is_accepted_by_every_video_model(self):
        guide = 'a' * 32 + '.wav'
        for model_id, frames in (('ltx25-msr-q4_k_m', 121), ('h3-ref-turbo-int8', 124)):
            required_ltx(MultiReferenceRequest(model_id=model_id, prompt='@Image1 walks.', reference_images=['a.png'], frames=frames, audio_guide=guide))

    def test_imported_ltx_files_use_reference_adapter_without_changing_keyframe_dependencies(self):
        from backend.common import VideoRequest
        original=models.entry
        for variant in ('distilled','dev'):
            imported={**original('ltx25-msr-q4_k_m'),'id':'future-ltx-'+variant,'kind':'video','family':'ltx25',
                      'dependencies':['ltx25-gemma-int8','ltx25-video-vae','ltx25-audio-vae']+(['ltx25-distill-lora'] if variant=='dev' else [])}
            with patch.object(models,'entry',side_effect=lambda id:imported if id==imported['id'] else original(id)):
                refs=required_ltx(MultiReferenceRequest(model_id=imported['id'],prompt='@Image1 walks.',reference_images=['a.png']))
                frames=models.required_video(VideoRequest(model_id=imported['id'],prompt='A scene.',mode='image',first_frame='a.png',frames=121,width=768,height=448))
            self.assertEqual(refs.count('ltx25-msr-v2'),1)
            self.assertNotIn('ltx25-msr-v2',frames)
            self.assertEqual('ltx25-distill-lora' in refs,variant=='dev')
            self.assertEqual('ltx25-distill-lora' in frames,variant=='dev')

    def test_all_ltx_variants_are_pinned_with_exact_eight_step_schedule(self):
        entries = [item for item in models.catalog() if item['kind'] == 'multi-reference']
        self.assertEqual(len(entries), 8)
        for item in entries:
            with self.subTest(model=item['id']):
                request = MultiReferenceRequest(model_id=item['id'], prompt='A person waves', reference_images=['a.png'])
                needed = required_ltx(request)
                self.assertEqual(needed, [item['id'], 'ltx25-gemma-int8', 'ltx25-video-vae', 'ltx25-audio-vae', 'ltx25-msr-v2'])
                self.assertEqual(item['generation_defaults']['steps'], len(SIGMAS)-1)
                self.assertEqual(item['generation_defaults']['sigmas'], SIGMAS)
                for name in needed:
                    companion = models.entry(name)
                    self.assertEqual(len(companion['revision']), 40)
                    for file in companion['files']:
                        self.assertEqual(len(file['sha256']), 64)
                        self.assertGreater(file['bytes'], 0)
                request.refine = True
                self.assertIn('ltx25-spatial-upscaler', required_ltx(request))
                self.assertEqual(len(REFINE_SIGMAS)-1, 3)

    def test_frame_grid_resolution_and_audio_pairs_are_validated(self):
        base = dict(prompt='Scene', reference_images=['a.png'])
        for data in [dict(frames=120), dict(width=1025), dict(reference_frames=17), dict(reference_images=[])]:
            with self.assertRaises(ValueError):
                MultiReferenceRequest(**(base | data))
        # 124 frames is a MiniMax H3 length (17n+5), not an LTX length (8n+1).
        for data in [dict(width=1536,height=1536), dict(audio_references=[None,'voice.wav']), dict(frames=124),
                     dict(model_id='h3-ref-turbo-int8'), dict(model_id='h3-ref-turbo-int8',frames=124,refine=True),
                     dict(model_id='h3-ref-turbo-int8',frames=124,fps=25), dict(model_id='fasth3-q4_k_m')]:
            with self.assertRaises(ValueError):
                required_ltx(MultiReferenceRequest(**(base | data)))

    def test_ref2va_models_accept_reference_images_without_a_source_video(self):
        request = MultiReferenceRequest(model_id='h3-ref-base-int8', prompt='Image 1 waves in Image 2.',
            reference_images=['a.png'], background='bg.png', audio_references=['voice.wav'], frames=124, width=768, height=448)
        self.assertEqual(required_ltx(request), ['h3-ref-base-int8', 'h3-encoder', 'h3-video-vae', 'h3-audio-vae'])
        turbo = request.model_copy(update={'quality': 'turbo'})
        self.assertIn('h3-ref-turbo-lora', required_ltx(turbo))
        from backend.ltx_settings import ref2va_prompt
        prompt = ref2va_prompt(request.model_dump())
        # The official Ref2VA structure: subjects from the pictures, the scene and action from the description.
        self.assertIn('[reference generation + audio reference] <Subject 1> waves in <Subject 2>.', prompt)
        self.assertIn('<Subject 1> is the person or subject shown in <Picture 1>', prompt)
        self.assertIn('<Subject 2> is the place shown in <Picture 2>', prompt)
        self.assertIn('<Audio 1> is the voice-timbre reference for <Subject 1>.', prompt)
        self.assertEqual([line for line in prompt.splitlines() if line.endswith(':') and ' ' not in line],
                         ['subject_definitions:', 'summary:', 'retention_analysis:', 'detailed_description:',
                          'overall_soundscape:', 'non_diegetic_music:'])
        with self.assertRaises(ValueError):
            ref2va_prompt({**request.model_dump(), 'prompt': 'Image 3 dances'})

    def test_api_queues_ref2va_reference_images_with_model_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(server,'resolve_image',return_value=Path(folder)/'ref.png'),                  patch.object(cloud,'settings',return_value={'mode':'local'}),                  patch.object(server,'enqueue_locked'):
                result=server.generate_multi_reference(MultiReferenceRequest(model_id='h3-ref-turbo-int8',prompt='Scene',
                    reference_images=['ref.png'],frames=124,output_dir=folder))
            self.assertEqual(result['total_steps'],8)
            self.assertEqual(result['request']['quality'],'turbo')

    def test_media_order_preserves_sparse_voice_slots(self):
        request = MultiReferenceRequest(prompt='Scene', reference_images=['a.png','b.png'], background='bg.png',audio_references=[None,'voice.wav'])
        self.assertEqual(media_inputs(request.model_dump()), [('image','a.png'),('image','b.png'),('image','bg.png'),('audio','voice.wav')])

    def test_the_users_own_audio_is_sent_with_the_job(self):
        guide = 'a' * 32 + '.wav'
        request = MultiReferenceRequest(model_id='h3-ref-turbo-int8', prompt='Scene', reference_images=['a.png'], audio_guide=guide)
        self.assertEqual(media_inputs(request.model_dump()), [('image', 'a.png'), ('audio', guide)])

    def test_blank_output_folder_uses_video_library(self):
        from backend.common import VIDEOS_DIR
        request=MultiReferenceRequest(prompt='Scene',reference_images=['a.png'],output_dir='  ')
        self.assertEqual(request.output_dir,str(VIDEOS_DIR))

    def test_api_queues_uninstalled_ltx_without_starting_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            captured=[]
            with patch.object(server,'resolve_image',return_value=Path(folder)/'ref.png'), \
                 patch.object(cloud,'settings',return_value={'mode':'local'}), \
                 patch.object(server,'enqueue_locked',side_effect=lambda job,data:captured.append(data)), \
                 patch.object(models,'is_installed',side_effect=AssertionError('Submission must not require installation')):
                for refine,steps in [(False,8),(True,11)]:
                    result=server.generate_multi_reference(MultiReferenceRequest(prompt='Scene',reference_images=['ref.png'],output_dir=folder,refine=refine))
                    self.assertEqual(result['total_steps'],steps)
                    self.assertEqual(result['kind'],'multi-reference')
                    self.assertEqual(captured[-1]['execution'],'local')

    def test_cloud_preserves_images_background_and_voice_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);job_id='d'*32;directory=root/job_id;directory.mkdir()
            request=MultiReferenceRequest(prompt='Two people speak', reference_images=['a.png','b.png'],
                background='bg.png',audio_references=[None,'voice.wav'],output_dir=folder).model_dump()
            request.update(kind='multi-reference',execution='runpod')
            (directory/'status.json').write_text(json.dumps({'id':job_id,'kind':'multi-reference','status':'queued','request':request,'seed':0,'created_at':1}))
            submitted=[]
            prefix=f'qwen-transfer/{job_id}/'
            with patch.object(server,'JOBS_DIR',root), \
                 patch.object(server,'resolve_image',side_effect=lambda name:root/name), \
                 patch.object(server,'resolve_audio',side_effect=lambda name:root/name), \
                 patch.object(cloud,'upload') as upload, \
                 patch.object(cloud,'submit',side_effect=lambda kind,payload:submitted.append((kind,payload)) or 'remote'), \
                 patch.object(cloud,'poll',return_value={'output_key':prefix+'result.mp4'}), \
                 patch.object(cloud,'download',side_effect=lambda key,path:path.write_bytes(b'mocked-video')):
                server.run_cloud_job(job_id,request,'video')
            self.assertEqual(upload.call_count,4)
            self.assertEqual(submitted[0][0],'video')
            self.assertEqual(submitted[0][1]['kind'],'multi-reference')
            remote=submitted[0][1]['request']
            self.assertEqual(media_inputs(remote),media_inputs(request))
            self.assertEqual(remote['audio_references'],[None,'voice.wav'])
            self.assertEqual(json.loads((directory/'status.json').read_text())['status'],'succeeded')

    def test_access_failure_prevents_any_large_download(self):
        import httpx
        from huggingface_hub.errors import GatedRepoError
        from backend.models import install
        refused=GatedRepoError('Access required',response=httpx.Response(403,request=httpx.Request('HEAD','https://huggingface.co')))
        needed=required_ltx(MultiReferenceRequest(prompt='Scene',reference_images=['a.png']))
        # 2026-11-19: the account had access, but this computer had no token. The message said to accept the terms.
        for token,expected in (('hf_'+'a'*30,'accept the model terms'),(None,'add a token')):
            with patch.object(models,'is_installed',return_value=False), \
                 patch.dict(models.transfer, {'status':'idle'}, clear=True), \
                 patch('backend.hf_hub.hf_token',return_value=token), \
                 patch('huggingface_hub.get_hf_file_metadata',side_effect=refused) as access, \
                 patch('huggingface_hub.hf_hub_download',side_effect=AssertionError('Do not download before access check')):
                models.cancel_event.clear()
                install(needed,include_dependencies=False)
                self.assertEqual(models.transfer['status'],'failed')
                self.assertIn(expected,models.transfer['message'])
                # The token saved in the app is the one the download sends
                self.assertEqual(access.call_args.kwargs['token'],token)


class _Engine:
    """Stands in for video_engine: no model runs. It records what the encoder and each part were given."""

    def __init__(self, fail_part=None):
        import torch
        self.torch, self.fail_part = torch, fail_part
        self.encoders, self.prepared, self.encoded, self.parts, self.events, self.left_in_memory = 0, [], [], [], [], []
        self.last = None
        engine = self

        class Encoder:
            def __init__(self, progress):
                engine.encoders += 1

            def prepare(self, request, prompt, images):
                engine.prepared.append((request['frames'], images.get('audio_guide')))
                return {'frames': request['frames'], 'number': len(engine.prepared)}

            def encode_all(self, units):
                engine.encoded.append([(unit['part'], unit['parts']) for unit in units])
                return [f"positive {unit['number']}" for unit in units]

        self.ReferenceEncoder = Encoder

    def generate(self, request, prompt, images, progress, preview_directory=None):
        import weakref
        number = len(self.parts) + 1
        if self.last is not None:
            self.left_in_memory.append(self.last() is not None)
        if number == self.fail_part:
            raise RuntimeError('This part failed.')
        self.events.append(('generate', number))
        self.parts.append({'frames': request['frames'], 'positive': images.get('precomputed_positive'), 'tail': images.get('continuity_guide')})
        frames = self.torch.stack([self.torch.full((32, 32, 3), number / 10 + i / 10000) for i in range(request['frames'])])
        self.last = weakref.ref(frames)
        return frames, {'waveform': self.torch.ones(1, 2, round(request['frames'] / 24 * 8000)), 'sample_rate': 8000}


class Ref2vaPartsTests(unittest.TestCase):
    """Character reference with MiniMax H3 Ref2VA, longer than one pass: 481 frames are 2 parts of 243."""

    def make(self, folder, engine, **extra):
        from PIL import Image
        from backend import ltx_worker, video_engine, long_faceswap
        settings = MultiReferenceRequest(model_id='h3-ref-turbo-int8', prompt='Image 1 waves.', reference_images=['a.png'],
                                         frames=481, output_dir=folder, **extra)
        add = long_faceswap.Mp4PartWriter.add

        def recorded(writer, frames):
            engine.events.append(('write', len(frames)))
            return add(writer, frames)

        with patch.object(video_engine, 'generate', engine.generate), \
             patch.object(video_engine, 'ReferenceEncoder', engine.ReferenceEncoder), \
             patch.object(long_faceswap.Mp4PartWriter, 'add', recorded):
            return ltx_worker.run_ref2va(settings, {'pic1': Image.new('RGB', (32, 32))}, {}, lambda **values: None,
                                         Path(folder), Path(folder) / 'out.mp4')

    def test_each_part_is_written_when_it_is_made_and_the_references_are_encoded_once(self):
        import av
        engine = _Engine()
        with tempfile.TemporaryDirectory() as folder:
            frames, audio, prompt, written = self.make(folder, engine)
            with av.open(str(Path(folder) / 'out.mp4')) as media:
                saved = sum(1 for _ in media.decode(video=0))
            self.assertEqual(sorted(path.name for path in Path(folder).iterdir()), ['out parts', 'out.mp4'])
            # Every part is also saved on its own (as in Replace subject); together they are the whole video.
            parts = Path(folder) / 'out parts'
            self.assertEqual(sorted(path.name for path in parts.iterdir()), ['part-001.jpg', 'part-001.mp4', 'part-002.jpg', 'part-002.mp4'])
            lengths = []
            for name in ('part-001.mp4', 'part-002.mp4'):
                with av.open(str(parts / name)) as media:
                    lengths.append(sum(1 for _ in media.decode(video=0)))
            self.assertEqual(lengths, [238, 243])
        count, first, size = written
        self.assertIsNone(frames)  # nothing is left for the caller to save
        self.assertEqual((count, saved, size), (481, 481, (32, 32)))
        self.assertAlmostEqual(float(first[0, 0, 0]), 0.1, places=5)
        # Part 1 is in the file before part 2 is made, and its frames do not wait in memory for the end. Only its
        # last 5 frames wait: they are written as the join, a move to part 2's own version of them.
        self.assertEqual(engine.events, [('generate', 1), ('write', 238), ('generate', 2), ('write', 5), ('write', 238)])
        self.assertEqual(engine.left_in_memory, [False])
        # One load of the encoders for the whole video: every part runs from the same ready conditioning.
        self.assertEqual((engine.encoders, [frames for frames, _ in engine.prepared], engine.encoded), (1, [243], [[(1, 2)]]))
        self.assertEqual([(part['frames'], part['positive']) for part in engine.parts], [(243, 'positive 1'), (243, 'positive 1')])
        # Part 2 continues the last 5 frames part 1 kept.
        self.assertIsNone(engine.parts[0]['tail'])
        self.assertEqual([round(float(frame[0, 0, 0]), 4) for frame in engine.parts[1]['tail']], [0.1238, 0.1239, 0.124, 0.1241, 0.1242])
        self.assertEqual((audio['sample_rate'], audio['waveform'].shape[-1]), (8000, round(481 / 24 * 8000)))

    def test_each_part_is_prepared_with_its_own_piece_of_the_users_audio(self):
        import torch
        from backend import ltx_worker, reference_media
        # A soundtrack whose sample value is its own time in seconds, at 24000 samples per second (1000 per frame).
        guide = {'waveform': (torch.arange(481 * 1000) / 24000).floor().view(1, 1, -1).repeat(1, 2, 1), 'sample_rate': 24000}
        engine = _Engine()
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(ltx_worker, 'resolve_audio_guide', return_value=Path(folder) / 'song.wav'), \
             patch.object(reference_media, 'read_audio', return_value=guide):
            frames, audio, prompt, written = self.make(folder, engine, audio_guide='a' * 32 + '.wav')
        self.assertIs(audio, guide)  # the user's file itself is the sound
        self.assertEqual(written[0], 481)
        # Part 2 renders from frame 238 (it starts with the 5 frames it continues), 9.9 s into the soundtrack.
        self.assertEqual([round(float(piece['waveform'][0, 0, 0])) for _, piece in engine.prepared], [0, 9])
        self.assertEqual((engine.encoders, engine.encoded), (1, [[(1, 2), (2, 2)]]))
        self.assertEqual([part['positive'] for part in engine.parts], ['positive 1', 'positive 2'])

    def test_every_later_part_is_held_to_the_look_of_the_first_part(self):
        from backend import part_look
        calls, real = [], part_look.hold_look

        def hold(made, first, start):
            calls.append((len(made), start, round(float(first[0][0]), 2)))
            return real(made, first, start)
        with tempfile.TemporaryDirectory() as folder, patch.object(part_look, 'hold_look', hold):
            self.make(folder, _Engine())
        # Part 1 sets the look; part 2 (243 frames, starting with the 5 it continues) is eased to it after those 5.
        first = part_look.look_of(_Engine().generate({'frames': 243}, '', {}, None)[0])
        self.assertEqual(calls, [(243, 5, round(float(first[0][0]), 2))])

    def test_a_failed_part_leaves_no_unfinished_file_in_the_output_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'This part failed.'):
                self.make(folder, _Engine(fail_part=2))
            # No unfinished video; the part made before the failure stays in the parts folder.
            self.assertEqual([path.name for path in Path(folder).iterdir()], ['out parts'])
            self.assertEqual(sorted(path.name for path in (Path(folder) / 'out parts').iterdir()), ['part-001.jpg', 'part-001.mp4'])

    def test_the_job_of_a_video_in_parts_reports_the_written_file(self):
        from PIL import Image
        from backend import ltx_worker, video_engine
        engine, status = _Engine(), {}
        with tempfile.TemporaryDirectory() as folder:
            picture = Path(folder) / 'a.png'
            Image.new('RGB', (32, 32)).save(picture)
            job_folder = Path(folder) / 'job'; job_folder.mkdir()
            output = Path(folder) / 'videos'; output.mkdir()
            request = MultiReferenceRequest(model_id='h3-ref-turbo-int8', prompt='Image 1 waves.', reference_images=['a.png'],
                                            frames=481, output_dir=str(output)).model_dump()
            with patch.object(video_engine, 'generate', engine.generate), \
                 patch.object(video_engine, 'ReferenceEncoder', engine.ReferenceEncoder), \
                 patch.object(ltx_worker, 'resolve_image', return_value=picture), \
                 patch('torch.cuda.is_available', return_value=True), patch('torch.set_num_threads'):
                ltx_worker.run(request, {'id': 'c' * 32, 'started_at': 0}, job_folder, lambda **values: status.update(values))
            self.assertEqual(sorted(path.suffix for path in output.iterdir() if path.is_file()), ['.json', '.mp4'])
            self.assertEqual([path.name.endswith(' parts') for path in output.iterdir() if path.is_dir()], [True])
            self.assertEqual((status['parts_saved'], [part['index'] for part in status['parts']]), (2, [1, 2]))
            self.assertTrue(Path(status['output_path']).is_file())
            self.assertTrue((job_folder / 'poster.png').is_file())
        self.assertEqual((status['status'], status['frames'], status['duration_seconds'], status['width'], status['height'], status['has_audio']),
                         ('succeeded', 481, round(481 / 24, 3), 32, 32, True))


class FrameLimitTests(unittest.TestCase):
    def test_the_longest_video_the_server_takes_is_a_length_minimax_h3_makes(self):
        from pydantic import ValidationError
        from backend.common import VideoRequest

        def longest(make):
            for frames in range(14500, 14300, -1):
                try:
                    make(frames)
                    return frames
                except ValidationError:
                    pass

        # A followed audio of 10 minutes or more asks for the longest length: it has to be on the 17n+5 grid.
        self.assertEqual(longest(lambda frames: VideoRequest(prompt='Scene', frames=frames)), 14387)
        self.assertEqual(longest(lambda frames: MultiReferenceRequest(prompt='Scene', reference_images=['a.png'], frames=frames)), 14387)
        self.assertEqual(14387 % 17, 5)
        request = MultiReferenceRequest(model_id='h3-ref-turbo-int8', prompt='Scene', reference_images=['a.png'], frames=14387, width=768, height=448)
        self.assertIn('h3-ref-turbo-int8', required_ltx(request))
