import unittest

from backend.common import ReferenceVideoRequest
from backend.models import entry, required_reference
from backend.reference_prompt import ANIMATE_DEFAULT, build_reference_prompt
from backend.reference_sampling import reference_sampling
from backend.wan_engine import part_plan


class WanAnimateTests(unittest.TestCase):
    def test_passes_cover_the_request_on_the_4k_plus_1_grid(self):
        for total in (22, 81, 82, 124, 161, 162, 500, 1441):
            with self.subTest(total=total):
                plan = part_plan(total)
                self.assertTrue(all(length % 4 == 1 and length <= 81 for length in plan))
                made = plan[0] + sum(length - 1 for length in plan[1:])
                self.assertGreaterEqual(made, total)
                self.assertLess(made - total, 4)  # never a whole wasted pass
        self.assertEqual(part_plan(81), [81])
        self.assertEqual(part_plan(161), [81, 81])

    def test_sampling_follows_the_official_templates(self):
        turbo = reference_sampling(entry('wan-animate2-int8'))
        self.assertEqual((turbo['steps'], turbo['sampler'], turbo['scheduler'], turbo['guidance'], turbo['video_shift']),
                         (6, 'lcm', 'simple', 1.0, 5.0))
        self.assertEqual(turbo['lora_id'], 'wan-animate2-lightx2v-lora')
        distilled = reference_sampling(entry('wan-animate2-distill-int8'))
        self.assertEqual((distilled['steps'], distilled.get('lora_id')), (10, None))

    def test_motion_transfer_needs_a_wan_model_and_a_picture(self):
        request = ReferenceVideoRequest(workflow='animate', model_id='wan-animate2-int8', source_video='source.mp4',
                                        reference_images=['ref.png'], width=832, height=480)
        self.assertEqual(required_reference(request), ['wan-animate2-int8', 'wan-umt5-fp8', 'wan21-vae',
                                                       'wan-clip-vision-h', 'wan-animate2-lightx2v-lora'])
        with self.assertRaisesRegex(ValueError, 'picture of the character'):
            required_reference(request.model_copy(update={'reference_images': []}))
        with self.assertRaisesRegex(ValueError, 'Wan Animate 2'):
            required_reference(request.model_copy(update={'model_id': 'h3-ref-turbo-int8'}))
        with self.assertRaisesRegex(ValueError, 'MiniMax H3 Ref2VA'):
            required_reference(request.model_copy(update={'workflow': 'faceswap'}))

    def test_prompt_is_the_users_text_or_the_template_description(self):
        request = {'workflow': 'animate', 'prompt': '', 'reference_images': ['ref.png']}
        self.assertEqual(build_reference_prompt(request), ANIMATE_DEFAULT)
        request['prompt'] = 'Character Description: @Person1 a dancer in red.\nBackground description: a stage.'
        self.assertEqual(build_reference_prompt(request), 'Character Description: a dancer in red.\nBackground description: a stage.')


class ScailTests(unittest.TestCase):
    def test_chunks_move_on_by_76_and_cover_the_request(self):
        from backend.scail_engine import part_plan as chunks
        self.assertEqual(chunks(81), [81])
        self.assertEqual(chunks(157), [81, 81])
        for total in (22, 82, 124, 300, 1441):
            with self.subTest(total=total):
                plan = chunks(total)
                self.assertTrue(all(length % 4 == 1 and length <= 81 for length in plan))
                made = plan[0] + sum(length - 5 for length in plan[1:])
                self.assertGreaterEqual(made, total)
                self.assertLess(made - total, 4)

    def test_turbo_loads_both_template_loras_at_their_strengths(self):
        from backend.reference_sampling import profile_loras
        turbo = reference_sampling(entry('scail2-int8'))
        self.assertEqual((turbo['steps'], turbo['sampler'], turbo['guidance'], turbo['video_shift']), (6, 'euler', 1.0, 5.0))
        self.assertEqual(profile_loras(turbo), [('scail2-dpo-lora', 1.0), ('wan-animate2-lightx2v-lora', 0.8)])
        standard = reference_sampling(entry('scail2-int8'), 'standard')
        self.assertEqual((standard['steps'], standard['guidance'], profile_loras(standard)), (40, 5.0, [('scail2-dpo-lora', 1.0)]))
        self.assertEqual(profile_loras(reference_sampling(entry('wan-animate2-int8'))), [('wan-animate2-lightx2v-lora', 1.0)])

    def test_motion_transfer_on_scail_needs_sam_and_a_32_pixel_grid(self):
        request = ReferenceVideoRequest(workflow='animate', model_id='scail2-int8', source_video='source.mp4',
                                        reference_images=['ref.png'], width=896, height=512, replace_person=True)
        self.assertEqual(required_reference(request), ['scail2-int8', 'wan-umt5-fp8', 'wan21-vae', 'wan-clip-vision-h',
                                                       'sam3-1', 'scail2-dpo-lora', 'wan-animate2-lightx2v-lora'])
        with self.assertRaisesRegex(ValueError, 'multiples of 32'):
            required_reference(request.model_copy(update={'width': 848, 'height': 480}))


class BerniniTests(unittest.TestCase):
    def test_turbo_splits_six_steps_and_puts_the_lora_on_each_expert(self):
        from backend.bernini_engine import expert_loras
        turbo = reference_sampling(entry('bernini-r-int8'))
        self.assertEqual((turbo['steps'], turbo['split_step'], turbo['sampler'], turbo['guidance']), (6, 3, 'res_multistep', 1.0))
        self.assertEqual(expert_loras(turbo), [('bernini-lightx2v-t2v-lora', 3.0, 'high'), ('bernini-lightx2v-t2v-lora', 1.5, 'low')])
        standard = reference_sampling(entry('bernini-r-int8'), 'standard')
        self.assertEqual((standard['steps'], standard['split_step'], standard['guidance'], expert_loras(standard)), (40, 20, 5.0, []))

    def test_edit_needs_bernini_and_a_prompt(self):
        request = ReferenceVideoRequest(workflow='edit', model_id='bernini-r-int8', source_video='source.mp4',
                                        prompt='Make it snow.', width=832, height=480)
        self.assertEqual(required_reference(request), ['bernini-r-int8', 'bernini-r-low-int8', 'wan-umt5-fp8', 'wan21-vae',
                                                       'bernini-lightx2v-t2v-lora'])
        with self.assertRaisesRegex(ValueError, 'Describe the edit'):
            required_reference(request.model_copy(update={'prompt': ' '}))
        with self.assertRaisesRegex(ValueError, 'Bernini-R'):
            required_reference(request.model_copy(update={'model_id': 'wan-animate2-int8'}))

    def test_the_system_line_follows_the_task(self):
        from backend.bernini_engine import edit_text
        self.assertEqual(edit_text('Make it snow.', 0), 'You are a helpful assistant specialized in video editing.Make it snow.')
        self.assertTrue(edit_text('Wear this.', 1).startswith('You are a helpful assistant specialized in video editing with reference.'))
        self.assertEqual(build_reference_prompt({'workflow': 'edit', 'prompt': 'Put @Ref1  on him.'}), 'Put on him.')

    def test_each_edit_type_has_its_own_system_line(self):
        from backend.bernini_engine import edit_text, SYSTEM
        self.assertEqual(set(SYSTEM), {'general', 'style', 'action', 'reference', 'insert', 'propagate'})
        self.assertTrue(edit_text('Add the bottle.', 1, 'insert').startswith('You are a helpful assistant specialized in ads insertion.'))
        self.assertTrue(edit_text('Follow it.', 1, 'propagate').startswith('You are a helpful assistant specialized in video editing on content propagation.'))
        self.assertTrue(edit_text('Anime.', 0, 'style').startswith("You are a helpful assistant for editing. You might need to adjust the video's style"))
        self.assertTrue(edit_text('Wave.', 0, 'action').startswith("You are a helpful assistant for editing. You may need to adjust the subject's action"))
        self.assertEqual(edit_text('Snow.', 0, 'auto'), edit_text('Snow.', 0, 'general'))

    def test_an_edit_type_takes_the_pictures_it_needs(self):
        request = ReferenceVideoRequest(workflow='edit', model_id='bernini-r-int8', source_video='source.mp4',
                                        prompt='Wear this.', width=832, height=480)
        for kind in ('reference', 'insert'):
            with self.assertRaisesRegex(ValueError, 'at least one picture'):
                required_reference(request.model_copy(update={'edit_type': kind}))
            required_reference(request.model_copy(update={'edit_type': kind, 'reference_images': ['a.png', 'b.png']}))
        with self.assertRaisesRegex(ValueError, 'one picture'):
            required_reference(request.model_copy(update={'edit_type': 'propagate', 'reference_images': ['a.png', 'b.png']}))
        required_reference(request.model_copy(update={'edit_type': 'propagate', 'reference_images': ['a.png']}))
        with self.assertRaisesRegex(ValueError, 'takes no pictures'):
            required_reference(request.model_copy(update={'edit_type': 'style', 'reference_images': ['a.png']}))

    def test_every_precision_names_its_own_low_noise_expert(self):
        from backend.bernini_engine import low_expert
        for key in ('int8', 'fp8', 'mxfp8', 'fp16'):
            item = entry(f'bernini-r-{key}')
            self.assertEqual((item['family'], low_expert(item)), ('bernini-r', f'bernini-r-low-{key}'))
            self.assertEqual(entry(low_expert(item))['kind'], 'reference-support')
            self.assertEqual(reference_sampling(item)['steps'], 6)


class Ref2vaFirstFrameTests(unittest.TestCase):
    def test_a_first_frame_is_one_guide_frame_of_the_video_shape(self):
        from PIL import Image
        from backend.ltx_worker import first_frame_guide
        guide = first_frame_guide(Image.new('RGB', (1024, 768), (255, 0, 0)), 1344, 768)
        self.assertEqual(tuple(guide.shape), (1, 768, 1344, 3))
        self.assertAlmostEqual(float(guide[0, 0, 0, 0]), 1.0)

    def test_a_first_frame_needs_ref2va_and_one_pass(self):
        from backend.ltx_settings import MultiReferenceRequest, required_ltx
        ok = MultiReferenceRequest(model_id='h3-ref-turbo-int8', prompt='two men walk', reference_images=['a.png'],
                                   first_frame='f.png', width=1344, height=768, frames=124)
        self.assertIn('h3-ref-turbo-int8', required_ltx(ok))
        with self.assertRaisesRegex(ValueError, 'one pass'):
            required_ltx(ok.model_copy(update={'frames': 379}))
        with self.assertRaisesRegex(ValueError, 'Ref2VA'):
            required_ltx(ok.model_copy(update={'model_id': 'ltx25-msr-v2'}))


if __name__ == '__main__':
    unittest.main()
