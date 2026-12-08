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
