"""Speed LoRAs from the model list (speed_mode) become generation modes of the checkpoints they fit."""
import unittest
from unittest.mock import MagicMock
from backend.models import entry, required_video, required_reference
from backend.video_sampling import video_sampling, scheduler_sigmas
from backend.common import VideoRequest, ReferenceVideoRequest


class SpeedModeTests(unittest.TestCase):
    def test_modes_join_the_checkpoints_that_take_a_lora(self):
        base = entry('h3-ref-base-int8')['generation_defaults']['profiles']
        self.assertTrue({'standard', 'turbo', 'pika-flex', 'pika-turbo', 'pika-turbo-hd', 'acc-8'} <= set(base))
        self.assertEqual(list(entry('h3-ref-turbo-int8')['generation_defaults']['profiles']), ['turbo'])  # merged
        self.assertEqual(list(entry('h3-ref-full-q8_0')['generation_defaults']['profiles']), ['standard'])  # GGUF
        self.assertNotIn('acc-8', entry('h3-ref-pruned-q4_k_m')['generation_defaults']['profiles'])
        self.assertIn('dmad-8', entry('h3-int8')['generation_defaults']['profiles'])
        self.assertNotIn('pika-draft', entry('h3-int8')['generation_defaults']['profiles'])   # a Ref2VA-only LoRA

    def test_a_mode_carries_its_lora_steps_and_sigmas(self):
        flex = video_sampling(entry('h3-ref-base-int8'), 'pika-flex', steps=12)
        self.assertEqual((flex['steps'], flex['sampler'], flex['lora_id']), (6, 'lcm', 'h3-ref-pika-flex'))
        sigmas = scheduler_sigmas(flex, MagicMock(), MagicMock(), MagicMock())
        self.assertEqual([round(float(s), 6) for s in sigmas], flex['sigmas'])
        dmad = video_sampling(entry('h3-int8'), 'dmad-8')
        self.assertEqual((dmad['steps'], dmad['sampler'], dmad['audio_shift'], dmad['lora_id']), (8, 'lcm', 2.0, 'h3-dmad-8'))
        self.assertEqual(video_sampling(entry('h3-int8'), 'pdmd-4', steps=6)['steps'], 6)
        with self.assertRaises(ValueError):
            video_sampling(entry('h3-int8'), 'pika-draft')

    def test_the_mode_lora_is_downloaded_with_the_job(self):
        request = VideoRequest(prompt='A beach', model_id='h3-int8', quality='pika-turbo')
        self.assertIn('h3-pika-turbo', required_video(request))
        request = ReferenceVideoRequest(model_id='h3-ref-base-int8', source_video='source.mp4',
                                        reference_images=['ref.png'], quality='pika-flex')
        self.assertIn('h3-ref-pika-flex', required_reference(request))
        with self.assertRaises(ValueError):
            VideoRequest(prompt='A beach', quality='Bad Mode!')


if __name__ == '__main__':
    unittest.main()
