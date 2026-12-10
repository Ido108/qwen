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


class TurboStepModesTests(unittest.TestCase):
    def test_the_four_step_lora_is_a_mode_of_every_model_that_takes_a_speed_lora(self):
        from backend.models import catalog
        for item in catalog():
            profiles = (item.get('generation_defaults') or {}).get('profiles') or {}
            if item.get('family') == 'minimax-h3-ref2va' and 'turbo' in profiles and profiles['turbo'].get('lora_id'):
                self.assertEqual((profiles['turbo-4']['lora_id'], profiles['turbo-4']['steps']), ('h3-ref-turbo-4', 4), item['id'])
            if item.get('family') == 'minimax-h3' and 'pika-turbo' in profiles:
                self.assertEqual((profiles['turbo-4']['lora_id'], profiles['turbo-4']['steps']), ('h3-turbo-4', 4), item['id'])
        for model in ('h3-ref-turbo-int8', 'h3-ref-eros-q8', 'h3-tiny-17b-int8'):
            self.assertNotIn('turbo-4', entry(model)['generation_defaults'].get('profiles') or {})

    def test_a_fusion_mode_takes_the_file_made_for_the_size_of_the_model(self):
        from backend.models import accelerated, catalog, size_class
        loras = [item for item in catalog() if item.get('speed_mode')]
        base = entry('h3-ref-base-int8')
        full = {**base, 'id': 'full', 'files': [{**base['files'][0], 'bytes': 34 * 1024 ** 3}]}
        self.assertEqual((size_class(base), size_class(full)), ('pruned', 'full'))
        small, large = (item['generation_defaults']['profiles'] for item in accelerated([base, full, *loras])[:2])
        self.assertEqual((small['fusion-8']['lora_id'], small['fusion-4']['lora_id']), ('h3-ref-fusion-8', 'h3-ref-fusion-4'))
        self.assertEqual((large['fusion-8']['lora_id'], large['fusion-4']['lora_id']), ('h3-ref-fusion-8-full', 'h3-ref-fusion-4-full'))
        self.assertEqual(large['turbo-4']['lora_id'], 'h3-ref-turbo-4')
