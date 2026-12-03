"""The stage a video pass reports while it gets its conditioning ready."""
import unittest


class ConditioningStageTests(unittest.TestCase):
    def test_only_a_pass_that_encodes_its_own_prompt_reports_the_text_encoder(self):
        from backend.video_engine import _conditioning_stage
        self.assertEqual(_conditioning_stage(None, None), ('loading_encoder', 'Loading the video text encoder…'))
        self.assertEqual(_conditioning_stage([['saved']], None), ('loading_encoder', 'Using saved prompt and keyframe data.'))
        # A part of a long video arrives with its prompt encoded: the text encoder is not loaded for it.
        stage, message = _conditioning_stage(None, [['encoded']])
        self.assertEqual(stage, 'preparing_conditioning')
        self.assertNotIn('text encoder', message)

    def test_guide_frames_are_not_reported_as_the_source_video(self):
        import torch
        from backend.video_conditioning import ProgressVAE
        updates, timed = [], []

        class VAE:
            def encode(self, pixels):
                return pixels

        # The last 5 frames of the part before, sent as a guide.
        frames = torch.zeros(5, 4, 4, 3)
        guide = ProgressVAE(VAE(), lambda **values: updates.append(values), guide=True)
        self.assertIs(guide.encode(frames), frames)
        self.assertEqual(updates, [{'stage': 'encoding_guide', 'message': 'Encoding guide frames on GPU…'}])
        # The stage that resumes after the encoder is moved to the GPU is the same one.
        from contextlib import contextmanager

        class TimedVAE(VAE):
            @contextmanager
            def qwen_timing(self, stage, message):
                timed.append((stage, message))
                yield

        ProgressVAE(TimedVAE(), lambda **values: None, guide=True).encode(frames)
        self.assertEqual(timed, [('encoding_guide', 'Encoding guide frames on GPU…')])
        updates.clear()
        ProgressVAE(VAE(), lambda **values: updates.append(values)).encode(frames)
        self.assertEqual(updates[-1]['stage'], 'encoding_source_video')


if __name__ == '__main__':
    unittest.main()
