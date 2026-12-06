import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.director.analysis import stems_cache, stems_runtime
from backend.director.steps import stems as stems_step
from backend.director.steps.stems import STEP as STEMS
from tests.director_fakes import FakeStems
from tests.fixtures.director.wp2.helpers import make_ctx, make_project, read, synth
from tests.test_director_stems import UPLOAD, tone


class CacheKeyTests(unittest.TestCase):
    def test_key_forms(self):
        self.assertEqual(stems_cache.cache_key(UPLOAD), UPLOAD)
        self.assertEqual(stems_cache.cache_key(UPLOAD, 0.0, None), UPLOAD)
        self.assertEqual(stems_cache.cache_key(UPLOAD, 2.5, None), 'd' * 32 + '_2500_end')
        self.assertEqual(stems_cache.cache_key(UPLOAD, 0.0, 61.0004), 'd' * 32 + '_0_61000')
        self.assertEqual(stems_cache.cache_key(UPLOAD, 1.2345, 9.8765), 'd' * 32 + '_1234_9876')


class SharedCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixtures = self.root / 'fixtures'
        fixtures.mkdir()
        self.vocals = synth.write_wav(fixtures / 'vocals.wav', tone(4, -12, 44100, stereo=True), 44100)
        self.music = synth.write_wav(fixtures / 'music.wav', tone(4, -14, 44100, f0=80, stereo=True), 44100)
        self.patches = [patch.object(stems_cache, 'CACHE_DIR', self.root / '.stems'),
                        patch.object(stems_runtime, 'python', return_value=sys.executable),
                        patch.object(stems_step, 'POLL_SECONDS', 0)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def project(self, name, **audio):
        project = make_project(self.root / name, audio={'upload_id': UPLOAD, **audio})
        (project / 'audio').mkdir()
        synth.write_wav(project / 'audio' / 'mix44.wav', tone(4, -12, 44100, stereo=True), 44100)
        return project

    def test_a_second_project_on_the_same_section_links_the_cache(self):
        fake = FakeStems(self.vocals, self.music)
        first, second = self.project('a', start=2.0), self.project('b', start=2.0)
        STEMS.run(first, make_ctx(first, stems=fake))
        self.assertEqual(len(fake.jobs), 1)
        key = 'd' * 32 + '_2000_end'
        self.assertIsNotNone(stems_cache.lookup(key))
        STEMS.run(second, make_ctx(second, stems=fake))
        self.assertEqual(len(fake.jobs), 1)                  # nothing new enqueued
        info = read(second, 'stems/stems.json')
        self.assertEqual((info['cache_key'], info['engine'], info['fallback']), (key, 'htdemucs', None))
        cached = stems_cache.directory(key) / 'vocals.wav'
        linked = second / 'stems' / 'vocals.wav'
        self.assertEqual(linked.read_bytes(), cached.read_bytes())
        self.assertGreaterEqual(cached.stat().st_nlink, 3)  # the cache plus both projects (hard links on NTFS)
        other = self.project('c', start=3.0)
        STEMS.run(other, make_ctx(other, stems=fake))
        self.assertEqual(len(fake.jobs), 2)                  # another section is another separation

    def test_link_into_replaces_old_files_and_copies_when_linking_fails(self):
        key = 'k'
        folder = stems_cache.directory(key)
        folder.mkdir(parents=True)
        for name in stems_cache.FILES:
            (folder / name).write_bytes(name.encode())
        project = self.root / 'p'
        (project / 'stems').mkdir(parents=True)
        (project / 'stems' / 'vocals.wav').write_bytes(b'old')
        with patch.object(stems_cache.os, 'link', side_effect=OSError('cross device')):
            out = stems_cache.link_into(project, key)
        self.assertEqual(sorted(out), ['stems/music.wav', 'stems/vocals.wav'])
        self.assertEqual((project / 'stems' / 'vocals.wav').read_bytes(), b'vocals.wav')
        self.assertEqual(sorted(p.name for p in (project / 'stems').iterdir()), ['music.wav', 'vocals.wav'])
        with self.assertRaises(FileNotFoundError):
            stems_cache.link_into(project, 'missing')

    def test_job_and_cancel_marks(self):
        self.assertIsNone(stems_cache.pending_job('k'))
        stems_cache.remember_job('k', 'j1')
        self.assertEqual(stems_cache.pending_job('k'), 'j1')
        stems_cache.forget_job('k')
        self.assertIsNone(stems_cache.pending_job('k'))
        self.assertFalse(stems_cache.cancelled('k'))
        stems_cache.mark_cancelled('k')
        self.assertTrue(stems_cache.cancelled('k'))
        stems_cache.clear_cancelled('k')
        self.assertFalse(stems_cache.cancelled('k'))
        self.assertIsNone(stems_cache.lookup('k'))           # marks alone are not stems


if __name__ == '__main__':
    unittest.main()
