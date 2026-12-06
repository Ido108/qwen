import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.director import schemas
from backend.director.analysis import stems_runtime


class AudioToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'tools' / 'demucs'
        self.patches = [patch.object(stems_runtime, 'ROOT', self.root),
                        patch.dict(stems_runtime._state, {'installing': False, 'progress': None, 'error': None}),
                        patch.dict(os.environ, {'QWEN_DEMUCS_PYTHON': ''})]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_status_reads_files_only(self):
        with patch.object(stems_runtime.subprocess, 'run', side_effect=AssertionError('no process')), \
                patch.object(stems_runtime.threading, 'Thread', side_effect=AssertionError('no thread')):
            answer = stems_runtime.status()
        schemas.AudioTools.model_validate(answer)
        self.assertEqual((answer['ready'], answer['python'], answer['installing']), (False, None, False))
        self.assertEqual(answer['install_bytes'], 3_200_000_000)
        self.assertFalse(self.root.exists())

    def test_development_interpreter_makes_it_ready(self):
        with patch.dict(os.environ, {'QWEN_DEMUCS_PYTHON': sys.executable}):
            self.assertEqual(stems_runtime.python(), sys.executable)
            self.assertTrue(stems_runtime.status()['ready'])
        with patch.dict(os.environ, {'QWEN_DEMUCS_PYTHON': str(self.root / 'missing.exe')}):
            self.assertIsNone(stems_runtime.python())

    def test_install_only_from_the_button_and_never_twice(self):
        commands, gate = [], threading.Event()

        def fake_run(command, log, env=None):
            commands.append(command)
            gate.wait(5)
            if command[1:3] == ['venv', '--python'] or command[1:3] == ['-m', 'venv']:
                python = stems_runtime._venv_python()
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_bytes(b'')

        threads = []
        real_thread = threading.Thread

        def thread(*args, **kwargs):
            threads.append(real_thread(*args, **kwargs))
            return threads[-1]

        with patch.object(stems_runtime, '_run', fake_run), patch.object(stems_runtime, '_uv', return_value=None), \
                patch.object(stems_runtime.threading, 'Thread', thread):
            stems_runtime.install()
            stems_runtime.install()                           # a second press while installing does nothing
            self.assertEqual(len(threads), 1)
            self.assertTrue(stems_runtime.status()['installing'])
            gate.set()
            threads[0].join(10)
        answer = stems_runtime.status()
        self.assertEqual((answer['ready'], answer['installing'], answer['error']), (True, False, None))
        self.assertEqual(answer['progress']['done_bytes'], stems_runtime.INSTALL_BYTES)
        self.assertTrue((self.root / 'ready.json').is_file())
        flat = [' '.join(map(str, c)) for c in commands]
        self.assertIn('torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130', flat[1])
        self.assertIn('demucs==4.1.0 soundfile==0.14.0', flat[2])
        self.assertIn("get_model('htdemucs')", flat[3])
        with patch.object(stems_runtime.threading, 'Thread', side_effect=AssertionError('installed already')):
            stems_runtime.install()

    def test_a_failed_install_reports_and_stays_not_ready(self):
        def failing(command, log, env=None):
            raise RuntimeError('Installing voice separation failed (code 1).')

        with patch.object(stems_runtime, '_run', failing), patch.object(stems_runtime, '_uv', return_value=None):
            stems_runtime._state['installing'] = True
            stems_runtime._install()
        answer = stems_runtime.status()
        self.assertEqual((answer['ready'], answer['installing']), (False, False))
        self.assertIn('failed', answer['error'])
        self.assertFalse((self.root / 'ready.json').exists())


if __name__ == '__main__':
    unittest.main()
