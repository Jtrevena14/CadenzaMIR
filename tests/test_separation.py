import unittest
from pathlib import Path
from unittest import mock

import separation
import server


class SeparationTest(unittest.TestCase):
    def test_missing_install_is_reported(self):
        with mock.patch.object(separation, "DEMUCS_PYTHON", Path("no/such/file")):
            self.assertFalse(separation.separation_available())
            with self.assertRaises(FileNotFoundError):
                separation.separate_piano("song.mp3", "out.wav")

    def test_failed_run_reports_the_last_line(self):
        failed = mock.Mock(returncode=1, stdout="loading\nout of memory\n")
        with mock.patch.object(separation, "separation_available", return_value=True), \
                mock.patch.object(separation.subprocess, "run", return_value=failed), \
                mock.patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                separation.separate_piano("song.mp3", "no/such/out.wav")


class ServerSeparationTest(unittest.TestCase):
    def setUp(self):
        for cache in ("_audio_paths", "_piano_paths", "_aria_cache"):
            patcher = mock.patch.dict(getattr(server, cache), clear=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_switch_picks_the_audio_and_each_version_runs_once(self):
        stem = Path("stem.wav")
        with mock.patch.object(server, "separate_piano", return_value=stem) as separate, \
                mock.patch.object(server, "transcribe_aria", return_value=[]) as transcribe:
            for separated in (True, True, False, False, True):
                server.run_transcription(b"audio", "song.wav", "aria-amt", separated=separated)
        self.assertEqual(separate.call_count, 1)
        original = separate.call_args[0][0]
        self.assertEqual([call[0][0] for call in transcribe.call_args_list], [stem, original])


if __name__ == "__main__":
    unittest.main()
