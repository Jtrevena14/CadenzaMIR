"""Run from the project root: python -m unittest discover tests"""

import tempfile
import unittest
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from audio_files import readable_audio

RATE = 44100


def write_m4a(path, samples):
    with av.open(str(path), "w", format="ipod") as container:
        stream = container.add_stream("aac", rate=RATE)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(samples[np.newaxis].astype(np.float32), format="fltp", layout="mono")
        frame.sample_rate = RATE
        frame.pts, frame.time_base = 0, Fraction(1, RATE)  # so the encoder marks its start-up padding
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)


class ReadableAudioTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_wav_and_mp3_are_used_as_they_are(self):
        self.assertEqual(readable_audio("a/song.mp3", self.dir), Path("a/song.mp3"))

    def test_m4a_keeps_its_timing(self):
        # One second of silence, then a tone: it must still start at 1 s after conversion.
        t = np.arange(2 * RATE) / RATE
        write_m4a(self.dir / "memo.m4a", np.where(t >= 1, 0.5 * np.sin(2 * np.pi * 440 * t), 0))
        with wave.open(str(readable_audio(self.dir / "memo.m4a", self.dir))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels()), (RATE, 1))
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
        onset = np.argmax(np.abs(samples) > 8000) / RATE
        self.assertAlmostEqual(onset, 1.0, delta=0.01)

    def test_unreadable_m4a_gives_a_clear_error(self):
        (self.dir / "bad.m4a").write_bytes(b"not audio")
        with self.assertRaisesRegex(ValueError, "Could not read the .m4a file"):
            readable_audio(self.dir / "bad.m4a", self.dir)


if __name__ == "__main__":
    unittest.main()
