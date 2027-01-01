import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pretty_midi

import aria


class AriaTest(unittest.TestCase):
    def test_notes_from_midi_are_sorted_with_velocity_as_amplitude(self):
        midi = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(program=0)
        piano.notes = [pretty_midi.Note(127, 64, 1.0, 1.5), pretty_midi.Note(64, 60, 0.5, 2.0)]
        midi.instruments.append(piano)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.mid"
            midi.write(str(path))
            notes = aria.notes_from_midi(path)
        self.assertEqual([n.midi for n in notes], [60, 64])
        self.assertAlmostEqual(notes[0].start, 0.5, places=2)
        self.assertAlmostEqual(notes[0].amplitude, 64 / 127)
        self.assertEqual(notes[1].amplitude, 1.0)

    def test_missing_install_is_reported(self):
        with mock.patch.object(aria, "ARIA_WEIGHTS", Path("no/such/file")):
            self.assertFalse(aria.aria_available())
            with self.assertRaises(FileNotFoundError):
                aria.transcribe_aria("song.mp3")


if __name__ == "__main__":
    unittest.main()
