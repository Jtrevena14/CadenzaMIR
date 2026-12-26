"""Run from the project root: python -m unittest discover tests"""

import unittest

from postprocess import NoteEvent, merge_sustained


def note(midi, start, stop, amplitude=0.6):
    return NoteEvent(start=start, stop=stop, midi=midi, amplitude=amplitude)


class MergeSustainedTest(unittest.TestCase):
    def spans(self, notes):
        return [(n.midi, n.start, n.stop) for n in merge_sustained(notes, 0.075)]

    def test_joins_a_chain_and_keeps_the_first_strike(self):
        merged = merge_sustained([note(60, 0, 1), note(60, 1.01, 2, 0.2), note(60, 2.07, 3, 0.2)], 0.075)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start, merged[0].stop, merged[0].amplitude), (0, 3, 0.6))
        self.assertEqual(merged[0].merged_starts, (1.01, 2.07))

    def test_joins_touching_and_overlapping_notes(self):
        self.assertEqual(self.spans([note(60, 0, 1), note(60, 1, 2)]), [(60, 0, 2)])
        self.assertEqual(self.spans([note(60, 0, 3), note(60, 1, 2)]), [(60, 0, 3)])

    def test_leaves_wider_gaps_and_other_pitches(self):
        notes = [note(60, 0, 1), note(61, 1.01, 2), note(60, 1.08, 2)]
        self.assertEqual(self.spans(notes), [(60, 0, 1), (61, 1.01, 2), (60, 1.08, 2)])

    def test_max_ratio_joins_only_quieter_notes(self):
        notes = [note(60, 0, 1, 0.6), note(60, 1.01, 2, 0.3), note(60, 2.01, 3, 0.5)]
        merged = merge_sustained(notes, 0.075, max_ratio=0.7)
        self.assertEqual([(n.start, n.stop, n.amplitude) for n in merged], [(0, 2, 0.6), (2.01, 3, 0.5)])


if __name__ == "__main__":
    unittest.main()
