import unittest

import numpy as np

from pipeline import dsp


class OctaveCorrectionTests(unittest.TestCase):
    def test_detects_sustained_octave_error(self):
        reference = np.full(60, 220.0, dtype=np.float32)
        converted = reference.copy()
        converted[20:40] *= 2.0

        self.assertEqual(
            dsp.find_octave_errors(converted, reference),
            [(20, 40, -12.0)],
        )

    def test_does_not_mistake_non_octave_pitch_difference_for_octave_error(self):
        reference = np.full(60, 220.0, dtype=np.float32)
        converted = reference.copy()
        converted[20:40] *= 2 ** (7 / 12)

        self.assertEqual(dsp.find_octave_errors(converted, reference), [])

    def test_ignores_short_pitch_detector_spikes(self):
        reference = np.full(60, 220.0, dtype=np.float32)
        converted = reference.copy()
        converted[20:27] *= 2.0

        self.assertEqual(dsp.find_octave_errors(converted, reference), [])


if __name__ == "__main__":
    unittest.main()
