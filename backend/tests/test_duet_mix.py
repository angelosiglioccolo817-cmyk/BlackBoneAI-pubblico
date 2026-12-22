import unittest

import numpy as np

from pipeline.dsp import duet_mix


class DuetMixTests(unittest.TestCase):
    def test_regular_duet_still_matches_secondary_rms(self):
        primary = np.ones(1000, dtype=np.float32)
        secondary = np.full(1000, 0.1, dtype=np.float32)

        mixed = duet_mix(primary, secondary, balance=0.5, delay_ms=0)

        self.assertAlmostEqual(float(np.sqrt(np.mean(mixed[:, 0] ** 2))), 1 / np.sqrt(2), places=5)

    def test_source_split_reduces_secondary_level_without_hiding_it(self):
        primary = np.ones(1000, dtype=np.float32)
        secondary = np.full(1000, 0.1, dtype=np.float32)

        mixed = duet_mix(
            primary,
            secondary,
            balance=0.5,
            delay_ms=0,
            match_rms=False,
            secondary_gain=0.75,
        )

        expected_rms = (0.5 + 0.1 * 0.5 * 0.75) / np.sqrt(2)
        self.assertAlmostEqual(float(np.sqrt(np.mean(mixed[:, 0] ** 2))), expected_rms, places=5)

    def test_secondary_gain_is_clamped(self):
        primary = np.ones(1000, dtype=np.float32)
        secondary = np.ones(1000, dtype=np.float32)

        quiet = duet_mix(primary, secondary, delay_ms=0, match_rms=False, secondary_gain=-2)
        loud = duet_mix(primary, secondary, delay_ms=0, match_rms=False, secondary_gain=5)

        self.assertTrue(np.allclose(quiet[:, 0], 0.5 / np.sqrt(2)))
        self.assertTrue(np.allclose(loud[:, 0], 1.5 / np.sqrt(2)))


if __name__ == "__main__":
    unittest.main()
