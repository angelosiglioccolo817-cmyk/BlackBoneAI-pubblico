import unittest

import numpy as np

from pipeline.mix import _integrated_lufs, _loudness_normalize


class IntegratedLoudnessTests(unittest.TestCase):
    def test_measurement_does_not_modify_audio(self):
        sr = 44100
        t = np.arange(sr * 2, dtype=np.float64) / sr
        audio = 0.5 * np.sin(2 * np.pi * 100 * t) + 0.1 * np.sin(2 * np.pi * 1000 * t)
        original = audio.copy()

        loudness = _integrated_lufs(audio, sr)
        normalized = _loudness_normalize(audio, sr, -14.0)

        self.assertTrue(np.isfinite(loudness))
        np.testing.assert_array_equal(audio, original)
        original_spectrum = np.abs(np.fft.rfft(audio))
        normalized_spectrum = np.abs(np.fft.rfft(normalized))
        np.testing.assert_allclose(
            normalized_spectrum[[200, 2000]] / normalized_spectrum[200],
            original_spectrum[[200, 2000]] / original_spectrum[200],
        )

    def test_measurement_is_independent_of_chunk_size(self):
        sr = 44100
        t = np.arange(sr * 30, dtype=np.float64) / sr
        mono = 0.45 * np.sin(2 * np.pi * 110 * t) + 0.15 * np.sin(2 * np.pi * 1800 * t)
        audio = np.column_stack((mono, mono * 0.8))

        standard = _integrated_lufs(audio, sr, chunk_s=12.0)
        alternate = _integrated_lufs(audio, sr, chunk_s=7.0)

        self.assertAlmostEqual(standard, alternate, places=6)


if __name__ == "__main__":
    unittest.main()
