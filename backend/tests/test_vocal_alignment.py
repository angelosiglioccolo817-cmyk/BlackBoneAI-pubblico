import unittest

import numpy as np

from pipeline.dsp import align_vocal_to_reference, mix_aligned_vocal, resample


class VocalAlignmentTests(unittest.TestCase):
    def test_aligns_original_vocal_to_delayed_conversion(self):
        sr = 1_000
        hop = 10
        rng = np.random.default_rng(42)
        envelope = rng.uniform(0.1, 1.0, 600)
        source = np.repeat(envelope, hop) * np.sin(
            2 * np.pi * 110 * np.arange(len(envelope) * hop) / sr
        )
        delay = 7 * hop
        reference = np.zeros_like(source)
        reference[delay:] = (
            np.repeat(envelope, hop)[:-delay]
            * np.sin(2 * np.pi * 180 * np.arange(len(source) - delay) / sr)
        )

        aligned = align_vocal_to_reference(source, reference, sr)

        self.assertIsNotNone(aligned)
        np.testing.assert_array_equal(aligned[:delay], 0)
        np.testing.assert_allclose(aligned[delay:], source[:-delay], atol=1e-7)

    def test_rejects_unrelated_vocal_envelopes(self):
        sr = 1_000
        hop = 10
        rng = np.random.default_rng(7)
        source = np.repeat(rng.uniform(0.1, 1.0, 600), hop) * rng.normal(size=6_000)
        reference = np.repeat(rng.uniform(0.1, 1.0, 600), hop) * rng.normal(size=6_000)

        self.assertIsNone(align_vocal_to_reference(source, reference, sr))

    def test_rejects_silence_without_inventing_alignment(self):
        silence = np.zeros(2_000, dtype=np.float32)

        self.assertIsNone(align_vocal_to_reference(silence, silence, 1_000))

    def test_original_vocal_is_resampled_before_mixing_with_conversion(self):
        source_sr = 22_050
        converted_sr = 40_000
        duration = 6.0
        source_t = np.arange(round(source_sr * duration)) / source_sr
        converted_t = np.arange(round(converted_sr * duration)) / converted_sr
        envelope = lambda t: 0.3 + 0.2 * np.sin(2 * np.pi * 1.7 * t) ** 2
        source = envelope(source_t) * np.sin(2 * np.pi * 220 * source_t)
        converted = envelope(converted_t) * np.sin(2 * np.pi * 330 * converted_t)
        resampled_source = resample(source, source_sr, converted_sr)
        aligned = align_vocal_to_reference(resampled_source, converted, converted_sr)
        self.assertIsNotNone(aligned)
        expected = (
            converted * 0.8
            + aligned * (
                float(np.sqrt(np.mean(converted ** 2)) + 1e-9)
                / float(np.sqrt(np.mean(aligned ** 2)) + 1e-9)
            ) * 0.2
        )

        mixed = mix_aligned_vocal(source, source_sr, converted, converted_sr, 0.2)

        self.assertEqual(len(mixed), len(converted))
        self.assertAlmostEqual(len(resampled_source) / converted_sr, duration, places=3)
        np.testing.assert_allclose(mixed, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
