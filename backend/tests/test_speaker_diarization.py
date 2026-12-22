import unittest
import sys
import types
from unittest.mock import patch

import numpy as np

from pipeline import speaker_diarization
from pipeline.speaker_diarization import (
    _cluster_speakers,
    _embed_windows,
    detect_secondary_singer,
    _interpolate_mask,
    route_converted_audio,
)


class SpeakerDiarizationTests(unittest.TestCase):
    def test_clusters_two_distinct_speakers_and_keeps_first_as_model_one(self):
        rng = np.random.default_rng(7)
        first = np.tile([1.0, 0.0, 0.0], (12, 1)) + rng.normal(0, 0.01, (12, 3))
        second = np.tile([0.0, 1.0, 0.0], (12, 1)) + rng.normal(0, 0.01, (12, 3))

        result = _cluster_speakers(np.vstack((first, second)))

        self.assertIsNotNone(result)
        probabilities, separation = result
        self.assertLess(float(np.mean(probabilities[:12])), 0.2)
        self.assertGreater(float(np.mean(probabilities[12:])), 0.8)
        self.assertGreater(separation, 0.08)

    def test_does_not_split_one_consistent_speaker(self):
        rng = np.random.default_rng(11)
        embeddings = np.tile([1.0, 0.0, 0.0], (24, 1)) + rng.normal(0, 0.005, (24, 3))

        self.assertIsNone(_cluster_speakers(embeddings))

    def test_builds_a_soft_mask_between_speaker_windows(self):
        mask = _interpolate_mask(5_000, 1_000, [1.0, 3.0], [0.1, 0.9])

        self.assertAlmostEqual(float(mask[1_000]), 0.1, places=2)
        self.assertAlmostEqual(float(mask[2_000]), 0.5, places=2)
        self.assertAlmostEqual(float(mask[3_000]), 0.9, places=2)
        self.assertEqual(len(mask), 5_000)

    def test_routes_both_conversions_and_resizes_mask_to_output_lengths(self):
        primary = np.ones(8, dtype=np.float32)
        secondary = np.ones(10, dtype=np.float32) * 2
        mask = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float32)

        routed_primary, routed_secondary = route_converted_audio(primary, secondary, mask)

        self.assertEqual(len(routed_primary), len(primary))
        self.assertEqual(len(routed_secondary), len(secondary))
        self.assertEqual(float(routed_primary[0]), 1.0)
        self.assertEqual(float(routed_primary[-1]), 0.0)
        self.assertEqual(float(routed_secondary[0]), 0.0)
        self.assertEqual(float(routed_secondary[-1]), 2.0)

    def test_embedding_is_chunked_and_checks_cancellation_between_chunks(self):
        class FakeEncoder:
            calls = 0

            def embed_utterance(self, audio, **kwargs):
                self.calls += 1
                return (
                    np.zeros(3, dtype=np.float32),
                    np.ones((1, 3), dtype=np.float32),
                    [slice(0, min(len(audio), 16_000 * 2))],
                )

        encoder = FakeEncoder()
        checks = []

        def cancel_on_second_chunk():
            checks.append(True)
            if len(checks) == 2:
                raise RuntimeError("cancelled")

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            _embed_windows(
                np.ones(60 * 16_000, dtype=np.float32),
                encoder,
                cancel_check=cancel_on_second_chunk,
            )

        self.assertEqual(encoder.calls, 1)

    def test_detects_and_orders_speakers_from_isolated_vocal_windows(self):
        class FakeEncoder:
            def embed_utterance(self, audio, **kwargs):
                embeddings = []
                windows = []
                for index in range(24):
                    start = index * 16_000
                    end = min(start + 32_000, len(audio))
                    windows.append(slice(start, end))
                    base = [1.0, 0.0, 0.0] if index < 12 else [0.0, 1.0, 0.0]
                    embeddings.append(base)
                return (
                    np.zeros(3, dtype=np.float32),
                    np.asarray(embeddings, dtype=np.float32),
                    windows,
                )

        fake_module = types.ModuleType("resemblyzer")
        fake_module.__path__ = []
        fake_audio = types.ModuleType("resemblyzer.audio")
        fake_audio.normalize_volume = lambda audio, target, increase_only: audio
        fake_hparams = types.ModuleType("resemblyzer.hparams")
        fake_hparams.audio_norm_target_dBFS = -30
        fake_hparams.sampling_rate = 16_000
        audio = np.ones(24 * 16_000, dtype=np.float32)
        with (
            patch.dict(
                sys.modules,
                {
                    "resemblyzer": fake_module,
                    "resemblyzer.audio": fake_audio,
                    "resemblyzer.hparams": fake_hparams,
                },
            ),
            patch.object(speaker_diarization, "_ENCODER", FakeEncoder()),
        ):
            result = detect_secondary_singer(audio, 16_000)

        self.assertIsNotNone(result)
        self.assertLess(float(result["mask"][4 * 16_000]), 0.2)
        self.assertGreater(float(result["mask"][20 * 16_000]), 0.8)
        self.assertEqual(result["windows"], 24)


if __name__ == "__main__":
    unittest.main()
