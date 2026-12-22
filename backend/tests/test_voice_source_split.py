import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from pipeline import separate
from pipeline.params import parse_params


class LeadBackingSplitTests(unittest.TestCase):
    def test_voice_source_split_defaults_off_and_parses_opt_in(self):
        self.assertFalse(parse_params({}).voice_source_split)
        self.assertTrue(parse_params({"voice_source_split": "true"}).voice_source_split)

    def test_splits_and_caches_lead_and_backing_stems(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "models"
            models.mkdir()
            (models / separate._LEAD_BACKING_MODEL).write_bytes(b"model")
            source = root / "vocals.wav"
            sf.write(source, np.zeros(4000, dtype=np.float32), 16000)

            class FakeSeparator:
                calls = 0

                def __init__(self, model_file_dir, output_dir, use_autocast):
                    self.output_dir = Path(output_dir)

                def load_model(self, model_filename):
                    self.assert_model = model_filename

                def separate(self, input_path):
                    type(self).calls += 1
                    lead = self.output_dir / "vocal_(Vocals).wav"
                    backing = self.output_dir / "vocal_(Instrumental).wav"
                    sf.write(lead, np.ones(4000, dtype=np.float32) * 0.02, 16000)
                    sf.write(backing, np.ones(4000, dtype=np.float32) * 0.1, 16000)
                    return [str(lead), str(backing)]

            with (
                patch.dict(os.environ, {"AUDIO_SEPARATOR_MODEL_DIR": str(models)}),
                patch.object(separate, "_LEAD_BACKING_MIN_BYTES", 1),
                patch.object(separate, "CACHE_DIR", root / "cache"),
                patch.object(separate, "SEPARATED_DIR", root / "separated"),
                patch("audio_separator.separator.Separator", FakeSeparator),
            ):
                first = separate.split_lead_backing_vocals(source, "job1")
                second = separate.split_lead_backing_vocals(source, "job2")

            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(FakeSeparator.calls, 1)
            lead, _ = sf.read(first["lead"])
            backing, _ = sf.read(first["backing"])
            self.assertAlmostEqual(float(np.mean(lead)), 0.1, places=4)
            self.assertAlmostEqual(float(np.mean(backing)), 0.02, places=4)

    def test_refuses_ambiguous_uvr_bve_stem_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "models"
            models.mkdir()
            (models / separate._LEAD_BACKING_MODEL).write_bytes(b"model")
            source = root / "vocals.wav"
            sf.write(source, np.zeros(4000, dtype=np.float32), 16000)

            class AmbiguousSeparator:
                def __init__(self, model_file_dir, output_dir, use_autocast):
                    self.output_dir = Path(output_dir)

                def load_model(self, model_filename):
                    pass

                def separate(self, input_path):
                    first = self.output_dir / "stem_one.wav"
                    second = self.output_dir / "stem_two.wav"
                    sf.write(first, np.zeros(4000, dtype=np.float32), 16000)
                    sf.write(second, np.zeros(4000, dtype=np.float32), 16000)
                    return [str(first), str(second)]

            with (
                patch.dict(os.environ, {"AUDIO_SEPARATOR_MODEL_DIR": str(models)}),
                patch.object(separate, "_LEAD_BACKING_MIN_BYTES", 1),
                patch.object(separate, "CACHE_DIR", root / "cache"),
                patch.object(separate, "SEPARATED_DIR", root / "separated"),
                patch("audio_separator.separator.Separator", AmbiguousSeparator),
            ):
                with self.assertRaisesRegex(RuntimeError, "Impossibile identificare"):
                    separate.split_lead_backing_vocals(source, "job")

    def test_requires_the_optional_model_before_running(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "vocals.wav"
            sf.write(source, np.zeros(4000, dtype=np.float32), 16000)
            with patch.dict(os.environ, {"AUDIO_SEPARATOR_MODEL_DIR": str(root)}):
                with self.assertRaisesRegex(RuntimeError, "UVR BVE non e' installato"):
                    separate.split_lead_backing_vocals(source, "job")


if __name__ == "__main__":
    unittest.main()
