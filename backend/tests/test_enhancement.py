import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from jobs import JobCancelled
from pipeline.enhance import _load_model, enhance_audio
from pipeline.mix import remix_enhanced_vocal


class EnhancementTests(unittest.TestCase):
    def test_loads_deepfilternet_three_value_init_result(self):
        df_module = ModuleType("df")
        df_module.init_df = lambda **_kwargs: ("model", "state", "DeepFilterNet3")
        df_module.enhance = lambda *_args, **_kwargs: None
        model_module = ModuleType("df.model")
        model_module.ModelParams = lambda: SimpleNamespace(sr=48_000)

        with patch.dict(sys.modules, {"df": df_module, "df.model": model_module}):
            sample_rate, process = _load_model()

        self.assertEqual(sample_rate, 48_000)
        self.assertTrue(callable(process))

    def test_enhancement_preserves_duration_channels_and_reports_chunks(self):
        audio = np.ones((125, 2), dtype=np.float32)
        progress = []
        with patch("pipeline.enhance._load_model", return_value=(2, lambda chunk: chunk * 0.5)):
            result = enhance_audio(audio, 2, lambda: None, lambda *args: progress.append(args))

        self.assertEqual(result.shape, audio.shape)
        np.testing.assert_allclose(result, 0.65, atol=1e-6)
        self.assertEqual(len(progress), 3)
        self.assertEqual(progress[-1][1], 1.0)

    def test_enhancement_checks_cancellation_between_chunks(self):
        checks = 0

        def check():
            nonlocal checks
            checks += 1
            if checks == 2:
                raise JobCancelled()

        with patch("pipeline.enhance._load_model", return_value=(2, lambda chunk: chunk)):
            with self.assertRaises(JobCancelled):
                enhance_audio(np.ones((125, 1), dtype=np.float32), 2, check, lambda *_: None)

    def test_remix_writes_new_files_and_keeps_source_audio_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            instrumental_path = root / "instrumental.wav"
            instrumental = np.full((100, 2), 0.1, dtype=np.float32)
            vocals = np.full((100, 1), 0.2, dtype=np.float32)
            sf.write(instrumental_path, instrumental, 48_000)
            params = SimpleNamespace(
                tempo=1.0, double_voice=0.0, target_lufs=-14.0, vocal_gain_db=0.0,
                inst_gain_db=0.0, output_mode="cover", output_format="wav",
                lofi_color=False, fade_in_s=0.0, fade_out_s=0.0,
            )
            with patch("pipeline.mix.OUTPUT_DIR", root), patch(
                "pipeline.mix._loudness_normalize", side_effect=lambda audio, *_: audio
            ):
                output = remix_enhanced_vocal(vocals, instrumental_path, 48_000, "enhanced1", params)

            self.assertTrue(output["final"].is_file())
            self.assertTrue(output["vocals"].is_file())
            self.assertEqual(output["final"].name, "enhanced1_final.wav")
            mixed, _ = sf.read(output["final"], dtype="float32")
            np.testing.assert_allclose(mixed, 0.3, atol=1e-4)
            np.testing.assert_allclose(sf.read(instrumental_path, dtype="float32")[0], instrumental, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
