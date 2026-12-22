import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from pipeline import separate
from pipeline.params import SEP_MODELS, parse_params


class UvrMdxSeparatorTests(unittest.TestCase):
    def test_uvr_mdx_net_voc_ft_is_an_allowed_separation_choice(self):
        params = parse_params({"sep_model": "uvr_mdx_net_voc_ft"})

        self.assertIn("uvr_mdx_net_voc_ft", SEP_MODELS)
        self.assertEqual(params.sep_model, "uvr_mdx_net_voc_ft")

    def test_uvr_mdx_net_voc_ft_uses_audio_separator_and_caches_stems(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.wav"
            sf.write(source, np.zeros(4000, dtype=np.float32), 16000)
            observed = {}

            def fake_separate(input_path, output_dir, model_filename, progress_cb):
                observed["input"] = input_path
                observed["model_filename"] = model_filename
                vocals = output_dir / "source_(Vocals).wav"
                instrumental = output_dir / "source_(Instrumental).wav"
                sf.write(vocals, np.ones(4000, dtype=np.float32) * 0.1, 16000)
                sf.write(instrumental, np.ones(4000, dtype=np.float32) * 0.2, 16000)
                return {"vocals": str(vocals), "instrumental": str(instrumental)}

            with (
                patch.object(separate, "CACHE_DIR", root / "cache"),
                patch.object(separate, "SEPARATED_DIR", root / "separated"),
                patch.object(separate, "_separate_audio_separator", side_effect=fake_separate),
            ):
                result = separate.separate_track(
                    source,
                    "uvr-job",
                    model="uvr_mdx_net_voc_ft",
                )

            self.assertEqual(observed["input"], source)
            self.assertEqual(observed["model_filename"], "UVR-MDX-NET-Voc_FT.onnx")
            self.assertFalse(result["cached"])
            self.assertTrue(Path(result["vocals"]).is_file())
            self.assertTrue(Path(result["instrumental"]).is_file())

    def test_audio_separator_does_not_fallback_to_a_different_model(self):
        class FakeSeparator:
            def __init__(self, **_kwargs):
                self.list_called = False

            def load_model(self, model_filename):
                raise RuntimeError(f"Unable to load {model_filename}")

            def list_supported_model_files(self):
                self.list_called = True
                return {}

        with tempfile.TemporaryDirectory() as temp:
            with patch("audio_separator.separator.Separator", FakeSeparator):
                with self.assertRaisesRegex(RuntimeError, "UVR-MDX-NET-Voc_FT.onnx"):
                    separate._separate_audio_separator(
                        Path("input.wav"),
                        Path(temp),
                        "UVR-MDX-NET-Voc_FT.onnx",
                    )


if __name__ == "__main__":
    unittest.main()
