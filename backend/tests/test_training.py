import sys
import threading
import types
import unittest
from unittest.mock import patch

from training import Trainer


class TrainingGpuCleanupTests(unittest.TestCase):
    def test_free_gpu_clears_hubert_models_without_invalidating_cache(self):
        hubert_cache = {"cuda:0": (object(), "fairseq")}
        convert_module = types.ModuleType("pipeline.convert")
        convert_module._hubert = hubert_cache
        convert_module._hubert_lock = threading.Lock()

        pitch_module = types.ModuleType("pipeline.pitch")
        pitch_module._rmvpe = object()

        torch_module = types.ModuleType("torch")
        torch_module.cuda = types.SimpleNamespace(is_available=lambda: False)

        with patch.dict(
            sys.modules,
            {
                "pipeline.convert": convert_module,
                "pipeline.pitch": pitch_module,
                "torch": torch_module,
            },
        ):
            Trainer._free_gpu()

        self.assertEqual(hubert_cache, {})
        self.assertIs(convert_module._hubert, hubert_cache)
        self.assertIsNone(pitch_module._rmvpe)


if __name__ == "__main__":
    unittest.main()
