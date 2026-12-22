import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.convert import RVCConverter, _probe_faiss_index


class FaissIndexSafetyTests(unittest.TestCase):
    def test_native_search_crash_disables_index_without_using_it_in_app_process(self):
        index = types.SimpleNamespace(d=768, ntotal=8)
        faiss = types.SimpleNamespace(
            read_index=lambda _path: index,
            extract_index_ivf=lambda _index: types.SimpleNamespace(nprobe=1, make_direct_map=lambda: None),
        )
        converter = object.__new__(RVCConverter)
        converter.index = None
        converter.big_npy = None
        converter.name = "test"

        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            (model_dir / "index.index").touch()
            with patch.dict(sys.modules, {"faiss": faiss}), patch(
                "pipeline.convert._probe_faiss_index",
                return_value=(False, "processo di verifica terminato con codice 3221225477"),
            ):
                converter._load_index(model_dir)

        self.assertIsNone(converter.index)

    def test_failed_native_probe_reports_a_safe_fallback(self):
        with patch(
            "pipeline.convert.subprocess.run",
            return_value=types.SimpleNamespace(returncode=3221225477, stderr="", stdout=""),
        ):
            safe, reason = _probe_faiss_index(Path("broken.index"))

        self.assertFalse(safe)
        self.assertIn("3221225477", reason)

    def test_probe_timeout_reports_a_safe_fallback(self):
        import subprocess

        with patch("pipeline.convert.subprocess.run", side_effect=subprocess.TimeoutExpired("python", 30)):
            safe, reason = _probe_faiss_index(Path("slow.index"))

        self.assertFalse(safe)
        self.assertIn("scaduta", reason)


if __name__ == "__main__":
    unittest.main()
