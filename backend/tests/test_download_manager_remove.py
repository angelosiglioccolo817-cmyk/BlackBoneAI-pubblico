import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import downloads
from downloads import DownloadBusyError, DownloadManager


class DownloadManagerRemoveTests(unittest.TestCase):
    def test_removes_partial_roformer_files_but_keeps_other_cache_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "audio-separator-models"
            cache.mkdir()
            checkpoint, yaml_name = downloads.ROFORMER_MODELS["bs_roformer_model"]
            expected = [
                cache / checkpoint,
                cache / yaml_name,
                cache / f"{checkpoint}.part",
                cache / f"{checkpoint}.123.partial",
            ]
            for path in expected:
                path.write_bytes(b"partial")
            other = cache / "unrelated.ckpt"
            other.write_bytes(b"keep")

            manager = DownloadManager(root, root / "models", root / "rvc")
            item = manager._item("bs_roformer_model")
            item["dest"] = cache / checkpoint
            with patch.object(downloads, "AUDIO_SEPARATOR_MODEL_DIR", cache):
                result = manager.remove("bs_roformer_model")

            self.assertTrue(result["removed"])
            self.assertTrue(all(not path.exists() for path in expected))
            self.assertTrue(other.is_file())

    def test_uninstalls_only_the_selected_optional_package(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            with patch("downloads.subprocess.run", return_value=SimpleNamespace(
                returncode=0, stdout="", stderr=""
            )) as run:
                result = manager.remove("fcpe")

        self.assertTrue(result["restart_required"])
        self.assertEqual(run.call_args.args[0][-2:], ["-y", "torchfcpe"])
        self.assertIn("torchfcpe", run.call_args.args[0])

    def test_speaker_recognition_component_is_available_and_removable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            item = next(
                item for item in manager.catalog()
                if item["key"] == "speaker_diarization"
            )
            with patch("downloads.subprocess.run", return_value=SimpleNamespace(
                returncode=0, stdout="", stderr=""
            )) as run:
                result = manager.remove("speaker_diarization")

        self.assertTrue(item["removable"])
        self.assertTrue(result["restart_required"])
        self.assertIn("resemblyzer", run.call_args.args[0])
        self.assertIn("webrtcvad-wheels", run.call_args.args[0])
        self.assertNotIn("webrtcvad", run.call_args.args[0])
        self.assertEqual(
            manager._item("speaker_diarization")["pip_options"], ["--no-deps"]
        )

    def test_local_enhancement_component_is_available_and_removable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            local_app_data = root / "local"
            model_dir = local_app_data / "DeepFilterNet" / "Cache" / "DeepFilterNet3"
            model_dir.mkdir(parents=True)
            (model_dir / "config.ini").write_text("model config", encoding="utf-8")
            model_archive = model_dir.parent / "DeepFilterNet3.zip"
            model_archive.write_bytes(b"partial")
            manager = DownloadManager(root, root / "models", root / "rvc")
            item = next(
                item for item in manager.catalog()
                if item["key"] == "deepfilternet"
            )
            with patch.dict("os.environ", {"LOCALAPPDATA": str(local_app_data)}), patch(
                "downloads.subprocess.run", return_value=SimpleNamespace(
                    returncode=0, stdout="", stderr=""
                )
            ) as run:
                result = manager.remove("deepfilternet")

        self.assertTrue(item["removable"])
        self.assertTrue(result["restart_required"])
        self.assertIn("deepfilternet", run.call_args.args[0])
        self.assertIn("deepfilterlib", run.call_args.args[0])
        self.assertFalse(model_dir.exists())
        self.assertFalse(model_archive.exists())

    def test_deepfilternet_is_the_only_supported_vocal_enhancer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            keys = {item["key"] for item in manager.catalog()}

        self.assertIn("deepfilternet", keys)
        self.assertNotIn("voicefixer", keys)

    def test_refuses_to_remove_a_component_with_an_active_download(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            job = manager._new_job("rmvpe", "RMVPE", "file")
            job["status"] = "running"

            with self.assertRaises(DownloadBusyError):
                manager.remove("rmvpe")

    def test_catalog_marks_partial_files_as_removable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            part = root / "rmvpe.pt.part"
            part.write_bytes(b"partial")
            manager._item("rmvpe")["dest"] = root / "rmvpe.pt"

            item = next(item for item in manager.catalog() if item["key"] == "rmvpe")

        self.assertFalse(item["installed"])
        self.assertTrue(item["present"])
        self.assertTrue(item["removable"])

    def test_stale_saved_state_does_not_report_missing_weights_as_installed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            state = root / "downloads_done.json"
            state.write_text('["demucs", "hubert"]', encoding="utf-8")
            manager = DownloadManager(root, root / "models", root / "rvc", state_path=state)
            manager._item("demucs")["model"] = "missing_model"
            manager._item("hubert")["repo"] = "missing/model"

            items = {item["key"]: item for item in manager.catalog()}

        self.assertFalse(items["demucs"]["installed"])
        self.assertFalse(items["hubert"]["installed"])


if __name__ == "__main__":
    unittest.main()
