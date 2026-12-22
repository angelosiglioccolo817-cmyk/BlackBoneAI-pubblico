import os
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import MagicMock, patch

import downloads
from downloads import DownloadManager
from yue2_studio import YuE2StudioService


class YuE2StudioTests(unittest.TestCase):
    def test_studio_requires_the_separate_runtime_installation(self):
        with tempfile.TemporaryDirectory() as temp:
            service = YuE2StudioService(Path(temp))
            with self.assertRaisesRegex(RuntimeError, "Installa YuE2 Groove"):
                service.start()

    def test_studio_starts_on_loopback_and_uses_isolated_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = YuE2StudioService(root)
            service.python.parent.mkdir(parents=True)
            service.python.touch()
            (root / "installed.json").write_text('{"enabled": true}', encoding="utf-8")
            process = MagicMock()
            process.poll.return_value = None
            response = MagicMock()
            response.status = 200
            response.__enter__.return_value = response
            response.__exit__.return_value = None

            with patch.object(service, "_available_port", return_value=7860), \
                    patch("yue2_studio.subprocess.Popen", return_value=process) as popen, \
                    patch("yue2_studio.urlopen", return_value=response):
                studio_url = service.start()
                parsed = urlsplit(studio_url)
                self.assertEqual(parsed.hostname, "127.0.0.1")
                self.assertEqual(parsed.port, 7860)
                self.assertEqual(parsed.username, "blackbone")
                args, kwargs = popen.call_args
                self.assertEqual(args[0][0], str(service.python))
                self.assertIn("--view", args[0])
                self.assertIn("--auth", args[0])
                self.assertEqual(kwargs["env"]["YUE2_GROOVE_HOST"], "127.0.0.1")
                self.assertEqual(kwargs["env"]["YUE2_GROOVE_SETTINGS"], str(root / "settings.json"))
                service.stop()

            process.terminate.assert_called_once()

    def test_yue2_installation_uses_an_isolated_cuda_venv_and_installs_gguf(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root / "backend", root / "models", root / "rvc")
            item = next(item for item in manager._items if item["key"] == "yue2_groove")
            calls = []

            def fake_run(_job, args, _message, **_kwargs):
                calls.append(args)
                if args[1:3] == ["-m", "venv"]:
                    venv_python = Path(args[3]) / (
                        "Scripts/python.exe" if os.name == "nt" else "bin/python"
                    )
                    venv_python.parent.mkdir(parents=True)
                    venv_python.touch()

            with patch.object(manager, "_run_component_process", side_effect=fake_run):
                manager._install_yue2_component({"id": "test"}, item)

            isolated_python = str(item["dest"] / "venv" / (
                "Scripts/python.exe" if os.name == "nt" else "bin/python"
            ))
            self.assertEqual(calls[0][1:3], ["-m", "venv"])
            self.assertIn(f"yue2-groove[yue2,gguf]=={downloads.YUE2_GROOVE_VERSION}", calls[2])
            self.assertIn("torch==2.10.0", calls[3])
            self.assertTrue(any("cu128" in value for value in calls[3]))
            self.assertEqual(calls[4][1:4], ["-m", "yue2_groove.gguf_engine", "install"])
            self.assertTrue(all(call[0] == isolated_python for call in calls[1:6]))
            self.assertEqual(calls[6][1:], ["-c", "from demucs.pretrained import get_model; get_model('htdemucs')"])
            self.assertTrue(item["marker"].is_file())
            self.assertTrue(manager._is_installed(item))

    def test_gradio_client_uses_native_generate_defaults_and_instrumental_template(self):
        import sys
        import yue2_gradio_client

        with tempfile.TemporaryDirectory() as temp:
            audio_path = Path(temp) / "generated.flac"
            audio_path.touch()
            submitted = {}

            class FakeJob:
                def done(self):
                    return True

                def result(self):
                    return [str(audio_path), "", "", [], True, True, temp]

            class FakeClient:
                def __init__(self, _url, auth, verbose):
                    self.auth = auth
                    self.config = {
                        "components": [
                            {"id": index, "props": {"value": f"default-{index}"}}
                            for index in range(36)
                        ],
                        "dependencies": [
                            {"api_name": "generate", "inputs": list(range(36))}
                        ],
                    }

                def submit(self, *inputs, api_name):
                    submitted["inputs"] = inputs
                    submitted["api_name"] = api_name
                    return FakeJob()

            fake_module = type("FakeGradioClient", (), {"Client": FakeClient})
            request = {
                "url": "http://127.0.0.1:7860/",
                "auth": ["blackbone", "secret"],
                "style": "instrumental backing",
                "lyrics": "[Verse]\n\n\n[Chorus]\n\n\n",
                "seed": 1234,
                "job_id": "abcdef12",
                "cancel_file": str(Path(temp) / "cancel"),
            }
            with patch.dict(sys.modules, {"gradio_client": fake_module}):
                result = yue2_gradio_client._generate(request)

        self.assertEqual(result, str(audio_path))
        self.assertEqual(submitted["api_name"], "/generate")
        self.assertEqual(submitted["inputs"][0], "instrumental backing")
        self.assertEqual(submitted["inputs"][1], request["lyrics"])
        self.assertEqual(submitted["inputs"][2], "full")
        self.assertEqual(submitted["inputs"][3], 1234)
        self.assertEqual(submitted["inputs"][6], "abcdef12")


if __name__ == "__main__":
    unittest.main()
