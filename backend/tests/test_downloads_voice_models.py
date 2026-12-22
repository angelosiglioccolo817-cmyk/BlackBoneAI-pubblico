import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import downloads
from downloads import DownloadManager, _VoiceModelsParser


class VoiceModelsCatalogTests(unittest.TestCase):
    def test_component_download_progress_updates_job_bytes_and_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            job = manager._new_job("music_generator", "ACE-Step", "music_ai")

            class Process:
                stdout = [
                    downloads.MUSIC_PROGRESS_PREFIX
                    + '{"received": 524288000, "total": 1048576000, "message": "Download ACE-Step: ace_step_transformer"}\n'
                ]
                returncode = 0

                def wait(self):
                    return self.returncode

            with patch("downloads.subprocess.Popen", return_value=Process()):
                manager._run_component_process(job, ["python"], "Download modello")

        self.assertEqual(job["received"], 524288000)
        self.assertEqual(job["total"], 1048576000)
        self.assertEqual(job["percent"], 50.0)
        self.assertEqual(job["message"], "Download ACE-Step: ace_step_transformer")

    def test_custom_site_url_without_extension_can_download_selected_model_format(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            job = manager._new_job(None, "Voce: Custom", "voice")
            downloaded = []

            def fake_fetch(_job, _url, dest, _max_bytes):
                downloaded.append(dest.name)
                dest.write_bytes(b"safe-test-model")

            with patch.object(manager, "_fetch", side_effect=fake_fetch), \
                    patch.object(manager, "_validator"):
                manager._do_voice(
                    job,
                    "https://voices.example/download?id=123",
                    "Custom",
                    "",
                    "pth",
                )
            installed_model = root / "models" / "rvc" / "Custom" / "model.pth"
            model_installed = installed_model.is_file()

        self.assertEqual(downloaded, ["download.pth"])
        self.assertTrue(model_installed)

    def test_start_voice_rejects_unsupported_custom_site_file_format(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")

            with self.assertRaisesRegex(ValueError, r"automatico, \.pth oppure \.zip"):
                manager.start_voice("https://voices.example/model.pth", "Custom", file_type="exe")

    def test_music_generator_is_optional_and_requires_the_model_and_dependencies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            catalog_item = next(item for item in manager.catalog() if item["key"] == "music_generator")
            item = manager._item("music_generator")

            self.assertFalse(catalog_item["required"])
            self.assertFalse(catalog_item["installed"])
            self.assertEqual(catalog_item["group"], "componenti")
            self.assertEqual(catalog_item["size_mb"], 8300)
            self.assertEqual(item["kind"], "music_ai")

            job = manager._new_job("music_generator", "ACE-Step", "music_ai")
            calls = []
            download_script = []

            def fake_process(_job, args, message, tail_limit=8, env=None):
                calls.append((args, message, env))
                if message.startswith("Download del modello"):
                    download_script.append(args[3])
                    for name in downloads.MUSIC_MODEL_DIRS:
                        model_dir = item["dest"] / name
                        model_dir.mkdir(parents=True, exist_ok=True)
                        weight = (
                            "model.safetensors" if name == "umt5-base"
                            else "diffusion_pytorch_model.safetensors"
                        )
                        (model_dir / weight).write_bytes(b"weights")

            with patch.object(manager, "_run_component_process", side_effect=fake_process), \
                    patch("importlib.util.find_spec", return_value=object()), \
                    patch("importlib.import_module", return_value=types.SimpleNamespace(ACEStepPipeline=object)), \
                    patch("importlib.metadata.version", return_value="4.50.0"):
                manager._install_music_component(job, manager._item("music_generator"))
                installed = manager._is_installed(manager._item("music_generator"))

            self.assertTrue(installed)
            self.assertTrue(item["marker"].is_file())
            self.assertEqual(len(calls), 3)
            self.assertFalse({"torch", "torchaudio", "torchvision"} & set(calls[0][0]))
            self.assertEqual(len(download_script), 1)
            compile(download_script[0], "<ace-step-download>", "exec")

            class FakeTqdm:
                def __init__(self, *args, **kwargs):
                    self.n = kwargs.get("initial", 0)
                    self.total = kwargs.get("total")
                    self.desc = kwargs.get("desc")

                def update(self, amount=1):
                    self.n += amount

            progress_module = types.ModuleType("huggingface_hub.utils.tqdm")
            progress_module.tqdm = FakeTqdm
            utils_module = types.ModuleType("huggingface_hub.utils")
            utils_module.tqdm = progress_module
            hub_module = types.ModuleType("huggingface_hub")
            hub_module.utils = utils_module
            hub_module.HfApi = lambda: types.SimpleNamespace(
                model_info=lambda *_args, **_kwargs: types.SimpleNamespace(
                    siblings=[types.SimpleNamespace(size=10_000, rfilename="model.safetensors")]
                )
            )

            def fake_snapshot_download(*, tqdm_class, **_kwargs):
                tqdm_class(total=14, desc="Fetching 14 files")
                file_progress = progress_module.tqdm(total=10_000, desc="ace_step_transformer")
                file_progress.update(2_048)

            hub_module.snapshot_download = fake_snapshot_download
            output = io.StringIO()
            with patch.dict(sys.modules, {
                "huggingface_hub": hub_module,
                "huggingface_hub.utils": utils_module,
                "huggingface_hub.utils.tqdm": progress_module,
            }), patch.object(sys, "argv", ["download", downloads.MUSIC_MODEL_REPO, str(item["dest"])]), \
                    redirect_stdout(output):
                exec(download_script[0], {"__name__": "__main__"})

            progress_events = [
                json.loads(line[len(downloads.MUSIC_PROGRESS_PREFIX):])
                for line in output.getvalue().splitlines()
                if line.startswith(downloads.MUSIC_PROGRESS_PREFIX)
            ]
            self.assertIn(
                {"received": 2048, "total": 10_000, "message": "Download ACE-Step: ace_step_transformer"},
                progress_events,
            )

    def test_music_generator_is_not_installed_when_only_model_configs_exist(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            item = manager._item("music_generator")
            item["marker"].parent.mkdir(parents=True)
            item["marker"].write_text('{"enabled": true}', encoding="utf-8")
            for name in downloads.MUSIC_MODEL_DIRS:
                model_dir = item["dest"] / name
                model_dir.mkdir(parents=True)
                (model_dir / "config.json").write_text("{}", encoding="utf-8")

            with patch("importlib.util.find_spec", return_value=object()), \
                    patch("importlib.metadata.version", return_value="4.50.0"):
                installed = manager._is_installed(item)

        self.assertFalse(installed)

    def test_hugging_face_search_matches_name_prefixes_not_middle_substrings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            manager._get_json = lambda *_args, **_kwargs: [
                {"id": "user/Takanashi_Hoshino", "tags": []},
                {"id": "user/Kanasaki", "tags": []},
            ]

            results = manager.hf_search("hos")
            substring_only = manager.hf_search("anasak")

        self.assertEqual([item["name"] for item in results], ["Takanashi Hoshino"])
        self.assertEqual(substring_only, [])

    def test_parser_extracts_titles_and_direct_download_links(self):
        parser = _VoiceModelsParser()
        parser.feed(
            "<table><tr><td><a href='/model/abc123'>Voice <b>One</b></a>"
            "<button data-clipboard-text='https://huggingface.co/user/repo/resolve/main/voice.zip'></button>"
            "</td></tr></table>"
        )
        highlighted = _VoiceModelsParser()
        highlighted.feed("<tr><a href='/model/trev'>Tr<span>evor</span> The Hedgehog</a></tr>")

        self.assertEqual(
            parser.rows,
            [{
                "id": "abc123",
                "name": "Voice One",
                "download_url": "https://huggingface.co/user/repo/resolve/main/voice.zip",
            }],
        )
        self.assertEqual(highlighted.rows[0]["name"], "Trevor The Hedgehog")

    def test_catalog_search_filters_results_and_only_exposes_supported_hf_files(self):
        html = (
            "<table>"
            "<tr><td><a href='/model/abc123'>Takanashi Hoshino</a>"
            "<button data-clipboard-text='https://huggingface.co/user/repo/resolve/main/voice.zip'></button>"
            "</td></tr>"
            "<tr><td><a href='/model/def456'>Other Voice</a>"
            "<button data-clipboard-text='https://drive.google.com/file/d/123/view'></button>"
            "</td></tr>"
            "<tr><td><a href='/model/ghi789'>Training Voice</a>"
            "<button data-clipboard-text='https://huggingface.co/user/training/resolve/main/voice.pth'></button>"
            "</td></tr>"
            "<tr><td><a href='/model/jkl012'>Hatsune Miku (Hatsune Miku: Project Diva X, Ov2 super train, RMVPE)</a>"
            "<button data-clipboard-text='https://huggingface.co/user/miku/resolve/main/voice.pth'></button>"
            "</td></tr>"
            "</table>"
        )

        class Response:
            status_code = 200

            def __init__(self, table):
                self.data = {
                    "table": table,
                    "pagination": (
                        "<a onclick=\"fetchData(1, 'tr')\">1</a>"
                        "<a onclick=\"fetchData(2, 'tr')\">2</a>"
                        "<a onclick=\"fetchData(12, 'tr')\">12</a>"
                    ),
                }
                self.content = json.dumps(self.data).encode("utf-8")

            def json(self):
                return self.data

        class Session:
            def __init__(self):
                self.requests = []

            def post(self, url, data, **_kwargs):
                self.requests.append((url, data))
                return Response(html)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = Session()
            manager = DownloadManager(root, root / "models", root / "rvc", session=session)
            results = manager.voice_models_search("takanashi")["results"]
            word_prefix_results = manager.voice_models_search("hos")["results"]
            short_prefix_results = manager.voice_models_search("tr")["results"]
            description_prefix_results = manager.voice_models_search("miku")["results"]
            substring_only_results = manager.voice_models_search("kanas")["results"]
            all_results = manager.voice_models_search()["results"]

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "abc123")
        self.assertEqual([item["id"] for item in word_prefix_results], ["abc123"])
        self.assertEqual([item["name"] for item in short_prefix_results], ["Training Voice"])
        self.assertEqual([item["id"] for item in description_prefix_results], ["jkl012"])
        self.assertEqual(substring_only_results, [])
        self.assertEqual(results[0]["download_url"], "https://huggingface.co/user/repo/resolve/main/voice.zip")
        self.assertEqual(results[0]["page_url"], "https://voice-models.com/model/abc123")
        self.assertEqual(all_results[1]["download_url"], "")
        self.assertEqual(len(session.requests), 6)
        self.assertEqual(session.requests[0][0], "https://voice-models.com/fetch_data.php")
        self.assertEqual(session.requests[0][1], {"page": 1, "search": "takanashi"})
        self.assertEqual(manager.voice_models_search("tr")["total_pages"], 12)
        self.assertEqual(len(session.requests), 6)

    def test_voice_models_search_can_load_full_catalog_pages(self):
        class Response:
            status_code = 200

            def __init__(self, model_id, title, page):
                self.data = {
                    "table": f"<tr><a href='/model/{model_id}'>{title}</a></tr>",
                    "pagination": (
                        f"<a onclick=\"fetchData({page}, 'voice')\">{page}</a>"
                        "<a onclick=\"fetchData(3, 'voice')\">3</a>"
                        "<a onclick=\"fetchData(700, 'voice')\">700</a>"
                    ),
                }
                self.content = json.dumps(self.data).encode("utf-8")

            def json(self):
                return self.data

        class Session:
            def __init__(self):
                self.requests = []

            def post(self, url, data, **_kwargs):
                self.requests.append((url, data.copy()))
                if data["page"] == 1:
                    return Response("first", "First Page Voice", 1)
                return Response("older", "Older Catalog Voice", data["page"])

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = Session()
            manager = DownloadManager(root, root / "models", root / "rvc", session=session)
            first = manager.voice_models_search("voice", page=1)
            second = manager.voice_models_search("voice", page=2)
            cached_second = manager.voice_models_search("voice", page=2)

        self.assertEqual(first["results"][0]["id"], "first")
        self.assertTrue(first["has_more"])
        self.assertEqual(first["total_pages"], 700)
        self.assertEqual(second["results"][0]["id"], "older")
        self.assertTrue(second["has_more"])
        self.assertEqual(second, cached_second)
        self.assertEqual(len(session.requests), 2)


if __name__ == "__main__":
    unittest.main()
