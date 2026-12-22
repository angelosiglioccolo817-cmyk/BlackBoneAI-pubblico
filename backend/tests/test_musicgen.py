import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

import musicgen
from musicgen import (
    MusicGenerationManager,
    analyze_audio,
    build_music_prompt,
    generate_ace_step,
    generate_yue2,
    render_base,
)


class MusicGenerationTests(unittest.TestCase):
    def test_yue2_backing_track_removes_generated_vocals_and_preserves_uploaded_vocal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vocal = root / "vocal.wav"
            generated_instrumental = root / "generated-instrumental.wav"
            sample_rate = 22050
            samples = np.arange(sample_rate * 21, dtype=np.float32) / sample_rate
            vocal_audio = (0.2 * np.sin(2 * np.pi * 220 * samples[:sample_rate * 20])).astype(np.float32)
            instrumental_audio = (0.12 * np.cos(2 * np.pi * 330 * samples)).astype(np.float32)
            sf.write(vocal, vocal_audio, sample_rate)
            sf.write(generated_instrumental, instrumental_audio, sample_rate)
            stored_vocal, _ = sf.read(vocal, dtype="float32")
            observed = {}

            class FakeStudio:
                def generate(self, **kwargs):
                    observed["style"] = kwargs["style"]
                    observed["lyrics"] = kwargs["lyrics"]
                    observed["seed"] = kwargs["seed"]
                    sf.write(kwargs["output_path"], instrumental_audio, sample_rate)

            def fake_separate(path, _job_id, **kwargs):
                observed["separation"] = (Path(path), kwargs["model"], kwargs["device"])
                return {
                    "instrumental": str(generated_instrumental),
                    "vocals": str(root / "generated-vocals.wav"),
                }

            separator = types.ModuleType("pipeline.separate")
            separator.separate_track = fake_separate
            reports = []
            analysis = {
                "tonic": 9, "mode": "minor", "bpm": 120.0, "duration": 20.0,
                "groove": [], "chords": [],
            }
            options = {
                "bpm": 120, "key": "auto", "style": "auto", "preset": "balanced",
                "description": "warm piano", "duration": 60, "similarity": 70,
                "match_vocal_duration": True, "follow_reference_tempo": True, "seed": 1234,
            }
            with patch.dict("sys.modules", {"pipeline.separate": separator}), \
                    patch("musicgen.analyze_audio", return_value=analysis):
                result = generate_yue2(
                    job_id="abcdef12",
                    vocal_path=vocal,
                    reference_path=None,
                    options=options,
                    output_dir=root / "storage" / "output",
                    studio=FakeStudio(),
                    report=lambda stage, fraction, message: reports.append(
                        (stage, fraction, message)
                    ),
                    cancel_event=threading.Event(),
                )
                output, output_rate = sf.read(
                    root / "storage" / "output" / "abcdef12_final.wav", dtype="float32"
                )

        self.assertEqual(output_rate, sample_rate)
        self.assertEqual(len(output), len(stored_vocal))
        np.testing.assert_allclose(output, stored_vocal + instrumental_audio[:len(stored_vocal)] * 0.25, atol=1e-6)
        self.assertIn("no lyrics, singing, humming", observed["style"])
        self.assertIn("[Verse]", observed["lyrics"])
        self.assertEqual(observed["seed"], 1234)
        self.assertEqual(observed["separation"][1:], ("htdemucs", "cpu"))
        self.assertTrue(result["music_result"]["vocal_separation"])
        self.assertEqual(result["music_result"]["key"], "A minor")
        self.assertFalse(vocal.exists())
        self.assertEqual(reports[-1][0], 2)

    def test_ace_step_pipeline_can_be_released_before_switching_engines(self):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=Mock())
        with patch.dict("sys.modules", {"torch": torch}), patch.object(musicgen, "_PIPELINE", object()):
            musicgen.unload_ace_step_pipeline()
        torch.cuda.empty_cache.assert_called_once_with()

    def test_ace_step_prompt_uses_the_selected_production_style_and_instrumental_constraints(self):
        prompt, style = build_music_prompt(
            style="auto", preset="none", description="dark heavy bass, strong drums",
            bpm=128, key="A minor", has_vocal=True, has_reference=True, seed=99,
        )

        self.assertEqual(style, "heavy_bass")
        self.assertIn("Target tempo approximately 128 BPM", prompt)
        self.assertIn("Target key A minor", prompt)
        self.assertIn("no singing", prompt)
        self.assertIn("do not repeat one short loop", prompt)
        self.assertIn("without copying vocals", prompt)
        self.assertNotIn("balanced mix", prompt)

    def test_ace_step_generation_separates_reference_and_uses_the_shared_queue_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoints"
            checkpoint.mkdir()
            for model_dir, weight_name in (
                ("music_dcae_f8c8", "diffusion_pytorch_model.safetensors"),
                ("music_vocoder", "diffusion_pytorch_model.safetensors"),
                ("ace_step_transformer", "diffusion_pytorch_model.safetensors"),
                ("umt5-base", "model.safetensors"),
            ):
                directory = checkpoint / model_dir
                directory.mkdir()
                (directory / weight_name).write_bytes(b"weights")
            vocal = root / "vocal.wav"
            reference = root / "reference.wav"
            instrumental = root / "separated-instrumental.wav"
            sample_rate = 22050
            samples = np.arange(sample_rate * 2, dtype=np.float32) / sample_rate
            original_vocal = (0.2 * np.sin(2 * np.pi * 220 * samples)).astype(np.float32)
            reference_audio = (0.1 * np.sin(2 * np.pi * 110 * samples)).astype(np.float32)
            instrumental_audio = (0.1 * np.cos(2 * np.pi * 330 * samples)).astype(np.float32)
            original_vocal[1] = 1.0
            instrumental_audio[1] = 0.5
            sf.write(vocal, original_vocal, sample_rate)
            sf.write(reference, reference_audio, sample_rate)
            sf.write(instrumental, instrumental_audio, sample_rate)
            import librosa

            stored_vocal, stored_vocal_rate = librosa.load(str(vocal), sr=None, mono=False)
            stored_instrumental, _ = sf.read(instrumental, dtype="float32")
            observed = {}

            class FakePipeline:
                def __call__(self, **kwargs):
                    observed["pipeline"] = kwargs
                    for _ in ace_step_module.tqdm(range(3), total=3):
                        pass
                    output_path = Path(kwargs["save_path"])
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    generated_vocal = original_vocal * 0.7
                    sf.write(
                        output_path, generated_vocal + instrumental_audio * 0.5, sample_rate
                    )

            def fake_separate(path, _job_id, **_kwargs):
                observed.setdefault("separated_paths", []).append(Path(path))
                return {"instrumental": str(instrumental), "vocals": str(root / "reference-vocals.wav")}

            separator = types.ModuleType("pipeline.separate")
            separator.separate_track = fake_separate

            def fake_condition(path, vocal_path, instrumental_path, duration, similarity):
                observed["conditioning"] = (vocal_path, instrumental_path, duration, similarity)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"condition")

            analysis = {
                "tonic": 9, "mode": "minor", "bpm": 100.0, "duration": 20.0,
                "groove": [], "chords": [],
            }
            reports = []
            ace_step_module = types.ModuleType("acestep.pipeline_ace_step")
            ace_step_module.tqdm = lambda iterable, **_kwargs: iterable
            options = {
                "bpm": 120, "key": "auto", "style": "auto", "preset": "balanced",
                "description": "heavy bass", "duration": 30, "similarity": 60,
                "match_vocal_duration": False, "follow_reference_tempo": True, "seed": 321,
            }
            with patch.dict("sys.modules", {
                    "pipeline.separate": separator,
                    "acestep.pipeline_ace_step": ace_step_module,
            }), \
                    patch("musicgen.analyze_audio", return_value=analysis) as analyze, \
                    patch("musicgen._write_conditioning_audio", side_effect=fake_condition), \
                    patch("musicgen._get_ace_step_pipeline", return_value=FakePipeline()):
                result = generate_ace_step(
                    job_id="abcdef12",
                    vocal_path=vocal,
                    reference_path=reference,
                    options=options,
                    checkpoint_dir=checkpoint,
                    output_dir=root / "storage" / "output",
                    report=lambda stage, fraction, message: reports.append((stage, fraction, message)),
                    cancel_event=threading.Event(),
                )
                output = root / "storage" / "output" / "abcdef12_final.wav"
                output_exists = output.is_file()
                mixed, mixed_rate = sf.read(output, dtype="float32")

        self.assertTrue(output_exists)
        self.assertEqual(mixed_rate, sample_rate)
        self.assertEqual(stored_vocal_rate, sample_rate)
        self.assertEqual(result["duration"], 2.0)
        np.testing.assert_allclose(mixed, stored_vocal + stored_instrumental * 0.25, atol=1e-6)
        self.assertEqual(analyze.call_args_list[1].args[0], instrumental)
        self.assertEqual(observed["conditioning"][0], vocal)
        self.assertEqual(observed["conditioning"][1], instrumental)
        self.assertEqual(observed["separated_paths"][-1], output)
        self.assertTrue(observed["pipeline"]["audio2audio_enable"])
        self.assertEqual(observed["pipeline"]["manual_seeds"], [321])
        self.assertEqual(result["download_url"], "/download/abcdef12")
        self.assertEqual(result["music_result"]["bpm"], 108.0)
        self.assertTrue(result["music_result"]["reference_used"])
        step_reports = [entry for entry in reports if "passaggio" in entry[2]]
        for entry, expected in zip(step_reports, (0.36, 0.64, 0.92)):
            self.assertAlmostEqual(entry[1], expected)
        self.assertTrue(step_reports[-1][2].endswith("passaggio 3/3"))
        self.assertEqual(reports[-1][0], 2)
        self.assertFalse(vocal.exists())
        self.assertFalse(reference.exists())

    def test_ace_step_generation_reports_missing_model_instead_of_falling_back(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "ACE-Step non e' installato"):
                generate_ace_step(
                    job_id="abcdef12",
                    vocal_path=None,
                    reference_path=None,
                    options={
                        "bpm": 120, "key": "C minor", "style": "auto", "preset": "balanced",
                        "description": "", "duration": 15, "similarity": 0,
                        "match_vocal_duration": False, "follow_reference_tempo": False,
                    },
                    checkpoint_dir=root / "missing",
                    output_dir=root / "output",
                    report=lambda *_args: None,
                    cancel_event=threading.Event(),
                )

    def test_ace_step_generation_reports_an_incomplete_model_download(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "incomplete"
            for model_dir in ("music_dcae_f8c8", "music_vocoder", "ace_step_transformer", "umt5-base"):
                directory = checkpoint / model_dir
                directory.mkdir(parents=True)
                (directory / "config.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "download e' incompleto.*Scarica > Componenti"):
                generate_ace_step(
                    job_id="abcdef12",
                    vocal_path=None,
                    reference_path=None,
                    options={
                        "bpm": 120, "key": "C minor", "style": "auto", "preset": "balanced",
                        "description": "", "duration": 15, "similarity": 0,
                        "match_vocal_duration": False, "follow_reference_tempo": False,
                    },
                    checkpoint_dir=checkpoint,
                    output_dir=root / "output",
                    report=lambda *_args: None,
                    cancel_event=threading.Event(),
                )

    def test_generates_a_wav_at_reference_tempo_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "base.wav"
            progress = []
            result = render_base(
                output,
                bpm=120,
                key="D major",
                style="heavy_bass",
                duration=15,
                similarity=100,
                reference={
                    "tonic": 0,
                    "mode": "major",
                    "bpm": 100,
                    "chords": [
                        {"degree": 0, "quality": "major"},
                        {"degree": 7, "quality": "major"},
                        {"degree": 9, "quality": "minor"},
                        {"degree": 5, "quality": "major"},
                    ],
                },
                seed=123,
                progress_cb=lambda fraction, _stage: progress.append(fraction),
            )
            audio, sample_rate = sf.read(output)

        self.assertEqual(sample_rate, 22050)
        self.assertEqual(audio.shape, (15 * sample_rate, 2))
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(float(np.max(np.abs(audio))), 0.05)
        self.assertEqual(result["bpm"], 100.0)
        self.assertEqual(result["key"], "D major")
        self.assertTrue(result["reference_used"])
        self.assertEqual(result["similarity"], 100)
        self.assertTrue(all(a <= b for a, b in zip(progress, progress[1:])))
        self.assertEqual(progress[-1], 1.0)

    def test_rejects_invalid_duration_and_style(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "base.wav"
            with self.assertRaisesRegex(ValueError, "durata"):
                render_base(output, bpm=120, key="C minor", style="trap", duration=10)
            with self.assertRaisesRegex(ValueError, "Stile"):
                render_base(output, bpm=120, key="C minor", style="unknown", duration=15)

    def test_analyzes_reference_tempo_groove_and_harmony(self):
        with tempfile.TemporaryDirectory() as temp:
            reference = Path(temp) / "reference.wav"
            render_base(reference, bpm=120, key="C major", style="house", duration=16, seed=4)

            result = analyze_audio(reference)

        self.assertGreaterEqual(result["bpm"], 60)
        self.assertLessEqual(result["bpm"], 200)
        self.assertEqual(len(result["groove"]), 8)
        self.assertTrue(result["chords"])
        self.assertIn(result["mode"], ("major", "minor"))

    def test_manager_finishes_and_exposes_only_completed_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = MusicGenerationManager(root / "storage", root / "output")
            job = manager.create(
                vocal_path=None,
                reference_path=None,
                options={
                    "bpm": 120, "key": "C minor", "style": "trap", "duration": 15,
                    "similarity": 70, "match_vocal_duration": True,
                    "follow_reference_tempo": True,
                },
            )
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                job = manager.get(job["id"])
                if job["status"] != "running":
                    break
                time.sleep(0.05)
            output = manager.result_path(job["id"])
            output_exists = bool(output and output.is_file())

        self.assertEqual(job["status"], "done")
        self.assertTrue(output_exists)
        self.assertTrue(job["download_url"].endswith("/download"))

    def test_reference_analysis_uses_only_the_separated_instrumental(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference_path = root / "reference.wav"
            instrumental_path = root / "instrumental.wav"
            analysis = {
                "tonic": 2, "mode": "minor", "bpm": 100.0,
                "groove": [1.0, 0.4, 0.8, 0.2, 0.6, 0.3, 0.5, 0.1],
                "chords": [{"degree": 0, "quality": "minor"}],
                "duration": 15.0,
            }
            separated = types.ModuleType("pipeline.separate")
            separated.separate_track = lambda *_args, **_kwargs: {
                "vocals": str(root / "vocals.wav"),
                "instrumental": str(instrumental_path),
            }
            observed = {}

            def fake_render(output_path, **kwargs):
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                Path(output_path).write_bytes(b"test wav")
                observed.update(kwargs)
                return {"bpm": 100, "key": "D minor", "style": "Trap", "duration": 15}

            manager = MusicGenerationManager(root / "storage", root / "output")
            with patch.dict("sys.modules", {"pipeline.separate": separated}), \
                    patch("musicgen.analyze_audio", return_value=analysis) as analyze, \
                    patch("musicgen.render_base", side_effect=fake_render):
                job = manager.create(
                    vocal_path=None,
                    reference_path=reference_path,
                    options={
                        "bpm": 120, "key": "auto", "style": "trap", "duration": 15,
                        "similarity": 70, "match_vocal_duration": True,
                        "follow_reference_tempo": True,
                    },
                )
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    job = manager.get(job["id"])
                    if job["status"] != "running":
                        break
                    time.sleep(0.05)

        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(analyze.call_args.args[0], instrumental_path)
        self.assertIs(observed["reference"], analysis)


if __name__ == "__main__":
    unittest.main()
