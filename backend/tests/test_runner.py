import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from pipeline.params import OUTPUT_MODES, PRESETS, parse_params
from runner import (
    _activate_detected_second_singer,
    _artifact_reduction_params,
    _backing_activity_stats,
    _backing_conversion_params,
    _can_reuse_conversion_cache,
    _converted_cache_path,
    _export_original_vocals,
    _run_pipeline,
    _source_split_conversion_params,
    _should_offer_singer_confirmation,
)


class BackingConversionParamsTests(unittest.TestCase):
    def test_artifact_reduction_uses_gentler_rvc_settings_without_mutating_source(self):
        params = parse_params({
            "pitch_method": "harvest",
            "index_rate": 0.8,
            "protect": 0.4,
            "filter_radius": 3,
            "auto_tune": 0.8,
            "vibrato": 0.4,
            "octave_guard": False,
        })

        refined = _artifact_reduction_params(params)

        self.assertEqual(refined.pitch_method, "rmvpe")
        self.assertEqual(refined.index_rate, 0.1)
        self.assertEqual(refined.protect, 0.05)
        self.assertEqual(refined.filter_radius, 5)
        self.assertEqual(refined.auto_tune, 0.1)
        self.assertEqual(refined.vibrato, 1.0)
        self.assertTrue(refined.octave_guard)
        self.assertEqual(refined.orig_mix, 0.12)
        self.assertEqual(params.index_rate, 0.8)
        self.assertEqual(params.vibrato, 0.4)

    def test_artifact_reduction_preserves_more_conservative_values(self):
        params = parse_params({
            "index_rate": 0.03,
            "protect": 0.02,
            "filter_radius": 6,
            "auto_tune": 0.05,
            "orig_mix": 0.2,
        })

        refined = _artifact_reduction_params(params)

        self.assertEqual(refined.index_rate, 0.03)
        self.assertEqual(refined.protect, 0.02)
        self.assertEqual(refined.filter_radius, 6)
        self.assertEqual(refined.auto_tune, 0.05)
        self.assertEqual(refined.orig_mix, 0.2)
    def test_original_vocals_output_mode_is_supported(self):
        params = parse_params({"output_mode": "original_vocals"})

        self.assertIn("original_vocals", OUTPUT_MODES)
        self.assertEqual(params.output_mode, "original_vocals")

    def test_original_vocals_export_is_byte_for_byte_unmodified_wav(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "separated-vocals.wav"
            source_bytes = b"original separated vocal audio"
            source.write_bytes(source_bytes)
            reports = []

            with patch("config.OUTPUT_DIR", root / "output"):
                result = _export_original_vocals(
                    source,
                    "1234abcd",
                    lambda *args: reports.append(args),
                    lambda: None,
                    preview=True,
                )

            final = root / "output" / "1234abcd_final.wav"
            vocals = root / "output" / "1234abcd_vocals.wav"
            self.assertEqual(final.read_bytes(), source_bytes)
            self.assertEqual(vocals.read_bytes(), source_bytes)
            self.assertEqual(result["output_ext"], "wav")
            self.assertTrue(result["preview"])
            self.assertEqual(result["download_url"], "/download/1234abcd")
            self.assertEqual(result["vocals_url"], "/download/1234abcd?kind=vocals")
            self.assertEqual(reports[-1], (2, 1.0, "Voce originale estratta"))

    def test_cancelled_original_vocals_export_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "separated-vocals.wav"
            source.write_bytes(b"vocal data")
            checks = iter((None, RuntimeError("cancelled")))

            def check():
                result = next(checks)
                if result:
                    raise result

            with patch("config.OUTPUT_DIR", root / "output"):
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    _export_original_vocals(source, "1234abcd", lambda *_args: None, check)

            self.assertFalse((root / "output" / "1234abcd_final.wav").exists())
            self.assertFalse((root / "output" / "1234abcd_vocals.wav").exists())

    def test_original_vocals_pipeline_skips_voice_conversion_and_mix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            song = root / "song.wav"
            separated_vocals = root / "separated-vocals.wav"
            separated_instrumental = root / "instrumental.wav"
            sf.write(song, np.zeros(4000, dtype=np.float32), 16000)
            sf.write(separated_vocals, np.ones(4000, dtype=np.float32) * 0.1, 16000)
            sf.write(separated_instrumental, np.zeros(4000, dtype=np.float32), 16000)

            separate_module = types.ModuleType("pipeline.separate")
            separate_module.Cancelled = type("Cancelled", (Exception,), {})
            separate_module.separate_track = lambda *_args, **_kwargs: {
                "vocals": str(separated_vocals),
                "instrumental": str(separated_instrumental),
                "cached": False,
            }
            separate_module.split_lead_backing_vocals = lambda *_args, **_kwargs: self.fail(
                "original-vocals export must not split or convert additional stems"
            )
            convert_module = types.ModuleType("pipeline.convert")
            convert_module.hub = types.SimpleNamespace(
                get=lambda *_args: self.fail("original-vocals export must skip RVC")
            )
            mix_module = types.ModuleType("pipeline.mix")
            mix_module.mix_final = lambda *_args, **_kwargs: self.fail(
                "original-vocals export must skip mixing and effects"
            )
            gpu_module = types.ModuleType("gpu_routes")
            gpu_module.use_gpu = lambda *_args: None
            gpu_module.gpu_device = lambda *_args: "cpu"
            job = {
                "id": "1234abcd",
                "name": "Song",
                "_spec": {
                    "_song_path": str(song),
                    "mode": "rvc",
                    "model": None,
                    "params": {"output_mode": "original_vocals"},
                },
            }
            reports = []
            with (
                patch.dict(sys.modules, {
                    "gpu_routes": gpu_module,
                    "pipeline.separate": separate_module,
                    "pipeline.convert": convert_module,
                    "pipeline.mix": mix_module,
                }),
                patch("config.OUTPUT_DIR", root / "output"),
            ):
                result = _run_pipeline(
                    job,
                    lambda *args: reports.append(args),
                    threading.Event(),
                )

            self.assertEqual(result["output_ext"], "wav")
            self.assertEqual(
                (root / "output" / "1234abcd_final.wav").read_bytes(),
                separated_vocals.read_bytes(),
            )
            self.assertTrue(any(message == "Voce originale estratta" for _, _, message in reports))

    def test_quality_presets_select_distinct_speed_and_quality_profiles(self):
        fast = parse_params(PRESETS["veloce"])
        maximum = parse_params(PRESETS["massima"])

        self.assertEqual(fast.sep_model, "htdemucs")
        self.assertEqual(maximum.sep_model, "ensemble_all")
        self.assertEqual(maximum.demucs_shifts, 2)
        self.assertEqual(maximum.demucs_overlap, 0.35)
        self.assertEqual(maximum.pitch_method, "rmvpe")
        self.assertEqual(maximum.index_rate, 0.35)
        self.assertEqual(maximum.protect, 0.25)
        self.assertEqual(maximum.filter_radius, 5)
        self.assertEqual(maximum.orig_mix, 0.0)

    def test_detected_second_singer_activates_second_model_only_after_selection(self):
        params = parse_params({"index_rate": 0.8, "voice_source_split": False})

        unchanged = _activate_detected_second_singer(params, {"model2": None})
        converted = _activate_detected_second_singer(params, {"model2": "bruno"})

        self.assertFalse(unchanged.voice_source_split)
        self.assertTrue(converted.voice_source_split)
        self.assertEqual(converted.pitch_method, "rmvpe")
        self.assertEqual(converted.index_rate, 0.5)
        self.assertEqual(params.index_rate, 0.8)

    def test_singer_confirmation_is_only_offered_for_single_model_rvc(self):
        callback = lambda *_args: True

        self.assertTrue(_should_offer_singer_confirmation("rvc", None, callback))
        self.assertFalse(_should_offer_singer_confirmation("rvc", "second-model", callback))
        self.assertFalse(_should_offer_singer_confirmation("seedvc", None, callback))
        self.assertFalse(_should_offer_singer_confirmation("rvc", None, None))

    def test_source_split_uses_stable_pitch_and_less_aggressive_index(self):
        params = parse_params({
            "pitch_method": "fcpe",
            "index_rate": 0.75,
            "protect": 0.4,
            "filter_radius": 3,
            "vibrato": 0.8,
        })

        quality = _source_split_conversion_params(params)

        self.assertEqual(quality.pitch_method, "rmvpe")
        self.assertEqual(quality.index_rate, 0.5)
        self.assertEqual(quality.protect, 0.35)
        self.assertEqual(quality.filter_radius, 5)
        self.assertEqual(quality.vibrato, 0.8)
        self.assertEqual(params.pitch_method, "fcpe")
        self.assertEqual(params.index_rate, 0.75)

    def test_source_split_preserves_already_gentle_conversion_settings(self):
        params = parse_params({
            "pitch_method": "crepe",
            "index_rate": 0.2,
            "protect": 0.1,
            "filter_radius": 6,
        })

        quality = _source_split_conversion_params(params)

        self.assertEqual(quality.pitch_method, "rmvpe")
        self.assertEqual(quality.index_rate, 0.2)
        self.assertEqual(quality.protect, 0.1)
        self.assertEqual(quality.filter_radius, 6)

    def test_uses_gentler_settings_for_backing_stems(self):
        params = parse_params({
            "index_rate": 0.75,
            "protect": 0.4,
            "filter_radius": 3,
            "vibrato": 0.8,
            "f0_up_key": 2,
            "duet_pitch2": 5,
        })

        backing = _backing_conversion_params(params)

        self.assertEqual(backing.index_rate, 0.35)
        self.assertEqual(backing.protect, 0.25)
        self.assertEqual(backing.filter_radius, 5)
        self.assertEqual(backing.vibrato, 0.5)
        self.assertEqual(backing.f0_up_key, 7)
        self.assertEqual(backing.vocal_clean, 0.2)
        self.assertEqual(params.index_rate, 0.75)
        self.assertEqual(params.filter_radius, 3)

    def test_detects_intermittent_backing_below_global_rms_threshold(self):
        import numpy as np

        lead = np.ones(10_000, dtype=np.float32)
        backing = np.zeros_like(lead)
        backing[4_000:5_000] = 0.1

        global_ratio, active, total = _backing_activity_stats(lead, backing, sr=1_000)

        self.assertLess(global_ratio, 0.06)
        self.assertEqual(active, 2)
        self.assertEqual(total, 20)

    def test_detects_quiet_backing_in_a_single_short_section(self):
        import numpy as np

        lead = np.ones(10_000, dtype=np.float32)
        backing = np.zeros_like(lead)
        backing[4_000:4_500] = 0.04

        global_ratio, active, total = _backing_activity_stats(lead, backing, sr=1_000)

        self.assertLess(global_ratio, 0.01)
        self.assertEqual(active, 1)
        self.assertEqual(total, 20)

    def test_ignores_consistently_quiet_backing_leakage(self):
        import numpy as np

        lead = np.ones(10_000, dtype=np.float32)
        backing = np.full_like(lead, 0.03)

        _, active, total = _backing_activity_stats(lead, backing, sr=1_000)

        self.assertEqual(active, 0)
        self.assertEqual(total, 20)

    def test_split_mode_does_not_reuse_single_voice_conversion_cache(self):
        self.assertTrue(_can_reuse_conversion_cache(parse_params({"use_cache": True})))
        self.assertFalse(_can_reuse_conversion_cache(parse_params({
            "use_cache": True,
            "voice_source_split": True,
        })))

    def test_converted_audio_cache_is_scoped_to_its_job(self):
        params = parse_params({"use_cache": True})
        spec = {"model": "voice"}
        with tempfile.TemporaryDirectory() as temp:
            with patch("config.CACHE_DIR", Path(temp)):
                first = _converted_cache_path("11111111", spec, params)
                resumed = _converted_cache_path("11111111", spec, params)
                another_song = _converted_cache_path("22222222", spec, params)

        self.assertEqual(first, resumed)
        self.assertNotEqual(first, another_song)

    def test_does_not_make_already_gentle_settings_more_aggressive(self):
        params = parse_params({
            "index_rate": 0.2,
            "protect": 0.1,
            "filter_radius": 6,
            "vibrato": 0.3,
            "f0_up_key": 24,
            "duet_pitch2": 8,
        })

        backing = _backing_conversion_params(params)

        self.assertEqual(backing.index_rate, 0.2)
        self.assertEqual(backing.protect, 0.1)
        self.assertEqual(backing.filter_radius, 6)
        self.assertEqual(backing.vibrato, 0.3)
        self.assertEqual(backing.f0_up_key, 24)


if __name__ == "__main__":
    unittest.main()
