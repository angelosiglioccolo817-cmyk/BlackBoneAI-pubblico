import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from pipeline.separate_chunked import (
    _chunk_activity_message,
    _is_cuda_oom,
    _is_retryable_cuda_error,
    _merge_chunks,
    _next_cuda_retry_chunk_sec,
    _prepare_model_input,
    _prepare_model_download,
    _split_audio,
    _trim_audio_to_original_duration,
    separate_chunked,
)
from pipeline.model_cache import model_cache_lock


class PrepareModelDownloadTests(unittest.TestCase):
    def test_detects_cuda_out_of_memory_for_retry(self):
        error = RuntimeError("CUDA error: out of memory")

        self.assertTrue(_is_cuda_oom(error))
        self.assertTrue(_is_retryable_cuda_error(error))
        self.assertFalse(_is_cuda_oom(RuntimeError("failed finding central directory")))
        self.assertFalse(_is_cuda_oom(RuntimeError("worker out of memory")))

    def test_detects_cuda_unknown_error_for_retry_without_retrying_other_cuda_errors(self):
        self.assertTrue(_is_retryable_cuda_error(RuntimeError("CUDA error: unknown error")))
        self.assertFalse(_is_retryable_cuda_error(RuntimeError("CUDA error: device-side assert triggered")))
        self.assertFalse(_is_retryable_cuda_error(RuntimeError("failed finding central directory")))

    def test_reduces_chunk_size_until_safe_retry_floor(self):
        self.assertEqual(_next_cuda_retry_chunk_sec(15), 7)
        self.assertEqual(_next_cuda_retry_chunk_sec(7), 6)
        self.assertIsNone(_next_cuda_retry_chunk_sec(6))

    def test_chunk_activity_message_reports_chunk_gpu_and_elapsed_time(self):
        self.assertEqual(
            _chunk_activity_message(1, 13, "GPU0-RTX5050"),
            "Sto isolando la voce - Elaborazione chunk 1/13 su GPU0-RTX5050",
        )
        self.assertTrue(
            _chunk_activity_message(1, 13, "GPU0-RTX5050", 125).endswith("da 2 min 5 s")
        )

    def test_cancellation_terminates_the_running_chunk_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.wav"
            sf.write(source, np.ones(4000, dtype=np.float32) * 0.1, 1000)
            cancel_event = threading.Event()
            progress_messages = []

            class FakeProcess:
                terminated = False

                def __init__(self, *_args, **_kwargs):
                    self.returncode = None
                    self.stderr = io.BytesIO()
                    cancel_event.set()

                def poll(self):
                    return self.returncode

                def terminate(self):
                    type(self).terminated = True
                    self.returncode = -15

                def wait(self, timeout=None):
                    return self.returncode

                def kill(self):
                    self.returncode = -9

            with (
                patch.dict(os.environ, {"TEMP": str(root)}),
                patch("pipeline.separate_chunked._prepare_model_download"),
                patch("pipeline.separate_chunked.torch.cuda.device_count", return_value=1),
                patch("pipeline.separate_chunked.subprocess.Popen", FakeProcess),
            ):
                with self.assertRaisesRegex(RuntimeError, "Separazione annullata"):
                    separate_chunked(
                        source,
                        "cancel_test",
                        progress_cb=lambda _fraction, message: progress_messages.append(message),
                        chunk_sec=4,
                        overlap_sec=0,
                        cancel_event=cancel_event,
                    )

            self.assertTrue(FakeProcess.terminated)
            self.assertTrue(any("chunk 1/1 su GPU0" in message for message in progress_messages))
            self.assertFalse((root / f"chunk_sep_cancel_test_{os.getpid()}").exists())

    def test_split_audio_uses_real_overlap_and_keeps_short_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.wav"
            chunk_dir = root / "chunks"
            chunk_dir.mkdir()
            audio = (np.arange(10_500, dtype=np.float32) / 10_500)[:, None]
            sf.write(source, audio, 1000)

            chunks, sr = _split_audio(source, chunk_dir, chunk_sec=6, overlap_sec=2)

            self.assertEqual(sr, 1000)
            self.assertEqual([chunk["start_sample"] for chunk in chunks], [0, 4000])
            self.assertEqual([chunk["end_sample"] for chunk in chunks], [6000, 10500])
            self.assertEqual(chunks[0]["end_sample"] - chunks[1]["start_sample"], 2000)

    def test_short_roformer_chunk_is_padded_without_changing_original_duration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = np.linspace(-0.5, 0.5, 5_000, dtype=np.float32)[:, None]
            chunk_path = root / "chunk.wav"
            sf.write(chunk_path, original, 1_000)
            chunk = {"audio": original, "sr": 1_000, "path": chunk_path}

            model_input, original_samples = _prepare_model_input(chunk, root / "worker")
            padded, padded_sr = sf.read(model_input)

            self.assertEqual(original_samples, len(original))
            self.assertEqual(padded_sr, 1_000)
            self.assertEqual(len(padded), 10_000)
            self.assertEqual(len(sf.read(chunk_path)[0]), len(original))

            output = np.zeros((10_000, 2), dtype=np.float32)
            trimmed = _trim_audio_to_original_duration(output, original_samples, 1_000, 1_000)
            self.assertEqual(trimmed.shape, (5_000, 2))

    def test_long_roformer_chunk_does_not_create_padded_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = np.zeros((10_000, 1), dtype=np.float32)
            chunk_path = root / "chunk.wav"
            chunk = {"audio": audio, "sr": 1_000, "path": chunk_path}

            model_input, original_samples = _prepare_model_input(chunk, root)

            self.assertEqual(model_input, chunk_path)
            self.assertEqual(original_samples, len(audio))
            self.assertFalse((root / "model_input.wav").exists())

    def test_merge_chunks_crossfades_overlap_without_changing_duration(self):
        chunks = [
            {"idx": 0, "start": 0.0, "result_audio": np.ones(60, dtype=np.float32)},
            {"idx": 1, "start": 4.0, "result_audio": np.full(60, 3.0, dtype=np.float32)},
        ]

        merged = _merge_chunks(chunks, sr=10, overlap_sec=2)

        self.assertEqual(len(merged), 100)
        self.assertAlmostEqual(float(merged[40]), 1.0, places=5)
        self.assertGreater(float(merged[58]), 2.8)
        self.assertLess(float(merged[58]), 3.0)
        self.assertLess(float(np.max(np.abs(np.diff(merged[39:61])))), 0.12)

    @patch("audio_separator.separator.Separator")
    def test_downloads_bs_roformer_model(self, separator_class):
        output_dir = Path("output")
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "models"

            with patch.dict(os.environ, {"AUDIO_SEPARATOR_MODEL_DIR": str(model_dir)}):
                _prepare_model_download("bs_roformer", output_dir)

        separator_class.assert_called_once_with(
            model_file_dir=str(model_dir), output_dir=str(output_dir)
        )
        separator_class.return_value.download_model_and_data.assert_called_once_with(
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
        )

    def test_rejects_unknown_roformer_model(self):
        with self.assertRaisesRegex(ValueError, "Modello RoFormer non supportato"):
            _prepare_model_download("unknown", Path("output"))

    def test_model_cache_lock_serializes_threads(self):
        state_lock = threading.Lock()
        active = 0
        overlapped = False

        def acquire_lock():
            nonlocal active, overlapped
            with model_cache_lock():
                with state_lock:
                    overlapped |= active > 0
                    active += 1
                time.sleep(0.02)
                with state_lock:
                    active -= 1

        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "models"
            with patch.dict(os.environ, {"AUDIO_SEPARATOR_MODEL_DIR": str(model_dir)}):
                threads = [threading.Thread(target=acquire_lock) for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

        self.assertFalse(overlapped)

    @patch("audio_separator.separator.Separator")
    def test_prepares_model_before_parallel_workers_without_concurrent_downloads(self, separator_class):
        state_lock = threading.Lock()
        active = 0
        overlapped = False

        def download(_filename):
            nonlocal active, overlapped
            with state_lock:
                overlapped |= active > 0
                active += 1
            time.sleep(0.02)
            with state_lock:
                active -= 1

        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"AUDIO_SEPARATOR_MODEL_DIR": str(Path(temp) / "models")}):
                separator_class.return_value.download_model_and_data.side_effect = download
                threads = [
                    threading.Thread(target=_prepare_model_download, args=("bs_roformer", Path("output")))
                    for _ in range(2)
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

        self.assertFalse(overlapped)
        self.assertEqual(separator_class.return_value.download_model_and_data.call_count, 2)


if __name__ == "__main__":
    unittest.main()
