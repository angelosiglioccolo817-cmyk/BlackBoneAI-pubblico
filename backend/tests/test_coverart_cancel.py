import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import coverart


class CoverArtCancellationTests(unittest.TestCase):
    def test_cancelled_cover_does_not_start_rendering(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output.wav"
            path.write_bytes(b"audio")
            cancel_event = threading.Event()
            cancel_event.set()

            with patch.object(coverart, "render") as render:
                with self.assertRaises(coverart.CoverCancelled):
                    coverart.decorate(path, seed="song", text="Song", cancel_event=cancel_event)

            render.assert_not_called()
            self.assertEqual(path.read_bytes(), b"audio")

    def test_cancellation_during_embedding_leaves_original_file_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output.wav"
            path.write_bytes(b"audio")
            cancel_event = threading.Event()

            def cancel_while_embedding(*_args):
                cancel_event.set()
                return True

            with (
                patch.object(coverart, "render", return_value=b"cover"),
                patch.object(coverart, "_embed_wav", side_effect=cancel_while_embedding),
            ):
                with self.assertRaises(coverart.CoverCancelled):
                    coverart.decorate(path, seed="song", text="Song", cancel_event=cancel_event)

            self.assertEqual(path.read_bytes(), b"audio")

    def test_cancelled_atomic_write_preserves_original_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output.wav"
            path.write_bytes(b"audio")
            cancel_event = threading.Event()
            cancel_event.set()

            with self.assertRaises(coverart.CoverCancelled):
                coverart._write_bytes_cancellable(path, b"new audio", cancel_event)

            self.assertEqual(path.read_bytes(), b"audio")
            self.assertEqual([item.name for item in Path(temp).iterdir()], ["output.wav"])


if __name__ == "__main__":
    unittest.main()
