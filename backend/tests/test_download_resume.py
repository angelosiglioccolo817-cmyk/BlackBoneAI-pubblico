import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from downloads import DownloadManager


class FakeResponse:
    def __init__(self, status_code, headers, chunks):
        self.status_code = status_code
        self.headers = headers
        self._chunks = chunks
        self.closed = False

    def iter_content(self, chunk_size):
        return iter(self._chunks)

    def close(self):
        self.closed = True


class DownloadResumeTests(unittest.TestCase):
    def test_resumes_only_when_server_range_matches_partial_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            job = manager._new_job(None, "test", "file")
            dest = root / "file.bin"
            dest.with_name("file.bin.part").write_bytes(b"ab")
            response = FakeResponse(206, {"Content-Range": "bytes 2-4/5"}, [b"cde"])

            with patch.object(manager, "_http", return_value=type("HTTP", (), {
                "get": lambda *_args, **_kwargs: response
            })()):
                manager._fetch_once(job, "https://example.test/file.bin", dest)

            self.assertEqual(dest.read_bytes(), b"abcde")
            self.assertTrue(response.closed)
            self.assertFalse(dest.with_name("file.bin.part").exists())

    def test_truncated_response_keeps_partial_for_retry_and_does_not_publish_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            job = manager._new_job(None, "test", "file")
            dest = root / "file.bin"
            response = FakeResponse(200, {"Content-Length": "5"}, [b"abc"])

            with patch.object(manager, "_http", return_value=type("HTTP", (), {
                "get": lambda *_args, **_kwargs: response
            })()):
                with self.assertRaisesRegex(OSError, "Download incompleto"):
                    manager._fetch_once(job, "https://example.test/file.bin", dest)

            self.assertEqual(dest.with_name("file.bin.part").read_bytes(), b"abc")
            self.assertFalse(dest.exists())
            self.assertTrue(response.closed)

    def test_stale_partial_rejected_by_416_restarts_from_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = DownloadManager(root, root / "models", root / "rvc")
            job = manager._new_job(None, "test", "file")
            dest = root / "file.bin"
            dest.with_name("file.bin.part").write_bytes(b"old")
            responses = [
                FakeResponse(416, {"Content-Range": "bytes */5"}, []),
                FakeResponse(200, {"Content-Length": "5"}, [b"fresh"]),
            ]
            requests = []

            class HTTP:
                def get(self, _url, **kwargs):
                    requests.append(kwargs)
                    return responses.pop(0)

            with patch.object(manager, "_http", return_value=HTTP()):
                manager._fetch_once(job, "https://example.test/file.bin", dest)

            self.assertEqual(dest.read_bytes(), b"fresh")
            self.assertIn("Range", requests[0]["headers"])
            self.assertNotIn("Range", requests[1]["headers"])


if __name__ == "__main__":
    unittest.main()
