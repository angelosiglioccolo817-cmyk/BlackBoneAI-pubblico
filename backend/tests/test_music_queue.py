import tempfile
import time
import unittest
from pathlib import Path

from jobs import JobManager


class MusicQueueTests(unittest.TestCase):
    def wait_for(self, condition, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if condition():
                return True
            time.sleep(0.01)
        return condition()

    def test_music_generation_uses_the_queue_and_cleans_inputs_when_cancelled_before_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vocal = root / "vocal.wav"
            reference = root / "reference.wav"
            vocal.touch()
            reference.touch()
            manager = JobManager(lambda *_args: {}, history_path=root / "history.json")
            try:
                manager.set_paused(True)
                job_id = manager.submit({
                    "name": "Base musicale",
                    "mode": "music",
                    "music_generation": True,
                    "_music_vocal_path": str(vocal),
                    "_music_reference_path": str(reference),
                })

                self.assertEqual(manager.get(job_id)["status"], "queued")
                self.assertTrue(manager.cancel(job_id))
                self.assertFalse(vocal.exists())
                self.assertFalse(reference.exists())
                self.assertIsNone(manager.retry(job_id))
            finally:
                manager.shutdown()

    def test_running_job_waits_for_confirmation_then_continues(self):
        manager = None

        def runner(job, _report, cancel_event):
            accepted = manager.request_confirmation(
                job["id"],
                {"type": "multiple_singers", "message": "Two voices found"},
                cancel_event,
            )
            return {"accepted": accepted}

        with tempfile.TemporaryDirectory() as temp:
            manager = JobManager(runner, history_path=Path(temp) / "history.json")
            try:
                job_id = manager.submit({"name": "Duet", "mode": "rvc"})
                self.assertTrue(self.wait_for(
                    lambda: bool(manager.get(job_id).get("confirmation"))
                ))
                self.assertEqual(manager.get(job_id)["status"], "running")
                self.assertFalse(manager.respond_confirmation(job_id, True))
                self.assertTrue(manager.respond_confirmation(job_id, True, "Model B"))
                self.assertTrue(self.wait_for(
                    lambda: manager.get(job_id)["status"] == "done"
                ))
                self.assertTrue(manager.get(job_id)["accepted"])
                self.assertEqual(manager.get(job_id)["model2"], "Model B")
                self.assertEqual(manager.get_private(job_id)["_spec"]["model2"], "Model B")
                self.assertTrue(manager.get(job_id)["params"]["voice_source_split"])
                self.assertIsNone(manager.get(job_id)["confirmation"])
            finally:
                manager.shutdown()

    def test_declining_confirmation_continues_with_one_model(self):
        manager = None

        def runner(job, _report, cancel_event):
            accepted = manager.request_confirmation(
                job["id"],
                {"type": "multiple_singers", "message": "Two voices found"},
                cancel_event,
            )
            return {"used_second_model": accepted}

        with tempfile.TemporaryDirectory() as temp:
            manager = JobManager(runner, history_path=Path(temp) / "history.json")
            try:
                job_id = manager.submit({"name": "Duet", "mode": "rvc"})
                self.assertTrue(self.wait_for(
                    lambda: bool(manager.get(job_id).get("confirmation"))
                ))
                self.assertTrue(manager.respond_confirmation(job_id, False))
                self.assertTrue(self.wait_for(
                    lambda: manager.get(job_id)["status"] == "done"
                ))
                self.assertFalse(manager.get(job_id)["used_second_model"])
                self.assertIsNone(manager.get(job_id)["model2"])
                self.assertFalse(manager.get(job_id)["params"]["voice_source_split"])
            finally:
                manager.shutdown()

    def test_cancelling_a_job_dismisses_its_pending_confirmation(self):
        manager = None

        def runner(job, _report, cancel_event):
            manager.request_confirmation(
                job["id"],
                {"type": "multiple_singers", "message": "Two voices found"},
                cancel_event,
            )
            return {}

        with tempfile.TemporaryDirectory() as temp:
            manager = JobManager(runner, history_path=Path(temp) / "history.json")
            try:
                job_id = manager.submit({"name": "Duet", "mode": "rvc"})
                self.assertTrue(self.wait_for(
                    lambda: bool(manager.get(job_id).get("confirmation"))
                ))
                self.assertTrue(manager.cancel(job_id))
                self.assertTrue(self.wait_for(
                    lambda: manager.get(job_id)["status"] == "cancelled"
                ))
                self.assertIsNone(manager.get(job_id)["confirmation"])
            finally:
                manager.shutdown()


if __name__ == "__main__":
    unittest.main()
