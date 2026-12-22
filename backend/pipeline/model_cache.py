import errno
import os
import time
from contextlib import contextmanager
from pathlib import Path


def audio_separator_model_dir() -> Path:
    return Path(os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "C:/tmp/audio-separator-models"))


@contextmanager
def model_cache_lock():
    """Serialize audio-separator model downloads across worker processes."""
    model_dir = audio_separator_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    lock_path = model_dir / ".blackbone-model-cache.lock"
    with lock_path.open("a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)

        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                        raise
                    time.sleep(0.2)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
