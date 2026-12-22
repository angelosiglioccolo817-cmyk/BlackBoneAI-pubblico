"""Lifecycle management for the isolated YuE2 Groove web studio."""
from __future__ import annotations

import base64
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.error import URLError
from urllib.request import Request, urlopen


import unicodedata  # noqa: E402


def _clean_text(text: str) -> str:
    """Toglie i caratteri invisibili (spazio a larghezza zero, BOM, segni di direzione...) che
    non servono a YuE2 e possono far fallire la scrittura dei file."""
    return "".join(ch for ch in str(text) if unicodedata.category(ch) != "Cf")


class YuE2StudioService:
    def __init__(
        self,
        component_dir: Path,
        client_script: Path | None = None,
        startup_timeout: float = 90.0,
    ):
        self.component_dir = Path(component_dir)
        self.client_script = Path(client_script) if client_script else Path(__file__).with_name(
            "yue2_gradio_client.py"
        )
        self.startup_timeout = startup_timeout
        self._lock = threading.Lock()
        self._generation_lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._url: str | None = None
        self._auth: tuple[str, str] | None = None
        self._log_handle = None

    # YuE2 Groove chiama demo.launch(inbrowser=True): a ogni avvio aprirebbe il suo sito nel browser.
    # Il server serve solo a BlackBone, quindi il lancio e' lo stesso di `python -m yue2_groove`
    # ma con l'apertura del browser disattivata.
    _LAUNCHER = (
        "import webbrowser as _wb\n"
        "class _Quiet:\n"
        "    def open(self, *a, **k): return False\n"
        "    open_new = open_new_tab = open\n"
        "_wb.open = _wb.open_new = _wb.open_new_tab = _Quiet().open\n"
        "_wb.get = lambda *a, **k: _Quiet()\n"
        "from yue2_groove.webui import main\n"
        "main()\n"
    )

    @property
    def python(self) -> Path:
        if os.name == "nt":
            return self.component_dir / "venv" / "Scripts" / "python.exe"
        return self.component_dir / "venv" / "bin" / "python"

    @property
    def installed(self) -> bool:
        return (self.component_dir / "installed.json").is_file() and self.python.is_file()

    @property
    def running(self) -> bool:
        return bool(self._process and self._process.poll() is None)

    @staticmethod
    def _available_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def start(self) -> str:
        with self._lock:
            if not self.installed:
                raise RuntimeError("Installa YuE2 Groove da Scarica > Componenti prima di avviare lo studio.")
            if self._process and self._process.poll() is None and self._url:
                return self._url

            port = self._available_port()
            username = "blackbone"
            password = secrets.token_urlsafe(24)
            url = f"http://{username}:{password}@127.0.0.1:{port}/"
            health_url = f"http://127.0.0.1:{port}/"
            auth = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
            self._url = url
            self._auth = (username, password)
            log_path = self.component_dir / "yue2-groove.log"
            self.component_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update({
                "YUE2_GROOVE_HOST": "127.0.0.1",
                "YUE2_GROOVE_PORT": str(port),
                "YUE2_GROOVE_RUNS": str(self.component_dir / "runs"),
                "YUE2_GROOVE_MODELS": str(self.component_dir / "models"),
                "YUE2_GROOVE_GGUF": str(self.component_dir / "models" / "gguf"),
                "YUE2_GROOVE_SETTINGS": str(self.component_dir / "settings.json"),
                "HF_HOME": str(self.component_dir / "huggingface"),
                "PYTHONUTF8": "1",              # Windows: niente piu' 'charmap codec can't encode...'
                "PYTHONIOENCODING": "utf-8",
            })
            try:  # "Più GPU": la generazione delle canzoni gira sulla GPU con più VRAM
                from gpu_routes import gpu_song_env
                extra = gpu_song_env()
                env.update(extra)
                if extra:
                    print("[gpu] YuE2 avviato con CUDA_VISIBLE_DEVICES=" + extra["CUDA_VISIBLE_DEVICES"])
            except Exception:
                pass
            self._log_handle = log_path.open("a", encoding="utf-8", errors="replace")
            try:
                self._process = subprocess.Popen(
                    [
                        str(self.python), "-c", self._LAUNCHER,
                        "--host", "127.0.0.1", "--port", str(port),
                        "--tab", "0", "--view", "studio", "--auth", f"{username}:{password}",
                    ],
                    cwd=self.component_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_handle,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except OSError:
                self._close_log()
                self._process = None
                self._url = None
                self._auth = None
                raise

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            process = self._process
            if process is None or process.poll() is not None:
                self.stop()
                raise RuntimeError(
                    f"YuE2 Groove non si e' avviato. Controlla il log: {log_path}"
                )
            try:
                request = Request(health_url, headers={"Authorization": f"Basic {auth}"})
                with urlopen(request, timeout=1.0) as response:
                    if response.status == 200:
                        return url
            except (OSError, URLError):
                time.sleep(0.25)

        self.stop()
        raise RuntimeError(
            f"YuE2 Groove non ha risposto entro {self.startup_timeout:g} secondi. "
            f"Controlla il log: {log_path}"
        )

    def stop(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            self._url = None
            self._auth = None
            if process and process.poll() is None:
                try:
                    process.terminate()
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)
                except OSError:
                    pass
            self._close_log()

    def generate(
        self,
        *,
        style: str,
        lyrics: str,
        seed: int,
        job_id: str,
        output_path: Path,
        cancel_event: threading.Event,
        params: dict | None = None,
        progress_cb=None,
    ) -> None:
        """Genera con l'azione nativa di YuE2.

        ``params`` porta i controlli della canzone completa (cot, abc, cfg_scale, campionamento);
        ``progress_cb(frazione, descrizione)`` riceve l'avanzamento comunicato dallo studio.
        """
        result = self._invoke(
            {"style": style, "lyrics": lyrics, "seed": int(seed), "params": params or {}},
            job_id, cancel_event, progress_cb,
        )
        source = Path(result["audio_path"])
        if not source.is_file():
            raise RuntimeError("Il file audio generato da YuE2 non esiste piu'.")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output_path)

    def plan(
        self,
        *,
        style: str,
        lyrics: str,
        seed: int,
        job_id: str,
        cancel_event: threading.Event,
        params: dict | None = None,
        progress_cb=None,
    ) -> str:
        """Solo il piano: YuE2 scrive lo spartito ABC (azione "plan only" dello studio)."""
        result = self._invoke(
            {"action": "plan", "style": style, "lyrics": lyrics, "seed": int(seed),
             "params": params or {}},
            job_id, cancel_event, progress_cb,
        )
        abc = str(result.get("abc") or "").strip()
        if not abc:
            raise RuntimeError("YuE2 non ha prodotto nessuno spartito.")
        return abc

    def _invoke(self, payload: dict, job_id: str, cancel_event: threading.Event, progress_cb) -> dict:
        """Esegue il client Gradio in un processo a parte e ritorna il suo result.json."""
        payload = dict(payload)
        for key in ("style", "lyrics"):
            if isinstance(payload.get(key), str):
                payload[key] = _clean_text(payload[key])
        if not self.running:
            self.start()
        with self._generation_lock:
            if not self.running or not self._url or not self._auth:
                raise RuntimeError("YuE2 Groove non e' in esecuzione.")
            url = self._url
            parsed = urlsplit(url)
            request_dir = self.component_dir / "jobs" / job_id
            request_dir.mkdir(parents=True, exist_ok=True)
            request_path = request_dir / "request.json"
            result_path = request_dir / "result.json"
            cancel_path = request_dir / "cancel"
            progress_path = request_dir / "progress.json"
            request_path.write_text(json.dumps({
                "url": f"{parsed.scheme}://{parsed.hostname}:{parsed.port}/",
                "auth": list(self._auth),
                "job_id": job_id,
                "cancel_file": str(cancel_path),
                "progress_file": str(progress_path),
                **payload,
            }), encoding="utf-8")
            log_path = request_dir / "client.log"
            try:
                with log_path.open("w", encoding="utf-8", errors="replace") as log:
                    process = subprocess.Popen(
                        [str(self.python), str(self.client_script), str(request_path), str(result_path)],
                        cwd=self.component_dir,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    last_progress = None
                    while process.poll() is None:
                        if cancel_event.is_set() and not cancel_path.exists():
                            cancel_path.touch()
                        last_progress = self._read_progress(progress_path, progress_cb, last_progress)
                        time.sleep(0.2)
                    self._read_progress(progress_path, progress_cb, last_progress)
                if process.returncode == 2 and cancel_event.is_set():
                    raise InterruptedError("Generazione annullata.")
                if process.returncode != 0:
                    output = log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(
                        "Generazione YuE2 non riuscita: "
                        + (output.strip()[-3000:] or "errore sconosciuto")
                    )
                return json.loads(result_path.read_text(encoding="utf-8"))
            finally:
                shutil.rmtree(request_dir, ignore_errors=True)

    @staticmethod
    def _read_progress(path: Path, callback, last):
        """Inoltra a ``callback`` l'ultimo avanzamento scritto dal client (se cambiato)."""
        if callback is None:
            return last
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            key = (data.get("fraction"), data.get("desc"))
            if key != last:
                callback(float(data.get("fraction") or 0.0), str(data.get("desc") or ""))
            return key
        except (OSError, ValueError, TypeError):
            return last

    def _close_log(self) -> None:
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None
