"""
Discord Rich Presence per BlackBone AI.

Parla direttamente con l'IPC locale di Discord (pipe su Windows, socket unix altrove):
nessuna libreria da installare. Se Discord non e' aperto riprova in silenzio ogni
qualche secondo; ogni errore resta confinato qui e non tocca mai l'app.

Prerequisito (una volta sola, dal Developer Portal): Rich Presence > Art Assets, caricare
il logo con il nome  CHIAVE_LOGO  (qui sotto). Senza quell'immagine la presenza funziona
lo stesso, solo senza logo.
"""
from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time
import uuid
from pathlib import Path

APPLICATION_ID = "1567913657252450435"
CHIAVE_LOGO = "blackbone"      # nome dell'immagine caricata in Art Assets
NOME_LOGO = "BlackBone AI"           # testo al passaggio del mouse sul logo
INTERVALLO = 15.0                    # secondi tra un aggiornamento e l'altro (Discord ne accetta uno ogni ~15)
RIPROVA = 20.0                       # secondi prima di riprovare se Discord e' chiuso

_OP_HANDSHAKE, _OP_FRAME, _OP_CLOSE = 0, 1, 2


class _Ipc:
    """Connessione a Discord. Windows: named pipe; Linux/macOS: socket unix."""

    def __init__(self):
        self._f = None
        self._s = None

    def open(self) -> None:
        if os.name == "nt":
            last = None
            for i in range(10):
                try:
                    self._f = open(rf"\\?\pipe\discord-ipc-{i}", "r+b", buffering=0)
                    return
                except OSError as exc:
                    last = exc
            raise ConnectionError(f"Discord non raggiungibile: {last}")
        bases = [os.environ.get(k) for k in ("XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP")] + ["/tmp"]
        subdirs = ["", "snap.discord/", "app/com.discordapp.Discord/"]
        for base in [b for b in bases if b]:
            for sub in subdirs:
                for i in range(10):
                    path = os.path.join(base, f"{sub}discord-ipc-{i}")
                    if not os.path.exists(path):
                        continue
                    try:
                        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        s.settimeout(5)
                        s.connect(path)
                        self._s = s
                        return
                    except OSError:
                        continue
        raise ConnectionError("Discord non raggiungibile")

    def _write(self, data: bytes) -> None:
        if self._f is not None:
            self._f.write(data)
        else:
            self._s.sendall(data)

    def _read(self, n: int) -> bytes:
        out = b""
        while len(out) < n:
            chunk = self._f.read(n - len(out)) if self._f is not None else self._s.recv(n - len(out))
            if not chunk:
                raise ConnectionError("connessione chiusa da Discord")
            out += chunk
        return out

    def send(self, op: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._write(struct.pack("<II", op, len(raw)) + raw)

    def recv(self) -> tuple[int, dict]:
        op, length = struct.unpack("<II", self._read(8))
        body = self._read(length) if length else b"{}"
        return op, json.loads(body.decode("utf-8") or "{}")

    def close(self) -> None:
        for obj in (self._f, self._s):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self._f = self._s = None


def _t(text: str, limit: int = 128) -> str:
    """Discord vuole testi di almeno 2 e al massimo 128 caratteri."""
    text = (text or "").strip()
    if len(text) < 2:
        text = (text + "  ")[:2] if text else "BlackBone AI"
    return text[:limit]


class DiscordPresence:
    def __init__(self, settings_path: Path, version: str = "", jobs_provider=None):
        self._path = Path(settings_path)
        self._version = version
        self._jobs = jobs_provider            # callable -> list[dict] dei lavori
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = int(time.time())
        self._state = "spento"                # spento | connesso | in attesa di Discord
        self._last_activity: dict | None = None
        self._cfg = {"enabled": True, "show_titles": False}
        self._load()

    # ------------------------------------------------------------ impostazioni
    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._cfg["enabled"] = bool(data.get("enabled", True))
                self._cfg["show_titles"] = bool(data.get("show_titles", False))
        except (OSError, ValueError):
            pass

    def settings(self) -> dict:
        with self._lock:
            return {**self._cfg, "state": self._state, "application_id": APPLICATION_ID}

    def save_settings(self, enabled: bool | None = None, show_titles: bool | None = None) -> dict:
        with self._lock:
            if enabled is not None:
                self._cfg["enabled"] = bool(enabled)
            if show_titles is not None:
                self._cfg["show_titles"] = bool(show_titles)
            cfg = dict(self._cfg)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(cfg), encoding="utf-8")
        except OSError:
            pass
        self._wake.set()
        return self.settings()

    # ------------------------------------------------------------------ ciclo
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="bb-discord-rpc")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def _activity(self) -> dict:
        with self._lock:
            show = self._cfg["show_titles"]
        details, state = "In attesa", "Pronto a creare cover"
        try:
            jobs = list(self._jobs() or []) if self._jobs else []
        except Exception:
            jobs = []
        running = [j for j in jobs if j.get("status") == "running"]
        queued = [j for j in jobs if j.get("status") == "queued"]
        if running:
            j = running[0]
            music = j.get("mode") == "music"
            details = "Genera musica con l'AI" if music else "Crea una cover con l'AI"
            pct = int(float(j.get("percent") or 0))
            state = f"{pct}%"
            if show and j.get("name"):
                state = f"{j['name']} · {pct}%"
            if queued:
                state += f" · +{len(queued)} in coda"
        elif queued:
            details = "Cover in coda"
            state = f"{len(queued)} in attesa"
        activity = {
            "details": _t(details),
            "state": _t(state),
            "timestamps": {"start": self._started_at},
            "assets": {"large_image": CHIAVE_LOGO, "large_text": _t(f"{NOME_LOGO} {self._version}".strip())},
        }
        return activity

    def _run(self) -> None:
        ipc: _Ipc | None = None
        while not self._stop.is_set():
            with self._lock:
                enabled = self._cfg["enabled"]
            if not enabled:
                if ipc is not None:
                    self._clear(ipc)
                    ipc.close()
                    ipc = None
                self._set_state("spento")
                self._wake.wait(INTERVALLO)
                self._wake.clear()
                continue
            try:
                if ipc is None:
                    ipc = _Ipc()
                    ipc.open()
                    ipc.send(_OP_HANDSHAKE, {"v": 1, "client_id": APPLICATION_ID})
                    op, _data = ipc.recv()
                    if op == _OP_CLOSE:
                        raise ConnectionError("Discord ha rifiutato la connessione")
                    self._last_activity = None
                activity = self._activity()
                if activity != self._last_activity:
                    ipc.send(_OP_FRAME, {
                        "cmd": "SET_ACTIVITY",
                        "args": {"pid": os.getpid(), "activity": activity},
                        "nonce": str(uuid.uuid4()),
                    })
                    ipc.recv()
                    self._last_activity = activity
                self._set_state("connesso")
                self._wake.wait(INTERVALLO)
                self._wake.clear()
            except Exception:
                if ipc is not None:
                    ipc.close()
                    ipc = None
                self._set_state("in attesa di Discord")
                self._wake.wait(RIPROVA)
                self._wake.clear()
        if ipc is not None:
            self._clear(ipc)
            ipc.close()

    @staticmethod
    def _clear(ipc: _Ipc) -> None:
        try:
            ipc.send(_OP_FRAME, {"cmd": "SET_ACTIVITY", "args": {"pid": os.getpid(), "activity": None},
                                 "nonce": str(uuid.uuid4())})
        except Exception:
            pass

    def _set_state(self, value: str) -> None:
        with self._lock:
            self._state = value
