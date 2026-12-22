"""
Dipendenze che l'installer di alcune build puo' non aver messo (per esempio onnxruntime).

Se una separazione voce/strumentale fallisce perche' manca uno dei moduli qui sotto, BlackBone lo
installa da solo con pip e rifa' il tentativo: l'utente non deve fare niente e il lavoro prosegue.
Sono solo pacchetti leggeri: niente che possa toccare torch o la scheda video.

Uso (main.py, all'avvio di un lavoro):
    deps.status_hook = lambda messaggio: report(0, 0.1, messaggio)   # facoltativo: stato nella UI
    deps.patch_pipeline()                                              # avvolge pipeline.separate.separate_track
"""
from __future__ import annotations

import functools
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

#: modulo Python -> pacchetto pip. Se un lavoro fallisce con "No module named 'X'" e X e' qui, si installa.
KNOWN: dict[str, str] = {
    "onnxruntime": "onnxruntime",
    "onnx": "onnx",
    "onnx2torch": "onnx2torch",
    "ml_collections": "ml_collections",
    "rotary_embedding_torch": "rotary-embedding-torch",
    "beartype": "beartype",
    "einops": "einops",
    "pydub": "pydub",
    "julius": "julius",
    "resampy": "resampy",
    "yt_dlp": "yt-dlp",   # scheda Music: download audio dai link (si installa da solo alla prima richiesta)
}
MAX_REPAIRS = 6          # quanti moduli diversi si riparano in una sola separazione
RETRY_AFTER_S = 600      # dopo un'installazione fallita (es. senza Internet) si riprova solo dopo 10 minuti
PIP_TIMEOUT_S = 900

status_hook = None       # callable(str): lo imposta il worker della coda per scrivere lo stato nella UI
_lock = threading.Lock()
_failed_at: dict[str, float] = {}
_MISSING = re.compile(r"No module named ['\"]([A-Za-z0-9_]+)")


def _python_exe() -> str:
    """Con pythonw.exe (avvio dal collegamento) pip va lanciato con python.exe."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def has_module(name: str) -> bool:
    try:
        importlib.invalidate_caches()
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


def missing_module(error) -> str | None:
    """Il modulo della lista KNOWN che manca davvero, se l'errore parla di un modulo mancante."""
    found = _MISSING.search(str(error))
    if not found:
        return None
    root = found.group(1)
    return root if root in KNOWN and not has_module(root) else None


def _say(message: str) -> None:
    print(f"[deps] {message}")
    if status_hook:
        try:
            status_hook(message)
        except Exception:  # noqa: BLE001 - lo stato e' solo informativo
            pass


def pip_install(package: str) -> tuple[bool, str]:
    cmd = [_python_exe(), "-m", "pip", "install", package, "--prefer-binary", "--timeout", "60",
           "--no-warn-script-location", "--disable-pip-version-check"]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=PIP_TIMEOUT_S,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    tail = "\n".join((result.stdout + "\n" + result.stderr).strip().splitlines()[-6:])
    return result.returncode == 0, tail


def ensure(module: str) -> bool:
    """Installa il modulo se manca. True se dopo la chiamata e' disponibile."""
    package = KNOWN.get(module)
    if not package:
        return False
    with _lock:
        if has_module(module):
            return True
        failed = _failed_at.get(module)
        if failed and time.time() - failed < RETRY_AFTER_S:
            return False
        _say(f"Manca un componente ({module}): lo installo da solo, puo' servire qualche minuto...")
        ok, tail = pip_install(package)
        if ok and has_module(module):
            _failed_at.pop(module, None)
            _say(f"Componente {module} installato.")
            return True
        _failed_at[module] = time.time()
        print(f"[deps] installazione di {package} non riuscita:\n{tail}")
        return False


def repair_hint(module: str) -> str:
    return (f"Il componente '{module}' manca e non sono riuscito a installarlo da solo "
            f"(serve una connessione a Internet). Apri Scarica > Separazione e reinstalla "
            f"«BS-Roformer (audio-separator)», oppure esegui: python -m pip install {KNOWN.get(module, module)}")


def wrap(function):
    """Rifa' una volta il tentativo dopo aver installato il modulo mancante (anche piu' moduli di fila)."""
    if getattr(function, "_deps_wrapped", False):
        return function

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        for attempt in range(MAX_REPAIRS + 1):
            try:
                return function(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                module = missing_module(exc)
                if module is None or attempt == MAX_REPAIRS:
                    raise
                if not ensure(module):
                    raise RuntimeError(f"{exc} | {repair_hint(module)}") from exc

    wrapper._deps_wrapped = True  # type: ignore[attr-defined]
    return wrapper


def patch_pipeline() -> bool:
    """Avvolge pipeline.separate.separate_track (idempotente). Chiamala dal thread del lavoro: importa demucs."""
    import pipeline.separate as separate

    current = getattr(separate, "separate_track", None)
    if current is None or getattr(current, "_deps_wrapped", False):
        return False
    separate.separate_track = wrap(current)
    return True
