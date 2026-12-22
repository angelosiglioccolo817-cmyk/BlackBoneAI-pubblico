"""
Salvataggio del layout delle schede.

L'utente puo' riordinare i blocchi di ogni scheda e scegliere se devono essere
larghi o a colonna. La scelta viene tenuta qui, sul computer, cosi' resta anche
se si svuota la cache del browser o si apre l'app da un altro browser.
"""
import json
import time
from pathlib import Path

try:
    import config
    STORAGE_DIR = Path(config.STORAGE_DIR)
except Exception:  # noqa: BLE001
    STORAGE_DIR = Path(__file__).resolve().parent / "storage"

LAYOUT_FILE = STORAGE_DIR / "layout.json"


def _read() -> dict:
    try:
        if LAYOUT_FILE.exists():
            data = json.loads(LAYOUT_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:  # noqa: BLE001
        pass
    return {}


def _write(data: dict) -> bool:
    try:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LAYOUT_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(LAYOUT_FILE)
        return True
    except Exception:  # noqa: BLE001
        return False


def get_layout() -> dict:
    """Layout salvato su questo computer."""
    data = _read()
    data.setdefault("updated", "")
    return data


def save_layout(data: dict) -> dict:
    """Salva il layout e restituisce quello salvato."""
    if not isinstance(data, dict):
        data = {}
    data = {k: v for k, v in data.items() if k in ("order", "wide", "hidden", "moved", "version")}
    data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write(data)
    return get_layout()


def clear_layout() -> dict:
    """Toglie il layout salvato (torna tutto come prima)."""
    try:
        if LAYOUT_FILE.exists():
            LAYOUT_FILE.unlink()
    except Exception:  # noqa: BLE001
        pass
    return {}
