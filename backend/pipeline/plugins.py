"""
Plugin: script Python nella cartella backend/plugins/ che aggiungono un effetto alla voce.

Ogni file .py (il nome non deve iniziare con _) puo' definire:

    NAME = "Il mio effetto"          # nome mostrato nell'interfaccia
    DESCRIPTION = "Cosa fa"           # descrizione opzionale
    def apply(audio, sr, params):     # audio: numpy float32 (N,) o (N, 2)
        return audio                  # -> la voce modificata

La funzione viene chiamata dopo la conversione, prima del mix. Se solleva un'eccezione
l'effetto viene saltato e la conversione continua (il plugin non deve mai far
fallire un lavoro).
"""
import importlib.util
import sys
import traceback
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent / "plugins"
_loaded: list[dict] = []
_loaded_at: float = 0.0


def plugin_dir() -> Path:
    PLUGIN_DIR.mkdir(parents=True, exist_ok=True)
    return PLUGIN_DIR


def load(force: bool = False) -> list[dict]:
    """Carica i plugin disponibili (la lista viene ricalcolata ogni volta che si avvia un lavoro)."""
    global _loaded, _loaded_at
    d = plugin_dir()
    found = []
    for f in sorted(d.glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"blackbone_plugin_{f.stem}", f)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            if not hasattr(mod, "apply"):
                continue
            found.append({"id": f.stem, "name": str(getattr(mod, "NAME", f.stem)),
                          "description": str(getattr(mod, "DESCRIPTION", ""))[:200],
                          "file": f.name, "module": mod})
        except Exception as e:  # noqa: BLE001 - un plugin rotto non deve bloccare l'app
            print(f"[plugin] {f.name} non caricato: {e}")
            traceback.print_exc()
    if force or found or not _loaded:
        _loaded, _loaded_at = found, __import__("time").time()
    return _loaded


def available() -> list[dict]:
    """Elenco dei plugin (senza i moduli, per l'interfaccia)."""
    return [{k: v for k, v in p.items() if k != "module"} for p in load()]


def apply_all(audio, sr: int, params=None, only: list | None = None):
    """Applica i plugin in ordine alla voce convertita. Ritorna (audio, applicati)."""
    import numpy as np
    plugins = load()
    if only is not None:
        wanted = set(only)
        plugins = [p for p in plugins if p["id"] in wanted]
    applied = []
    for p in plugins:
        try:
            out = p["module"].apply(np.asarray(audio, dtype=np.float32), sr, params)
            if out is not None:
                audio = np.asarray(out, dtype=np.float32)
                applied.append(p["name"])
        except Exception as e:  # noqa: BLE001
            print(f"[plugin] {p['name']} non riuscito: {e}")
    return audio, applied
