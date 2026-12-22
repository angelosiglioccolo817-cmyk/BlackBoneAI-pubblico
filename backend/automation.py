"""
Automazione: regole di coda, cestino delle canzoni, esportazione in blocco, ripresa dopo un arresto.
"""
import json
import re
import shutil
import time
import uuid
from pathlib import Path

# ------------------------------------------------------------------ regole
# Una regola ha la forma:
#   {"id":..., "field":"duration", "op":">", "value":360, "action":{"preset":"veloce"}, "enabled":true}
# field: duration (secondi della canzone) | queue (quanti lavori in coda)
# action: preset | model | param (chiave->valore) | shifts | sep_model
FIELDS = ("duration", "queue")
OPS = (">", ">=", "<", "<=", "==")


def default_rules() -> list[dict]:
    """Regole di esempio: le canzoni lunghe si convertono con il modello rapido."""
    return [
        {"id": "lunghe", "field": "duration", "op": ">", "value": 360,
         "action": {"preset": "veloce"}, "enabled": True,
         "note": "Le canzoni che durano piu' di 6 minuti usano il modello veloce."},
    ]


def _rules_file(storage: Path) -> Path:
    return Path(storage) / "rules.json"


def read_rules(storage: Path) -> list[dict]:
    f = _rules_file(storage)
    if not f.exists():
        return default_rules()
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else default_rules()
    except (OSError, ValueError):
        return default_rules()


def write_rules(storage: Path, rules: list) -> list[dict]:
    clean = []
    for r in (rules or [])[:50]:
        if not isinstance(r, dict):
            continue
        field = str(r.get("field", "duration"))
        op = str(r.get("op", ">"))
        if field not in FIELDS or op not in OPS:
            continue
        try:
            value = float(r.get("value", 0))
        except (TypeError, ValueError):
            continue
        action = r.get("action") if isinstance(r.get("action"), dict) else {}
        if not action:
            continue
        clean.append({"id": str(r.get("id") or uuid.uuid4().hex[:8])[:16], "field": field, "op": op,
                      "value": value, "action": action, "enabled": bool(r.get("enabled", True)),
                      "note": str(r.get("note") or "")[:120]})
    _rules_file(storage).write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return clean


def _cmp(a: float, op: str, b: float) -> bool:
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": abs(a - b) < 0.001}[op]


def apply_rules(rules: list, duration_s: float, queue_len: int = 0, params: dict | None = None,
                model: str | None = None) -> tuple[dict, str | None, list[dict]]:
    """Applica le regole ai parametri e al modello. Ritorna (params, model, regole scattate)."""
    params = dict(params or {})
    fired = []
    for r in rules or []:
        if not r.get("enabled", True):
            continue
        value = duration_s if r.get("field") == "duration" else queue_len
        try:
            if not _cmp(float(value), r.get("op", ">"), float(r.get("value", 0))):
                continue
        except (TypeError, ValueError):
            continue
        action = r.get("action") or {}
        if action.get("preset"):
            from pipeline.params import PRESETS
            params.update(PRESETS.get(action["preset"], {}))
        if action.get("param") and isinstance(action["param"], dict):
            params.update(action["param"])
        if action.get("sep_model"):
            params["sep_model"] = action["sep_model"]
        if action.get("model"):
            model = action["model"]
        fired.append({"id": r.get("id"), "note": r.get("note") or "", "action": action})
    return params, model, fired


# ------------------------------------------------------------------ cestino
class Trash:
    """Cestino delle canzoni cancellate: si possono recuperare per qualche giorno."""

    def __init__(self, storage: Path, days: int = 7):
        self.root = Path(storage) / "trash"
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_file = self.root / "index.json"
        self.days = int(days)

    def _read(self) -> list[dict]:
        if not self.meta_file.exists():
            return []
        try:
            data = json.loads(self.meta_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def _write(self, items: list[dict]):
        self.meta_file.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, path: Path, name: str = "", job_id: str = "") -> dict:
        """Sposta un file nel cestino (non lo cancella)."""
        path = Path(path)
        if not path.exists():
            return {}
        self.purge()
        item_id = uuid.uuid4().hex[:8]
        dest = self.root / f"{item_id}{path.suffix}"
        try:
            shutil.move(str(path), str(dest))
        except OSError:
            return {}
        item = {"id": item_id, "name": name or path.name, "file": dest.name,
                "size_mb": round(dest.stat().st_size / 1e6, 2), "deleted": time.time(),
                "job_id": job_id}
        items = self._read()
        items.append(item)
        self._write(items)
        return item

    def list(self) -> list[dict]:
        self.purge()
        items = self._read()
        for it in items:
            it["days_left"] = max(0, int(self.days - (time.time() - it.get("deleted", 0)) / 86400))
        return items

    def restore(self, item_id: str) -> dict:
        items = self._read()
        for i, it in enumerate(items):
            if it.get("id") != item_id:
                continue
            src = self.root / it["file"]
            if not src.exists():
                items.pop(i)
                self._write(items)
                return {"ok": False, "error": "File non trovato nel cestino"}
            dest_dir = self._uploads_dir
            dest = dest_dir / (it.get("name") or src.name)
            try:
                shutil.move(str(src), str(dest))
            except OSError as e:
                return {"ok": False, "error": str(e)}
            items.pop(i)
            self._write(items)
            return {"ok": True, "name": dest.name}
        return {"ok": False, "error": "Elemento non trovato"}

    @property
    def _uploads_dir(self) -> Path:
        return self.root.parent / "uploads"

    def empty(self) -> int:
        n = 0
        for it in self._read():
            f = self.root / it.get("file", "")
            if f:
                try:
                    (self.root / f).unlink()
                    n += 1
                except OSError:
                    pass
        self._write([])
        return n

    def purge(self, days: int | None = None) -> int:
        """Cancella davvero gli elementi piu' vecchi di N giorni."""
        limit = (self.days if days is None else int(days)) * 86400
        items = self._read()
        keep, n = [], 0
        for it in items:
            if time.time() - it.get("deleted", 0) > limit:
                f = self.root / it.get("file", "")
                if f:
                    try:
                        (self.root / f).unlink()
                        n += 1
                    except OSError:
                        pass
            else:
                keep.append(it)
        if n:
            self._write(keep)
        return n


# ---------------------------------------------------------- esportazione in blocco
_SAFE = re.compile(r"[^\w.\- ()]+")


def export_all(jobs: list, output_dir: Path, dest_dir: Path, kind: str = "final") -> dict:
    """Copia tutti i risultati completati in una cartella, con nomi ordinati e senza sovrascrivere."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied, skipped = [], []
    ordered = [j for j in jobs if j.get("status") == "done"]
    for i, j in enumerate(ordered, 1):
        job_id = j.get("id", "")
        src = None
        for ext in ("mp3", "flac", "wav"):
            p = Path(output_dir) / f"{job_id}_{kind}.{ext}"
            if p.exists():
                src = p
                break
        if src is None:
            skipped.append({"name": j.get("name", job_id), "reason": "risultato non trovato"})
            continue
        raw = f"{i:02d} - {j.get('name', job_id)} - {j.get('model', 'BlackBone')}"
        if j.get("model2"):
            raw += f" + {j['model2']}"
        stem = _SAFE.sub("_", raw).strip(" ._")[:110]
        dest = dest_dir / f"{stem}{src.suffix}"
        n = 2
        while dest.exists():
            dest = dest_dir / f"{stem} ({n}){src.suffix}"
            n += 1
        try:
            shutil.copy2(src, dest)
            copied.append(dest.name)
        except OSError as e:
            skipped.append({"name": raw, "reason": str(e)})
    return {"folder": str(dest_dir), "copied": copied, "count": len(copied), "skipped": skipped}


# ---------------------------------------------------------------- ripresa
def mark_interrupted(jobs: list) -> int:
    """Dopo un arresto i lavori interrotti tornano in coda: si riprendono dalla fase piu' lenta."""
    n = 0
    for j in jobs:
        if j.get("status") == "running":
            j["status"] = "queued"
            j["message"] = "Ripreso dopo l'arresto"
            j["stage"] = 0
            j["percent"] = 0.0
            j["started"] = None
            n += 1
    return n
