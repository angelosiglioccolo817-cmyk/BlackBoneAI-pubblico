"""
Protezione dei file di BlackBone AI sul computer del cliente.

Cosa fa, in pratica:
* le cartelle dell'app diventano "nascoste + di sistema": in Esplora File non
  si vedono (a meno di attivare "file nascosti"), ma l'app continua a
  funzionare come sempre;
* viene tenuta un'istantanea (zip) dei file essenziali in una cartella
  nascosta separata: se qualcuno cancella o altera un file, l'app lo rimette
  a posto al prossimo avvio. I file, quindi, non si possono togliere: si
  eliminano solo con il disinstaller;
* i dati riservati (licenza, registro delle licenze, chiave privata) sono gia'
  cifrati con DPAPI di Windows: nessun editor di testo li legge.

Non e' una barriera contro un amministratore di sistema: e' una difesa
contro il caso normale (file ritrovati per caso, cancellati per sbaglio,
copiati in giro).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import threading
import time
import zipfile
from ctypes import wintypes
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent          # ...\backend
APP_ROOT = BASE_DIR.parent                          # cartella dell'app
DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BlackBoneAI"
GUARD_ROOT = Path(os.environ.get("APPDATA", str(Path.home()))) / "BlackBoneAI" / ".guard"
SNAPSHOT_FILE = GUARD_ROOT / "snapshot.zip"
MANIFEST_FILE = GUARD_ROOT / "manifest.json"

ATTR_READONLY = 0x00000001
ATTR_HIDDEN = 0x00000002
ATTR_SYSTEM = 0x00000004
ATTR_DIRECTORY = 0x00000010
ATTR_NORMAL = 0x00000080
INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF

CHECK_EVERY = 300      # secondi fra due controlli
MAX_RESTORE = 40       # file ripristinati al massimo per controllo

_kernel32 = None
try:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetFileAttributesW.restype = wintypes.DWORD
    _kernel32.SetFileAttributesW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    _kernel32.SetFileAttributesW.restype = wintypes.BOOL
except Exception:  # noqa: BLE001
    _kernel32 = None

_STATE = {"installed": False, "checked": 0.0, "restored": 0, "hidden": 0, "error": ""}
_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# attributi di Windows
# --------------------------------------------------------------------------- #
def _attrs(path: Path):
    if not _kernel32:
        return None
    try:
        a = _kernel32.GetFileAttributesW(str(path))
        if a == INVALID_FILE_ATTRIBUTES:
            return None
        return int(a)
    except Exception:  # noqa: BLE001
        return None


def _set_attrs(path: Path, value: int) -> bool:
    if not _kernel32:
        return False
    try:
        return bool(_kernel32.SetFileAttributesW(str(path), value))
    except Exception:  # noqa: BLE001
        return False


def hide(path, system: bool = True) -> bool:
    """Rende un file o una cartella nascosto (e di sistema)."""
    p = Path(path)
    a = _attrs(p)
    if a is None:
        return False
    new = a | ATTR_HIDDEN
    if system:
        new |= ATTR_SYSTEM
    return _set_attrs(p, new)


def unhide(path) -> bool:
    """Toglie gli attributi nascosto/di sistema/lettura: il disinstaller usa questo."""
    p = Path(path)
    a = _attrs(p)
    if a is None:
        return False
    new = a & ~(ATTR_HIDDEN | ATTR_SYSTEM | ATTR_READONLY)
    if new & ATTR_DIRECTORY:
        new |= ATTR_DIRECTORY
    return _set_attrs(p, new)


def hide_tree(root, keep_visible=None) -> int:
    """Nasconde tutto il contenuto di una cartella. Ritorna quanti file ha toccato.

    Le cartelle in 'keep_visible' (per esempio i risultati dell'utente) restano
    visibili: il cliente deve poter trovare le sue canzoni.
    """
    root = Path(root)
    keep = [Path(k) for k in (keep_visible or [])]
    n = 0
    if not root.exists():
        return 0

    def _skip(p: Path) -> bool:
        for k in keep:
            try:
                p.relative_to(k)
                return True
            except ValueError:
                continue
        return False

    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if _skip(p):
            continue
        if hide(p):
            n += 1
    if hide(root):
        n += 1
    return n


def unhide_tree(root) -> int:
    root = Path(root)
    n = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        if unhide(p):
            n += 1
    if unhide(root):
        n += 1
    return n


# --------------------------------------------------------------------------- #
# i file da sorvegliare
# --------------------------------------------------------------------------- #
def _skip(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    if "venv" in parts or "__pycache__" in parts or "site-packages" in parts:
        return True
    if path.suffix.lower() in (".pyc", ".pyd", ".dll", ".exe", ".bin", ".pt", ".pth", ".onnx"):
        return True
    return False


def guard_targets() -> list:
    """File essenziali: tutto il codice dell'app e l'interfaccia."""
    out = []
    try:
        for p in sorted(BASE_DIR.rglob("*.py")):
            if _skip(p):
                continue
            out.append(p)
        for p in sorted((APP_ROOT / "frontend").glob("*.html")) if (APP_ROOT / "frontend").exists() else []:
            if not _skip(p):
                out.append(p)
    except Exception:  # noqa: BLE001
        pass
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(262144), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest() -> dict:
    data = {}
    for p in guard_targets():
        try:
            rel = str(p.relative_to(APP_ROOT)).replace("\\", "/")
            data[rel] = _sha(p)
        except Exception:  # noqa: BLE001
            continue
    return data


# --------------------------------------------------------------------------- #
# istantanea: se un file sparisce, l'app lo rimette
# --------------------------------------------------------------------------- #
def is_installed() -> bool:
    """True solo sull'app installata (non mentre si sviluppa).

    Controlla che la cartella da cui gira l'app sia proprio quella
    installata: cosi' un avvio di prova dal progetto non tocca l'installazione
    vera del computer.
    """
    try:
        return APP_ROOT.resolve() == DATA_ROOT.resolve()
    except Exception:  # noqa: BLE001
        return False


def is_owner() -> bool:
    """True se su questo computer c'e' la chiave del proprietario: li' i file
    restano visibili, il proprietario deve poter lavorare comodo."""
    try:
        return (DATA_ROOT / "admin" / "issuer.dat").exists()
    except Exception:  # noqa: BLE001
        return False


def make_snapshot() -> dict:
    """Crea (o rinfresca) l'istantanea dei file essenziali."""
    if not is_installed():
        return {"ok": False, "error": "app non installata"}
    try:
        GUARD_ROOT.mkdir(parents=True, exist_ok=True)
        man = _manifest()
        tmp = SNAPSHOT_FILE.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in man:
                src = APP_ROOT / rel
                if src.exists():
                    z.write(src, rel)
        if SNAPSHOT_FILE.exists():
            SNAPSHOT_FILE.unlink()
        tmp.replace(SNAPSHOT_FILE)
        MANIFEST_FILE.write_text(json.dumps(
            {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "files": man}, ensure_ascii=False), encoding="utf-8")
        hide(GUARD_ROOT)
        hide(SNAPSHOT_FILE)
        hide(MANIFEST_FILE)
        return {"ok": True, "files": len(man), "path": str(SNAPSHOT_FILE)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}


def _restore_from_snapshot(rel: str) -> bool:
    try:
        if not SNAPSHOT_FILE.exists():
            return False
        dest = APP_ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(SNAPSHOT_FILE) as z:
            with z.open(rel) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
        return True
    except Exception:  # noqa: BLE001
        return False


def check_and_restore() -> dict:
    """Verifica i file: se mancano o sono cambiati, li rimette al loro posto."""
    result = {"ok": True, "restored": [], "checked": 0}
    if not is_installed():
        return result
    try:
        if not MANIFEST_FILE.exists():
            make_snapshot()
            return result
        data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        files = data.get("files", {})
    except Exception:  # noqa: BLE001
        return result
    for rel, sha_old in files.items():
        result["checked"] += 1
        p = APP_ROOT / rel
        if not p.exists():
            # il file e' stato cancellato: torna al suo posto
            if _restore_from_snapshot(rel):
                result["restored"].append(rel)
        else:
            try:
                if _sha(p) != sha_old:
                    # il file e' stato modificato: torna com'era
                    if _restore_from_snapshot(rel):
                        result["restored"].append(rel)
            except Exception:  # noqa: BLE001
                pass
        if len(result["restored"]) >= MAX_RESTORE:
            break
    _STATE["restored"] = len(result["restored"])
    _STATE["checked"] = time.time()
    return result


# --------------------------------------------------------------------------- #
# guardia in background
# --------------------------------------------------------------------------- #
def _loop() -> None:
    while True:
        time.sleep(CHECK_EVERY)
        try:
            with _LOCK:
                check_and_restore()
        except Exception:  # noqa: BLE001
            pass


def start_guard() -> dict:
    """Nasconde le cartelle dell'app e avvia il controllo periodico."""
    if not is_installed():
        _STATE["installed"] = False
        return {"ok": False, "installed": False}
    if is_owner():
        # sul computer del proprietario (versione sviluppatore) i file restano
        # visibili: se per errore erano stati nascosti, li si rende visibili
        _STATE["installed"] = True
        _STATE["owner"] = True
        try:
            _STATE["unhidden"] = unhide_tree(DATA_ROOT)
        except Exception:  # noqa: BLE001
            _STATE["unhidden"] = 0
        return {"ok": True, "installed": True, "owner": True, "hidden": 0}
    try:
        GUARD_ROOT.mkdir(parents=True, exist_ok=True)
        hide(GUARD_ROOT)
        # i risultati dell'utente (canzoni, cover) restano visibili
        keep = [DATA_ROOT / "backend" / "storage" / "output"]
        n = hide_tree(DATA_ROOT, keep_visible=keep)
        for k in keep:
            if k.exists():
                unhide(k)
        _STATE["installed"] = True
        _STATE["hidden"] = n
        if not MANIFEST_FILE.exists():
            make_snapshot()
        else:
            check_and_restore()
        t = threading.Thread(target=_loop, daemon=True, name="bb-guard")
        t.start()
        return {"ok": True, "installed": True, "hidden": n}
    except Exception as e:  # noqa: BLE001
        _STATE["error"] = str(e)[:200]
        return {"ok": False, "installed": True, "error": str(e)[:200]}


def status() -> dict:
    """Stato della protezione (per l'interfaccia)."""
    installed = is_installed()
    files = 0
    if MANIFEST_FILE.exists():
        try:
            files = len(json.loads(MANIFEST_FILE.read_text(encoding="utf-8")).get("files", {}))
        except Exception:  # noqa: BLE001
            files = 0
    return {
        "installed": installed,
        "owner": is_owner(),
        "hidden": _STATE.get("hidden", 0),
        "files": files,
        "snapshot": str(SNAPSHOT_FILE) if SNAPSHOT_FILE.exists() else "",
        "checked": time.strftime("%H:%M:%S") if _STATE.get("checked") else "",
        "restored": _STATE.get("restored", 0),
        "error": _STATE.get("error", ""),
        "data_root": str(DATA_ROOT),
        "guard_root": str(GUARD_ROOT),
    }


def uninstall_prepare() -> dict:
    """Chiamato dal disinstaller: toglie 'nascosto' cosi' i file si possono cancellare."""
    n = unhide_tree(DATA_ROOT)
    n += unhide_tree(GUARD_ROOT)
    try:
        if GUARD_ROOT.exists():
            import shutil as _sh
            _sh.rmtree(GUARD_ROOT, ignore_errors=True)
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "unhidden": n}


if __name__ == "__main__":
    import json as _json
    import sys as _sys

    cmd = _sys.argv[1] if len(_sys.argv) > 1 else "status"
    if cmd == "snapshot":
        print(_json.dumps(make_snapshot(), ensure_ascii=False))
    elif cmd == "check":
        print(_json.dumps(check_and_restore(), ensure_ascii=False))
    elif cmd == "start":
        print(_json.dumps(start_guard(), ensure_ascii=False))
    elif cmd == "uninstall":
        print(_json.dumps(uninstall_prepare(), ensure_ascii=False))
    else:
        print(_json.dumps(status(), ensure_ascii=False))
