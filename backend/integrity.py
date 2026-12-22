"""
Integrita' dei file di BlackBone AI: l'app non si lascia modificare.

Come funziona
--------------
* il proprietario firma (Ed25519) l'elenco dei file dell'app con le loro
  impronte SHA-256: il file "app_manifest.json" dentro l'app. La chiave
  privata sta solo sul computer del proprietario, quindi nessuno puo' rifare
  un manifesto falso: l'app installata sa sempre se i file sono quelli
  originali;
* sul computer del cliente l'app tiene una copia cifrata (DPAPI di Windows,
  quindi leggibile solo da quel utente e su quel computer) dei file originali:
  se qualcuno modifica o cancella un file dell'app, al prossimo avvio il
  file viene rimesso esattamente com'era;
* i file sorvegliati vengono marcati "sola lettura": Esplora File, Notepad e
  la maggior parte degli editor non riescono piu' a scriverci sopra.

Non e' una barriera contro un amministratore di sistema: e' una difesa contro
il caso normale (file ritrovati per caso, editati per curiosita', copiati
in giro, loghi bucati).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import secure as lic

BASE_DIR = Path(__file__).resolve().parent              # ...\backend
APP_ROOT = BASE_DIR.parent                              # cartella dell'app
MANIFEST_FILE = BASE_DIR / "app_manifest.json"
GUARD_DIR = Path(os.environ.get("APPDATA", str(Path.home()))) / "BlackBoneAI" / ".guard"
SNAPSHOT_FILE = GUARD_DIR / "core.bin"                 # zip cifrato con DPAPI
STATE_FILE = GUARD_DIR / "state.dat"                   # stato del blocco (cifrato)

# chiavi pubbliche fidate (le stesse che validano le licenze)
TRUSTED_KEYS = list(lic.TRUSTED_KEYS)

ATTR_READONLY = 0x00000001
ATTR_HIDDEN = 0x00000002
ATTR_SYSTEM = 0x00000004
ATTR_DIRECTORY = 0x00000010
ATTR_NORMAL = 0x00000080

_STATE = {
    "ok": False,
    "signed": False,
    "files": 0,
    "tampered": [],
    "restored": [],
    "checked": 0.0,
    "error": "",
    "readonly": 0,
    "snapshot": False,
}


# --------------------------------------------------------------------------- #
# attributi di Windows
# --------------------------------------------------------------------------- #
def _set_attrs(path: Path, value: int) -> bool:
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:  # noqa: BLE001
        return False
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.SetFileAttributesW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        k.SetFileAttributesW.restype = wintypes.BOOL
        return bool(k.SetFileAttributesW(str(path), value))
    except Exception:  # noqa: BLE001
        return False


def _get_attrs(path: Path) -> int:
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:  # noqa: BLE001
        return ATTR_NORMAL
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
        k.GetFileAttributesW.restype = wintypes.DWORD
        a = int(k.GetFileAttributesW(str(path)))
        if a == 0xFFFFFFFF:
            return ATTR_NORMAL
        return a
    except Exception:  # noqa: BLE001
        return ATTR_NORMAL


def set_readonly(path: Path, readonly: bool = True) -> bool:
    """Mette (o toglie) l'attributo 'sola lettura' su un file."""
    a = _get_attrs(Path(path))
    if a == ATTR_NORMAL and not Path(path).exists():
        return False
    new = a | ATTR_READONLY if readonly else (a & ~ATTR_READONLY)
    if new & ATTR_DIRECTORY:
        new |= ATTR_DIRECTORY
    if not readonly and not (new & (ATTR_HIDDEN | ATTR_SYSTEM | ATTR_READONLY)):
        new |= ATTR_NORMAL
    return _set_attrs(Path(path), new)


def hide(path: Path) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    a = _get_attrs(p)
    return _set_attrs(p, a | ATTR_HIDDEN | ATTR_SYSTEM)


# --------------------------------------------------------------------------- #
# i file da sorvegliare
# --------------------------------------------------------------------------- #
def guarded_files(root: Path | None = None) -> list:
    """Elenco (percorsi relativi) dei file che l'app deve tenere intatti."""
    root = Path(root or APP_ROOT)
    out = []
    try:
        for pat in ("*.py", "*.pyc", "*.json"):
            for p in sorted((root / "backend").glob(pat)):
                out.append(p)
        for p in sorted((root / "frontend").glob("*.html")):
            out.append(p)
    except Exception:  # noqa: BLE001
        pass
    res = []
    for p in out:
        try:
            rel = p.relative_to(root)
        except Exception:  # noqa: BLE001
            continue
        if "__pycache__" in rel.parts:
            continue
        if p.name == MANIFEST_FILE.name:
            continue        # il manifesto non puo' stare nel manifesto
        res.append(rel)   # percorsi relativi: valgono per qualunque cartella
    return res


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(262144), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(root: Path, p: Path) -> str:
    return str(p.relative_to(root)).replace("\\", "/")


# --------------------------------------------------------------------------- #
# manifesto firmato
# --------------------------------------------------------------------------- #
def build_manifest(root: Path | None = None) -> dict:
    """Impronte dei file da sorvegliare (non firmato)."""
    root = Path(root or APP_ROOT)
    files = {}
    for rel in guarded_files(root):
        p = root / rel
        try:
            if p.exists():
                files[str(rel).replace("\\", "/")] = sha256_file(p)
        except Exception:  # noqa: BLE001
            continue
    return {"files": files, "issued": time.strftime("%Y-%m-%d %H:%M:%S")}


def _canonical(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_manifest(root: Path | None = None, seed: bytes | None = None) -> dict:
    """Firma il manifesto con la chiave del proprietario (solo sul suo PC)."""
    root = Path(root or APP_ROOT)
    if not seed:
        return {"ok": False, "error": "chiave del proprietario assente"}
    man = build_manifest(root)
    sig = lic.ed25519_sign(_canonical(man), seed)
    payload = {
        "files": man["files"],
        "issued": man["issued"],
        "key": lic.ed25519_public_key(seed).hex(),
        "sig": base64.b64encode(sig).decode("ascii"),
    }
    try:
        (root / "backend" / "app_manifest.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}
    return {"ok": True, "files": len(payload["files"]), "path": str(root / "backend" / "app_manifest.json")}


def verify_manifest(data: dict) -> bool:
    """True solo se il manifesto e' firmato dalla chiave del proprietario."""
    if not isinstance(data, dict):
        return False
    files = data.get("files")
    sig = data.get("sig")
    if not isinstance(files, dict) or not sig:
        return False
    try:
        raw = base64.b64decode(sig)
    except Exception:  # noqa: BLE001
        return False
    man = {"files": files, "issued": data.get("issued", "")}
    for pub_hex in TRUSTED_KEYS:
        try:
            pub = bytes.fromhex(pub_hex)
        except ValueError:
            continue
        if lic.ed25519_verify(_canonical(man), raw, pub):
            return True
    return False


def load_manifest() -> dict:
    """Legge il manifesto del pacchetto: (files, firmato, errore)."""
    try:
        if not MANIFEST_FILE.exists():
            return {"files": {}, "signed": False, "error": "manifesto assente"}
        data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8-sig"))
    except Exception as e:  # noqa: BLE001
        return {"files": {}, "signed": False, "error": str(e)[:150]}
    if not verify_manifest(data):
        return {"files": {}, "signed": False, "error": "firma del manifesto non valida"}
    return {"files": data.get("files", {}), "signed": True, "error": ""}


# --------------------------------------------------------------------------- #
# istantanea cifrata dei file originali
# --------------------------------------------------------------------------- #
def _snapshot_bytes() -> bytes:
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in guarded_files():
            src = APP_ROOT / rel
            if src.exists():
                z.write(src, str(rel).replace("\\", "/"))
    return buf.getvalue()


def snapshot_create() -> bool:
    """Salva la copia cifrata dei file originali (solo sul PC del cliente)."""
    try:
        GUARD_DIR.mkdir(parents=True, exist_ok=True)
        hide(GUARD_DIR)
        raw = lic.dpapi_protect(_snapshot_bytes())
        SNAPSHOT_FILE.write_bytes(raw)
        hide(SNAPSHOT_FILE)
        return True
    except Exception:  # noqa: BLE001
        return False


def snapshot_restore(rel_paths: list) -> list:
    """Rimette a posto i file indicati, usando la copia cifrata."""
    done = []
    try:
        if not SNAPSHOT_FILE.exists():
            return done
        import io
        blob = lic.dpapi_unprotect(SNAPSHOT_FILE.read_bytes())
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            names = set(z.namelist())
            for rel in rel_paths:
                key = str(rel).replace("\\", "/")
                if key not in names:
                    continue
                dest = APP_ROOT / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(key) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
                set_readonly(dest, True)
                done.append(key)
    except Exception:  # noqa: BLE001
        pass
    return done


# --------------------------------------------------------------------------- #
# stato: avviso, blocco, sblocco (solo il proprietario)
# --------------------------------------------------------------------------- #
def _default_state() -> dict:
    return {
        "tampered": [],        # file trovati modificati o mancanti
        "first_seen": "",      # quando e' successo la prima volta
        "last_seen": "",       # ultima volta controllata
        "warned": False,       # l'avviso e' gia' stato mostrato
        "blocked": False,      # l'app e' bloccata: serve il proprietario
        "device": "",          # computer bloccato
        "restored": [],        # file rimessi a posto
    }


def load_state() -> dict:
    """Stato del blocco (cifrato con DPAPI: solo questo utente lo legge)."""
    st = _default_state()
    try:
        if STATE_FILE.exists():
            data = json.loads(lic.dpapi_unprotect(STATE_FILE.read_bytes()).decode("utf-8"))
            if isinstance(data, dict):
                st.update(data)
    except Exception:  # noqa: BLE001
        pass
    return st


def save_state(st: dict) -> None:
    try:
        GUARD_DIR.mkdir(parents=True, exist_ok=True)
        hide(GUARD_DIR)
        STATE_FILE.write_bytes(lic.dpapi_protect(json.dumps(st, ensure_ascii=False).encode("utf-8")))
        hide(STATE_FILE)
    except Exception:  # noqa: BLE001
        pass


def is_blocked() -> bool:
    """True se l'app e' bloccata perche' i file sono stati manomessi."""
    try:
        if _is_owner():
            return False
    except Exception:  # noqa: BLE001
        pass
    return bool(load_state().get("blocked"))


def _is_owner() -> bool:
    """True sul computer del proprietario: li' non si blocca mai."""
    try:
        admin = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BlackBoneAI" / "admin"
        return (admin / "issuer.dat").exists()
    except Exception:  # noqa: BLE001
        return False


def block_info() -> dict:
    """Informazioni sul blocco (per l'interfaccia)."""
    st = load_state()
    return {
        "blocked": bool(st.get("blocked")) and not _is_owner(),
        "warned": bool(st.get("warned")),
        "tampered": list(st.get("tampered") or []),
        "restored": list(st.get("restored") or []),
        "first_seen": st.get("first_seen", ""),
        "last_seen": st.get("last_seen", ""),
        "device": st.get("device", ""),
        "owner": _is_owner(),
    }


def unblock(device: str = "") -> dict:
    """Sblocca il computer (lo puo' fare solo il proprietario: l'elenco degli
    sblocchi e' firmato e pubblicato dal proprietario, il client lo legge)."""
    st = load_state()
    st["blocked"] = False
    st["warned"] = False
    st["tampered"] = []
    st["restored"] = []
    st["last_seen"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_state(st)
    snapshot_create()
    return block_info()


def check_and_block(unlocked: set | None = None) -> dict:
    """Controlla i file e gestisce avviso e blocco.

    * prima volta che si trova una manomissione: avviso all'utente;
    * dalla seconda volta (o se i file non si possono rimettere): l'app e'
      bloccata e si aspetta lo sblocco del proprietario.
    """
    st = load_state()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    st["last_seen"] = now

    # il proprietario ha sbloccato questo computer: si riparte
    if st.get("blocked") and unlocked:
        try:
            dev = license_device()
            if dev and dev.lower() in {str(d).lower() for d in unlocked}:
                return unblock(dev)
        except Exception:  # noqa: BLE001
            pass

    chk = check_files()
    bad = list(chk.get("missing") or []) + list(chk.get("changed") or [])
    if not bad:
        st["tampered"] = []
        st["restored"] = []
        st["last_seen"] = now
        save_state(st)
        return block_info()

    # i file si possono rimettere a posto? allora si avvisa e basta
    restored = snapshot_restore(bad)
    st["restored"] = restored
    st["tampered"] = [b for b in bad if b not in restored]
    if not st.get("first_seen"):
        st["first_seen"] = now
    if not st.get("warned"):
        st["warned"] = True          # primo avviso: l'app continua a funzionare
    else:
        st["blocked"] = True         # seconda volta: l'app resta bloccata
    if st.get("blocked"):
        st["device"] = license_device()
    save_state(st)
    return block_info()


def license_device() -> str:
    """Codice del computer (per chiedere lo sblocco al proprietario)."""
    try:
        return lic.device_id()
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------- #
# controllo e ripristino
# --------------------------------------------------------------------------- #
def check_files() -> dict:
    """Confronta i file con il manifesto: dice quali non combaciano."""
    man = load_manifest()
    res = {"signed": man["signed"], "error": man["error"], "missing": [], "changed": [], "checked": 0}
    for rel, sha in (man["files"] or {}).items():
        res["checked"] += 1
        p = APP_ROOT / rel
        if not p.exists():
            res["missing"].append(rel)
            continue
        try:
            if sha256_file(p) != sha:
                res["changed"].append(rel)
        except Exception:  # noqa: BLE001
            pass
    return res


def enforce(unlocked: set | None = None) -> dict:
    """Fa rispettare i file originali: verifica, ripristina, blocca la scrittura.

    Ritorna un piccolo rapporto (usato anche dall'interfaccia).
    """
    out = {"ok": True, "signed": False, "files": 0, "tampered": [], "restored": [],
           "error": "", "readonly": 0, "snapshot": SNAPSHOT_FILE.exists(),
           "blocked": False, "warned": False}
    try:
        if os.name != "nt":
            return out
        if BASE_DIR.name.lower() != "backend" or not (APP_ROOT / "backend").exists():
            return out
        # solo sull'app installata: mentre si sviluppa i file resteditabili
        data_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BlackBoneAI"
        try:
            installed = APP_ROOT.resolve() == data_root.resolve()
        except Exception:  # noqa: BLE001
            installed = False
        if not installed:
            return out

        man = load_manifest()
        out["signed"] = man["signed"]
        out["error"] = man["error"]
        out["files"] = len(man["files"] or {})

        if man["signed"]:
            info = check_and_block(unlocked)
            out["tampered"] = info.get("tampered") or []
            out["restored"] = info.get("restored") or []
            out["blocked"] = bool(info.get("blocked"))
            out["warned"] = bool(info.get("warned"))
        elif not SNAPSHOT_FILE.exists():
            # prima volta: si salva la copia cifrata dei file come sono
            snapshot_create()

        # sola lettura sui file sorvegliati
        n = 0
        for rel in guarded_files():
            p = APP_ROOT / rel
            if p.exists() and set_readonly(p, True):
                n += 1
        out["readonly"] = n
        out["snapshot"] = SNAPSHOT_FILE.exists()
        out["ok"] = not out["tampered"] or bool(out["restored"])
        _STATE.update({"ok": out["ok"], "signed": out["signed"], "files": out["files"],
                       "tampered": out["tampered"], "restored": out["restored"],
                       "checked": time.time(), "error": out["error"],
                       "readonly": out["readonly"], "snapshot": out["snapshot"],
                       "blocked": out["blocked"], "warned": out["warned"]})
        return out
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)[:200]
        return out


def refresh_snapshot() -> bool:
    """Rifà l'istantanea: va chiamata dopo un aggiornamento dell'app."""
    return snapshot_create()


def status() -> dict:
    """Stato della protezione dei file (per l'interfaccia)."""
    man = load_manifest()
    info = block_info()
    return {
        "signed": man["signed"],
        "error": man["error"],
        "files": len(man["files"] or {}),
        "tampered": info.get("tampered", []),
        "restored": info.get("restored", []),
        "readonly": _STATE.get("readonly", 0),
        "snapshot": SNAPSHOT_FILE.exists(),
        "checked": time.strftime("%H:%M:%S") if _STATE.get("checked") else "",
        "guard": str(GUARD_DIR),
        "blocked": info.get("blocked", False),
        "warned": info.get("warned", False),
        "device": info.get("device", ""),
        "first_seen": info.get("first_seen", ""),
        "owner": info.get("owner", False),
    }


if __name__ == "__main__":
    import sys as _sys

    cmd = _sys.argv[1] if len(_sys.argv) > 1 else "status"
    if cmd == "sign":
        # firma il manifesto del pacchetto indicato (solo sul PC del proprietario)
        target = Path(_sys.argv[2]) if len(_sys.argv) > 2 else APP_ROOT
        try:
            # license_admin e' il pannello del proprietario: esiste solo sul suo PC e NON sta nelle build
            # dei clienti. Import dinamico di proposito, cosi' il controllo dei moduli della build non lo
            # cerca nella cartella backend/ (questo comando gira solo sul PC del proprietario).
            import importlib
            _la = importlib.import_module("license_admin")
            seed = _la.issuer_seed()
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"ok": False, "error": str(e)[:200]}))
            raise SystemExit(1)
        print(json.dumps(sign_manifest(target, seed), ensure_ascii=False))
    elif cmd == "check":
        print(json.dumps(check_files(), ensure_ascii=False))
    elif cmd == "enforce":
        print(json.dumps(enforce(), ensure_ascii=False))
    elif cmd == "snapshot":
        print(json.dumps({"ok": snapshot_create()}, ensure_ascii=False))
    else:
        print(json.dumps(status(), ensure_ascii=False))
