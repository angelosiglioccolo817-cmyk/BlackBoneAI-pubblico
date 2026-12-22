"""
Aggiornamenti dell'app: controlla su GitHub se c'e' una versione nuova, la
scarica e la installa.

Il file di configurazione (update_config.json, nella cartella backend) dice da
quale repository si legge:

    {"repo": "utente/blackbone-ai", "feed": ""}

"feed" e' facoltativo: se c'e', e' un indirizzo JSON alternativo che risponde
come l'API di GitHub ({"version": "...", "notes": "...", "url": "..."}).
Utile se il repository e' privato o se si preferisce non usare GitHub.

Il token di GitHub (serve solo al proprietario, per pubblicare i rilasci e
creare il gist della revoca) resta cifrato con DPAPI sul computer di chi
distribuisce l'app: non viene mai spedito al cliente.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import config

BASE_DIR = config.BASE_DIR
APP_ROOT = BASE_DIR.parent            # cartella che contiene frontend/, backend/, tools/
UPDATE_DIR = config.STORAGE_DIR / "updates"
CONFIG_FILE = BASE_DIR / "update_config.json"
LOCAL_FILE = config.STORAGE_DIR / "update.json"
GH_TOKEN_FILE = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BlackBoneAI" / "admin" / "github.dat"

API = "https://api.github.com"
UA = {"User-Agent": "BlackBoneAI-Updater/1.0", "Accept": "application/vnd.github+json"}
_AUDIO_RELEASE_NAME = re.compile(r"^BlackBone\s+AI(?:\s|$)", re.IGNORECASE)
_AUDIO_INSTALLER_NAME = re.compile(r"^BlackBoneAI-Installer\.(?:exe|zip)$", re.IGNORECASE)

# stato del download/installazione in corso (letto dal frontend)
STATE = {"busy": False, "phase": "", "percent": 0.0, "done": False,
         "error": "", "file": "", "version": "", "restart": False}

_CACHE = {"at": 0.0, "data": None}
_CACHE_TTL = 900        # non si interroga GitHub piu' di una volta ogni 15 minuti


# --------------------------------------------------------------------------- #
# configurazione
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> dict:
    try:
        if path.exists():
            # utf-8-sig: some file scritti da Windows hanno il BOM
            return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        pass
    return {}


def settings() -> dict:
    """Dove cercare gli aggiornamenti. La configurazione locale vince su quella del pacchetto."""
    cfg = dict(_read_json(CONFIG_FILE))
    local = _read_json(LOCAL_FILE)
    for k in ("repo", "feed", "channel"):
        if local.get(k):
            cfg[k] = local[k]
    cfg.setdefault("repo", "")
    cfg.setdefault("feed", "")
    cfg.setdefault("channel", "latest")
    return cfg


def save_settings(repo: str = "", feed: str = "", channel: str = "") -> dict:
    """Salva la configurazione sulla macchina (non nel pacchetto: gira su ogni PC)."""
    data = _read_json(LOCAL_FILE)
    if repo:
        data["repo"] = repo.strip().strip("/")
    if feed:
        data["feed"] = feed.strip()
    if channel:
        data["channel"] = channel.strip()
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return settings()


# --------------------------------------------------------------------------- #
# token GitHub (solo proprietario): cifrato con DPAPI
# --------------------------------------------------------------------------- #
def _dpapi_read(path: Path) -> str:
    try:
        import secure as license

        if path.exists():
            return json.loads(license.dpapi_unprotect(path.read_bytes()).decode("utf-8")).get("token", "")
    except Exception:  # noqa: BLE001
        pass
    return ""


def _dpapi_write(path: Path, token: str) -> None:
    try:
        import secure as license

        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"token": token.strip()}, ensure_ascii=False).encode("utf-8")
        path.write_bytes(license.dpapi_protect(raw))
    except Exception:  # noqa: BLE001
        pass


def github_token() -> str:
    return _dpapi_read(GH_TOKEN_FILE)


def set_github_token(token: str) -> dict:
    token = (token or "").strip()
    if token:
        _dpapi_write(GH_TOKEN_FILE, token)
    else:
        try:
            GH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
    return {"ok": True, "has_token": bool(github_token())}


# --------------------------------------------------------------------------- #
# versioni
# --------------------------------------------------------------------------- #
def version_key(text: str) -> tuple:
    """Trasforma '0.91-ALPHA' in una tupla confrontabile.

    Una versione senza suffisso e' piu' nuova della stessa versione con
    '-ALPHA': cosi' 0.91 e' piu' recente di 0.91-ALPHA.
    """
    s = str(text or "").strip().lstrip("vV")
    m = re.match(r"^(\d+(?:\.\d+)*)", s)
    nums = tuple(int(x) for x in m.group(1).split(".")) if m else (0,)
    while len(nums) < 3:
        nums = nums + (0,)
    tail = s[m.end():].strip() if m else s
    pre = 0 if tail else 1        # 1 = versione piena, 0 = prerelease (quindi piu' vecchia)
    return (nums, pre, tail.lower())


def is_newer(latest: str, current: str) -> bool:
    return version_key(latest) > version_key(current)


# --------------------------------------------------------------------------- #
# controllo degli aggiornamenti
# --------------------------------------------------------------------------- #
def _http_json(url: str, token: str = "", timeout: int = 12) -> dict:
    headers = dict(UA)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        # utf-8-sig: alcuni feed salvati con il BOM di Windows
        return json.loads(r.read().decode("utf-8-sig", "ignore"))


def _normalize_release(rel: dict, channel: str = "latest") -> dict:
    """Trasforma la risposta di GitHub in qualcosa di semplice da usare."""
    tag = str(rel.get("tag_name") or "")
    assets = []
    for a in rel.get("assets") or []:
        name = str(a.get("name") or "")
        assets.append({
            "name": name,
            "size": int(a.get("size") or 0),
            "url": str(a.get("browser_download_url") or ""),
            "kind": ("installer" if name.lower().endswith(".exe")
                     else "patch" if name.lower().endswith(".zip") else "file"),
        })
    return {
        "version": tag.lstrip("vV") or str(rel.get("name") or ""),
        "tag": tag,
        "name": str(rel.get("name") or tag),
        "notes": str(rel.get("body") or ""),
        "url": str(rel.get("html_url") or ""),
        "published": str(rel.get("published_at") or ""),
        "prerelease": bool(rel.get("prerelease")),
        "assets": assets,
        "channel": channel,
    }


def _is_audio_release(rel: dict) -> bool:
    """Riconosce una release dell'app audio, ignorando BlackBone Video."""
    name = str(rel.get("name") or "")
    if not _AUDIO_RELEASE_NAME.match(name):
        return False
    return any(
        _AUDIO_INSTALLER_NAME.fullmatch(str(asset.get("name") or ""))
        for asset in rel.get("assets") or []
    )


def _latest_audio_release(releases: list) -> dict | None:
    """Sceglie la release audio stabile piu' recente dalla lista GitHub."""
    return next(
        (rel for rel in releases
         if not rel.get("draft") and not rel.get("prerelease") and _is_audio_release(rel)),
        None,
    )


def check(force: bool = False) -> dict:
    """Controlla se c'e' una versione nuova. Non solleva mai: la rete puo' fallire."""
    cfg = settings()
    now = time.time()
    if not force and _CACHE["data"] and now - _CACHE["at"] <= _CACHE_TTL:
        return dict(_CACHE["data"])
    out = {
        "ok": False, "current": config.VERSION, "build": config.BUILD,
        "available": False, "version": config.VERSION, "notes": "", "url": "",
        "published": "", "assets": [], "error": "", "repo": cfg.get("repo", ""),
        "feed": cfg.get("feed", ""), "checked": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    data = None
    try:
        if cfg.get("feed"):
            data = _http_json(cfg["feed"])
            data = {
                "version": str(data.get("version") or data.get("tag_name") or "").lstrip("vV"),
                "tag": str(data.get("tag") or ""),
                "name": str(data.get("name") or ""),
                "notes": str(data.get("notes") or data.get("body") or ""),
                "url": str(data.get("url") or ""),
                "published": str(data.get("published") or ""),
                "prerelease": False,
                "assets": data.get("assets") or [],
            }
        elif cfg.get("repo"):
            repo = cfg["repo"].strip("/")
            channel = cfg.get("channel") or "latest"
            if channel == "latest":
                releases = _http_json(f"{API}/repos/{repo}/releases?per_page=100")
                release = _latest_audio_release(releases)
                if release:
                    data = _normalize_release(release, channel)
                else:
                    out["error"] = "nessuna release stabile di BlackBone AI audio trovata"
            else:
                release = _http_json(f"{API}/repos/{repo}/releases/{channel}")
                if _is_audio_release(release):
                    data = _normalize_release(release, channel)
                else:
                    out["error"] = "la release selezionata non contiene l'installer di BlackBone AI audio"
        else:
            out["error"] = "nessun repository indicato"
    except urllib.error.HTTPError as e:
        if e.code == 404 and cfg.get("repo"):
            # nessun rilascio pubblicato (o repository non ancora visibile):
            # non e' un errore, semplicemente non c'e' niente di nuovo
            out["error"] = ""
        else:
            out["error"] = f"GitHub ha risposto {e.code}"
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:180]
    if data and data.get("version"):
        out.update({k: v for k, v in data.items() if k in out})
        out["ok"] = True
        out["available"] = is_newer(data["version"], config.VERSION) and not (
            data.get("prerelease") and cfg.get("channel") == "latest")
        out["error"] = ""
    _CACHE.update({"at": now, "data": dict(out)})
    return dict(out)


# --------------------------------------------------------------------------- #
# download
# --------------------------------------------------------------------------- #
def _download(url: str, dest: Path, token: str = "") -> int:
    headers = {"User-Agent": UA["User-Agent"]}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    total = 0
    with urllib.request.urlopen(req, timeout=60) as r:
        try:
            total = int(r.headers.get("Content-Length") or 0)
        except Exception:  # noqa: BLE001
            total = 0
        got = 0
        with open(dest, "wb") as f:
            while True:
                chunk = r.read(262144)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total:
                    STATE["percent"] = round(min(100.0, got * 100.0 / total), 1)
                else:
                    STATE["percent"] = min(99.0, STATE["percent"] + 1.0)
    return total or dest.stat().st_size


def start_download(asset_url: str = "", version: str = "") -> dict:
    """Scarica l'aggiornamento in background (il frontend segue /update/state)."""
    if STATE["busy"]:
        return {"ok": False, "error": "c'e' gia' un'operazione in corso"}
    info = check()
    url = (asset_url or "").strip()
    assets = info.get("assets") or []
    if url and not any(a.get("url") == url for a in assets):
        return {"ok": False, "error": "il file non appartiene alla release audio selezionata"}
    if not url:
        # si preferisce l'installer: e' lui che aggiorna l'app sul posto
        for kind in ("installer", "patch"):
            for a in info.get("assets") or []:
                if a.get("kind") == kind and a.get("url"):
                    url = a["url"]
                    break
            if url:
                break
    if not url:
        return {"ok": False, "error": "nessun file da scaricare"}
    name = url.split("?")[0].rstrip("/").split("/")[-1] or "aggiornamento.bin"
    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPDATE_DIR / name
    STATE.update({"busy": True, "phase": "download", "percent": 0.0, "done": False,
                  "error": "", "file": str(dest), "version": version or info.get("version", "")})

    def worker():
        try:
            _download(url, dest)
            STATE.update({"phase": "scaricato", "percent": 100.0})
        except Exception as e:  # noqa: BLE001
            STATE.update({"error": f"{type(e).__name__}: {e}"[:200], "phase": "errore"})
        finally:
            STATE["busy"] = False

    threading.Thread(target=worker, name="bb-update-dl", daemon=True).start()
    return {"ok": True, "file": str(dest), "version": STATE["version"]}


# --------------------------------------------------------------------------- #
# installazione
# --------------------------------------------------------------------------- #
def _safe_extract_zip(zip_path: Path, dest_root: Path) -> list:
    """Estrae un pacchetto di aggiornamento senza uscire dalla cartella dell'app."""
    written = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/").lstrip("/")
            if not name or name.startswith("../"):
                continue
            target = (dest_root / name).resolve()
            try:
                target.relative_to(dest_root.resolve())
            except ValueError:
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(str(target.relative_to(dest_root)))
    return written


def install(file_path: str = "") -> dict:
    """Applica l'aggiornamento scaricato.

    L'aggiornamento e' l'installer stesso: lo lancia in modalita' aggiornamento,
    copia i file nuovi sopra l'app (modelli, dati e licenza restano intatti) e
    riapre l'app. Se il file e' uno zip, si sostituiscono direttamente i file.
    """
    path = Path(file_path or STATE.get("file") or "")
    if not path.exists():
        return {"ok": False, "error": "file non trovato"}
    STATE.update({"busy": True, "phase": "installa", "percent": 100.0, "error": ""})
    try:
        if path.suffix.lower() == ".exe":
            import subprocess

            # l'app deve chiudersi prima che l'installer tocchi i file:
            # ci pensa restart.py, che aspetta e poi lancia l'installer.
            script = BASE_DIR / "restart.py"
            exe = Path(sys.executable)
            pythonw = exe.with_name("pythonw.exe")
            run = str(pythonw if pythonw.exists() else exe)
            subprocess.Popen([run, str(script), "--update", str(path)],
                             cwd=str(BASE_DIR), close_fds=True)
            STATE.update({"phase": "installer avviato", "restart": True})
            return {"ok": True, "mode": "installer", "restart": True}
        if path.suffix.lower() == ".zip":
            written = _safe_extract_zip(path, APP_ROOT)
            STATE.update({"phase": "installato", "done": True, "restart": True})
            return {"ok": True, "mode": "zip", "files": written, "restart": True}
        return {"ok": False, "error": "formato non supportato"}
    except Exception as e:  # noqa: BLE001
        STATE.update({"error": f"{type(e).__name__}: {e}"[:200], "phase": "errore"})
        return {"ok": False, "error": STATE["error"]}
    finally:
        STATE["busy"] = False


def state() -> dict:
    return dict(STATE)


# --------------------------------------------------------------------------- #
# pubblicazione di un rilascio (solo proprietario)
# --------------------------------------------------------------------------- #
def _create_repo(repo: str, headers: dict) -> tuple:
    """Crea il repository su GitHub (publico). Ritorna (ok, motivo dell'errore)."""
    name = repo.split("/")[-1]
    try:
        payload = json.dumps({
            "name": name, "private": False, "auto_init": True,
            "description": "BlackBone AI - cover vocali con l'intelligenza artificiale",
            "has_issues": False, "has_wiki": False,
        }).encode("utf-8")
        req = urllib.request.Request(f"{API}/user/repos", data=payload,
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return True, ""
    except urllib.error.HTTPError as e:
        det = e.read().decode("utf-8", "ignore")[:200]
        if e.code in (401, 403):
            return False, ("il token non ha il permesso di creare repository "
                           "(serve 'Administration: Read and write')")
        return False, f"GitHub ha risposto {e.code}: {det}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:160]


def publish_release(repo: str = "", tag: str = "", name: str = "", notes: str = "",
                    assets: list | None = None, draft: bool = False,
                    prerelease: bool = False, version: str = "") -> dict:
    """Crea (o aggiorna) un rilascio su GitHub e carica i file allegati.

    Serve il token di GitHub salvato nel pannello. Usato dal proprietario per
    pubblicare le nuove versioni: da li' l'app dei clienti le trova da sola.
    """
    token = github_token()
    if not token:
        return {"ok": False, "error": "token GitHub non salvato"}
    cfg = settings()
    repo = (repo or cfg.get("repo") or "").strip().strip("/")
    if not repo:
        return {"ok": False, "error": "repository non indicato"}
    ver = (version or "").strip() or config.VERSION
    tag = (tag or ("v" + ver)).strip()
    name = (name or f"BlackBone AI {ver}").strip()
    body = notes or ""
    if not body:
        try:
            import changelog

            body = changelog.release_notes(ver)
        except Exception:  # noqa: BLE001
            body = ""
    headers = dict(UA)
    headers["Authorization"] = f"Bearer {token}"
    rel = None
    for attempt in (1, 2):
        try:
            payload = json.dumps({
                "tag_name": tag, "name": name, "body": body,
                "draft": bool(draft), "prerelease": bool(prerelease),
            }).encode("utf-8")
            req = urllib.request.Request(f"{API}/repos/{repo}/releases", data=payload,
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=30) as r:
                rel = json.loads(r.read().decode("utf-8", "ignore"))
            break
        except urllib.error.HTTPError as e:
            body_txt = e.read().decode("utf-8", "ignore")[:200]
            if attempt == 1 and e.code == 404:
                # il repository non esiste ancora: lo creo e riprovo
                ok, why = _create_repo(repo, headers)
                if not ok:
                    return {"ok": False, "error": (
                        f"Il repository '{repo}' non esiste e non riesco a crearlo: {why}. "
                        f"Crealo a mano su github.com/new (lasciandolo pubblico, cosi' i clienti "
                        f"trovano gli aggiornamenti) e poi riprova.")}
                continue
            if e.code in (401, 403):
                return {"ok": False, "error": (
                    f"GitHub ha rifiutato il token ({e.code}): {body_txt}. "
                    f"Al token manca il permesso 'Contents: Read and write' sul repository.")}
            return {"ok": False, "error": f"GitHub ha risposto {e.code}: {body_txt}"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    if not rel:
        return {"ok": False, "error": "rilascio non creato"}
    files = [Path(p) for p in (assets or []) if p]
    if not files:
        # nessun file indicato: si allega l'installer (e' lui che aggiorna
        # l'app dei clienti), prendendolo dalla cartella dist.
        dist = APP_ROOT / "dist"
        for cand in (dist / "BlackBoneAI-Installer.exe", dist / "BlackBoneAI-Installer.zip"):
            if cand.exists():
                files.append(cand)
        if not files and dist.exists():
            for cand in sorted(dist.glob("BlackBoneAI-Installer.*")):
                if cand.is_file():
                    files.append(cand)
                    break
    uploaded = []
    for p in files:
        if not p.exists():
            uploaded.append(f"{p.name}: file non trovato")
            continue
        up = _upload_asset(repo, rel.get("upload_url", ""), p, token)
        if up.get("ok"):
            uploaded.append(up["name"])
        else:
            uploaded.append(f"{p.name}: {up.get('error', 'errore')}")
    return {"ok": True, "repo": repo, "tag": tag, "url": rel.get("html_url", ""),
            "id": rel.get("id"), "uploaded": uploaded}


def _upload_asset(repo: str, upload_url: str, path: Path, token: str) -> dict:
    upload_url = upload_url.split("{")[0] or f"{API}/repos/{repo}/releases/assets"
    name = urllib.parse.quote(path.name)
    url = f"{upload_url}?name={name}"
    headers = {"Authorization": f"Bearer {token}", "User-Agent": UA["User-Agent"],
               "Content-Type": "application/octet-stream"}
    try:
        data = path.read_bytes()
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read().decode("utf-8", "ignore"))
        return {"ok": True, "name": out.get("name", path.name),
                "url": out.get("browser_download_url", "")}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}


if __name__ == "__main__":
    # uso da riga di comando: python updater.py [check]
    cmd = (sys.argv[1] if len(sys.argv) > 1 else "check").lower()
    if cmd == "check":
        print(json.dumps(check(force=True), ensure_ascii=False, indent=2))
    elif cmd == "publish":
        print(json.dumps(publish_release(), ensure_ascii=False, indent=2))
