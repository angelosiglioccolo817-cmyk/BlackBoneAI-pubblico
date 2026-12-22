"""
API locale di BlackBone AI (FastAPI). Serve anche l'interfaccia (frontend/index.html) su "/".

Avvio da terminale (debug):   python -m uvicorn main:app --port 8766
Avvio normale:                app.py (finestra nativa)
"""
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import traceback
import threading
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

# ---------- log di crash globale (scrive su disco prima che il processo si chiuda)
_orig_excepthook = sys.excepthook
_orig_threading_excepthook = threading.excepthook

def _write_crash(exc_type, exc_value, exc_tb):
    try:
        p = STORAGE_DIR / "crash.log"
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n===== CRASH =====\n")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
    except Exception:
        pass

def _sys_excepthook(t, v, tb):
    _write_crash(t, v, tb)
    _orig_excepthook(t, v, tb)

def _thread_excepthook(args):
    _write_crash(getattr(args, 'exc_type', None), getattr(args, 'exc_value', None), getattr(args, 'exc_traceback', None) or getattr(args, 'tb', None))
    _orig_threading_excepthook(args)

sys.excepthook = _sys_excepthook
threading.excepthook = _thread_excepthook

from fastapi import Body, FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from gpu_routes import router as gpu_router  # "Più GPU": va PRIMA di config/torch (ordine GPU)
import config
import deps
from config import UPLOADS_DIR, MODELS_DIR, OUTPUT_DIR, FRONTEND_DIR, STORAGE_DIR, WARMUP_DELAY, OVERLAY_VIDEOS_DIR
from jobs import JobCancelled, JobManager
from runner import run_pipeline, find_output
from pipeline.params import parse_params, capabilities
from downloads import DownloadBusyError, DownloadManager
from training import Trainer, TrainConfig
from separation_trainer import SeparationTrainer as SepTrainer, TrainConfig as SepTrainConfig, build_loaders
from remote import RemoteAccess, LOGIN_HTML, COOKIE, is_loopback, local_addresses
from system import system_status as system_status_info
from automation import Trash, apply_rules, read_rules, write_rules, export_all
from voicetools import merge_models, fingerprint
from pipeline.plugins import available as available_plugins
from musicgen import MUSIC_PRESETS, MUSIC_STYLES, NOTE_NAMES, generate_yue2, generate_yue2_song
from yue2_studio import YuE2StudioService
from discord_rpc import DiscordPresence


def _prepare_yue2() -> None:
    convert_module = sys.modules.get("pipeline.convert")
    if convert_module:
        try:
            convert_module.hub.unload_all()
        except RuntimeError as exc:
            raise RuntimeError(str(exc)) from exc


_plans: dict[str, dict] = {}        # piani ABC in corso o conclusi (id -> stato)
_plans_lock = threading.Lock()
_yue2_manual = False   # True se l'utente ha aperto lo studio YuE2 a mano (non va chiuso da solo)


def _release_yue2_if_idle(skip_job_id: str | None = None) -> None:
    """Finito un lavoro libera la GPU, se nessun altro lavoro musicale o piano e' attivo
    e lo studio non e' stato aperto a mano dall'utente."""
    if _yue2_manual:
        return
    for other in manager.list_jobs():
        if (other.get("mode") == "music" and other.get("id") != skip_job_id
                and other.get("status") in ("queued", "running")):
            return
    with _plans_lock:
        if any(plan["status"] == "running" for plan in _plans.values()):
            return
    yue2_studio.stop()


def _prepare_separation(report) -> None:
    """Se manca un componente leggero (es. onnxruntime) la separazione lo installa da sola e riprova."""
    deps.status_hook = lambda message: report(0, 0.1, message)
    try:
        deps.patch_pipeline()
    except Exception as exc:  # noqa: BLE001 - al peggio resta il comportamento di prima
        print(f"[deps] riparazione automatica non attiva: {exc}")


def _run_job(job: dict, report, cancel_event) -> dict:
    try:
        return _run_job_inner(job, report, cancel_event)
    finally:
        deps.status_hook = None        # il messaggio di stato appartiene solo al lavoro in corso


def _run_job_inner(job: dict, report, cancel_event) -> dict:
    if job.get("mode") != "enhance" and not (job.get("_spec") or {}).get("_song_options"):
        _prepare_separation(report)    # la canzone completa e il miglioramento non separano nulla
    if job.get("mode") == "enhance":
        return _run_enhancement_job(job, report, cancel_event)
    if job.get("mode") != "music":
        return run_pipeline(
            job,
            report,
            cancel_event,
            request_confirmation=manager.request_confirmation,
        )
    spec = job["_spec"]
    song = spec.get("_song_options")
    if not downloads.is_installed("yue2_groove"):
        raise RuntimeError("Installa YuE2 Groove da Scarica > Componenti.")
    if not song and not downloads.is_installed("demucs"):
        raise RuntimeError(
            "Il separatore htdemucs non e' installato. Installa YuE2 Groove "
            "oppure il componente Separazione htdemucs."
        )
    if trainer.running:
        raise RuntimeError("Attendi la fine dell'allenamento prima di usare YuE2.")
    _prepare_yue2()
    try:
        if song:
            return generate_yue2_song(
                job_id=job["id"],
                options=song,
                output_dir=OUTPUT_DIR,
                studio=yue2_studio,
                report=report,
                cancel_event=cancel_event,
            )
        return generate_yue2(
            job_id=job["id"],
            vocal_path=Path(spec["_music_vocal_path"]) if spec.get("_music_vocal_path") else None,
            reference_path=Path(spec["_music_reference_path"]) if spec.get("_music_reference_path") else None,
            options=spec["_music_options"],
            output_dir=OUTPUT_DIR,
            studio=yue2_studio,
            report=report,
            cancel_event=cancel_event,
        )
    finally:
        _release_yue2_if_idle(job["id"])


def _run_enhancement_job(job: dict, report, cancel_event) -> dict:
    import soundfile as sf

    from pipeline.mix import remix_enhanced_vocal
    from pipeline.separate import separate_track

    enhancer = job.get("enhancer") or (job.get("_spec") or {}).get("enhancer") or "deepfilternet"
    if enhancer != "deepfilternet":
        raise RuntimeError(
            "VoiceFixer non e' piu' supportato. Usa DeepFilterNet 3 dalla scheda Migliora."
        )

    def check():
        if cancel_event.is_set():
            raise JobCancelled()

    if trainer.running:
        raise RuntimeError("Attendi la fine dell'allenamento prima di migliorare una cover.")
    if yue2_studio.running:
        raise RuntimeError("Ferma prima lo studio YuE2 per liberare la GPU.")
    source_id = str(job.get("enhanced_from") or "")
    source = manager.get_private(source_id)
    if not source or source.get("status") != "done":
        raise RuntimeError("La cover originale non e' piu' disponibile nella coda.")
    source_spec = source.get("_spec") or {}
    song_path = Path(str(source_spec.get("_song_path") or ""))
    vocal_path = find_output(source_id, "vocals")
    if not song_path.is_file() or vocal_path is None:
        raise RuntimeError("Manca la voce o la canzone originale necessaria per migliorare la cover.")

    try:
        from pipeline.params import parse_params
        from runner import _shifted_instrumental

        params = parse_params(source.get("params") or source_spec.get("params") or {})
        _prepare_yue2()
        check()
        report(0, 0.0, "Recupero la base strumentale originale")
        stems = separate_track(
            song_path,
            source_id,
            progress_cb=lambda fraction, message=None: report(
                0, fraction, message or "Recupero la base strumentale originale"
            ),
            shifts=params.demucs_shifts,
            overlap=params.demucs_overlap,
            cancel_event=cancel_event,
            model=params.sep_model,
            use_cache=True,
        )
        check()

        vocal, sample_rate = sf.read(str(vocal_path), dtype="float32")
        from pipeline.enhance import enhance_audio
        report(1, 0.0, "Caricamento AI locale DeepFilterNet3")
        enhanced = enhance_audio(vocal, sample_rate, check, report)
        instrumental = Path(stems["instrumental"])
        if params.key_shift:
            instrumental = _shifted_instrumental(
                instrumental, sample_rate, params.key_shift, source_id
            )
        check()
        report(2, 0.0, "Ricostruzione della cover migliorata")
        output = remix_enhanced_vocal(
            enhanced, instrumental, sample_rate, job["id"], params=params
        )
        check()
        report(2, 1.0, "Cover migliorata")
        return {
            "download_url": f"/download/{job['id']}",
            "vocals_url": f"/download/{job['id']}?kind=vocals",
            "output_ext": output["final"].suffix.lstrip("."),
        }
    except Exception:
        for kind in ("final", "vocals"):
            for path in OUTPUT_DIR.glob(f"{job['id']}_{kind}.*"):
                path.unlink(missing_ok=True)
        raise


manager = JobManager(_run_job, history_path=STORAGE_DIR / "history.json")
trash = Trash(STORAGE_DIR, days=7)


# Discord Rich Presence: parte da sola, nessuna libreria extra (vedi discord_rpc.py).
# L'ID applicazione e' pubblico; il token di un Bot Discord NON va usato qui.
discord_presence = DiscordPresence(STORAGE_DIR / "discord.json", config.VERSION, lambda: manager.list_jobs())


@asynccontextmanager
async def lifespan(_app):
    try:
        discord_presence.start()
    except Exception as exc:
        print(f"[Discord RPC] Impossibile avviare: {exc}")

    # Se l'app era stata chiusa durante un allenamento, lo si riaggancia (o si completa l'installazione)
    try:
        trainer.recover()
    except Exception:
        pass
    # file dell'app nascosti + copia di sicurezza: i file non si cancellano
    # per sbaglio, si tolgono solo col disinstaller
    try:
        if protect_mod is not None:
            protect_mod.start_guard()
    except Exception:
        pass

    try:
        yield
    finally:
        try:
            discord_presence.stop()
        except Exception:
            pass
        try:
            manager.shutdown()
        finally:
            yue2_studio.stop()


app = FastAPI(title="BlackBone AI", lifespan=lifespan)
app.include_router(gpu_router)  # "Più GPU": /system/gpus e /system/gpu-config

# L'interfaccia e' servita da qui stesso: nessun altro sito deve poter comandare il motore locale
# (ad esempio una pagina web aperta nel browser che invia richieste a 127.0.0.1). Blocco le richieste con
# un'origine diversa dalla nostra e quelle con un nome host sospetto (DNS rebinding).
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


remote = RemoteAccess(STORAGE_DIR / "remote.json")
_DESKTOP_ONLY = ("/system/", "/remote/pin")

_CORS_HEADERS = [
    (b"access-control-allow-origin", b"*"),
    (b"access-control-allow-methods", b"GET, POST, PUT, DELETE, OPTIONS"),
    (b"access-control-allow-headers", b"*"),
]


def _apply_cors_headers(response) -> None:
    """Aggiunge header CORS a una risposta (Starlette Headers e' immutabile, ma _list e' mutabile)."""
    headers_list = response.headers._list
    cors_keys = {k for k, _ in _CORS_HEADERS}
    headers_list[:] = [(k, v) for k, v in headers_list if k not in cors_keys]
    headers_list.extend(_CORS_HEADERS)


@app.middleware("http")
async def access_guard(request, call_next):
    from fastapi.responses import JSONResponse, HTMLResponse
    ip = request.client.host if request.client else ""
    path = request.url.path
    if is_loopback(ip):
        # il PC stesso (la finestra dell'app): solo origini locali, contro pagine web che comandano il motore (DNS rebinding)
        hdr = request.headers.get("host") or ""
        host = "[::1]" if hdr.startswith("[") else hdr.rsplit(":", 1)[0].lower()
        if host and host not in _LOCAL_HOSTS and host != "testserver":
            return JSONResponse({"detail": "Host non consentito"}, status_code=403, headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
        origin = request.headers.get("origin")
        if origin and origin != "null" and urlparse_host(origin) not in _LOCAL_HOSTS:
            return JSONResponse({"detail": "Origine non consentita"}, status_code=403, headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
        if request.method == "OPTIONS":
            return JSONResponse({"ok": True}, status_code=200, headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
        response = await call_next(request)
        _apply_cors_headers(response)
        return response
    # un altro dispositivo (telefono): solo se attivato, solo da Tailscale / rete locale, solo con il PIN
    if not config.REMOTE_ACTIVE or not remote.enabled or not remote.client_allowed(ip):
        return JSONResponse({"detail": "Accesso da altri dispositivi non consentito"}, status_code=403,
                            headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
    if path == "/remote/login":
        return await call_next(request)
    if not remote.check_token(request.cookies.get(COOKIE)):
        if request.method == "GET" and path == "/":
            return HTMLResponse(LOGIN_HTML, headers={"Cache-Control": "no-store", **dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS)})
        return JSONResponse({"detail": "Serve il PIN"}, status_code=401, headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
    origin = request.headers.get("origin")
    if origin and origin != "null" and urlparse_host(origin) != urlparse_host("//" + (request.headers.get("host") or "")):
        return JSONResponse({"detail": "Origine non consentita"}, status_code=403, headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
    if any(path.startswith(p) for p in _DESKTOP_ONLY) or path.endswith("/save-to-downloads"):
        return JSONResponse({"detail": "Questa azione si fa solo dal computer"}, status_code=403,
                            headers=dict((k.decode(), v.decode()) for k, v in _CORS_HEADERS))
    response = await call_next(request)
    _apply_cors_headers(response)
    return response


def urlparse_host(u: str) -> str:
    from urllib.parse import urlparse
    try:
        h = urlparse(u).hostname or ""
    except ValueError:
        return ""
    return "[::1]" if h == "::1" else h.lower()

def _train_device():
    try:
        return config.DEVICE
    except AttributeError:
        return "cpu"


trainer = Trainer(config.TRAIN_DIR, config.RVC_TRAIN_DIR, MODELS_DIR, device=_train_device())
sep_trainer: SepTrainer | None = None
downloads = DownloadManager(config.BASE_DIR, MODELS_DIR, config.RVC_TRAIN_DIR, STORAGE_DIR / "downloads_done.json")
yue2_studio = YuE2StudioService(
    STORAGE_DIR / "components" / "yue2-groove",
    client_script=Path(__file__).with_name("yue2_gradio_client.py"),
)


def _require_yue2_stopped() -> None:
    if yue2_studio.running:
        raise HTTPException(409, "Ferma prima lo studio YuE2 per liberare la GPU.")


_NAME_RE = re.compile(r"^[\w\- ]{1,64}$")


def _lazy_hub():
    from pipeline.convert import hub  # import tardivo: non carica torch finche' non serve
    return hub


def _model_dir(name: str) -> Path:
    if not _NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome modello non valido")
    return MODELS_DIR / "rvc" / name


def _safe_filename(name: str | None, default: str = "audio") -> str:
    base = Path(name or default).name
    base = re.sub(r"[^\w.\- ()\[\]]", "_", base).strip(" .") or default
    return base[-120:]


def _save_upload(up: UploadFile, dest: Path):
    with open(dest, "wb") as f:
        shutil.copyfileobj(up.file, f, 1 << 20)


VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".m2ts",
              ".mpg", ".mpeg", ".3gp", ".wmv", ".flv"}


def _ffmpeg_bin():
    try:
        from pipeline.mix import find_ffmpeg
        return find_ffmpeg()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def _run_ffmpeg(args, timeout=900) -> bool:
    try:
        r = subprocess.run([str(a) for a in args], capture_output=True, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _extract_video_audio(video_path: Path) -> Path | None:
    """Audio del video -> WAV con lo stesso nome: la pipeline legge quello, il video resta il file 'sorgente'."""
    ff = _ffmpeg_bin()
    if not ff:
        return None
    wav = video_path.with_suffix(".wav")
    if _run_ffmpeg([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path),
                    "-vn", "-c:a", "pcm_s16le", str(wav)]) and wav.exists() and wav.stat().st_size > 1024:
        return wav
    wav.unlink(missing_ok=True)
    return None


def _video_poster_id(video_path: Path) -> str | None:
    """Un frame del video -> copertina PNG in storage/covers (stesso sistema di Spotify): resta visibile in Coda."""
    ff = _ffmpeg_bin()
    if not ff:
        return None
    try:
        from streaming import COVERS_DIR
    except Exception:  # noqa: BLE001
        return None
    COVERS_DIR.mkdir(parents=True, exist_ok=True)
    cid = uuid.uuid4().hex[:16]
    png = COVERS_DIR / f"{cid}.png"
    ok = _run_ffmpeg([ff, "-hide_banner", "-loglevel", "error", "-y", "-ss", "2", "-i", str(video_path),
                      "-frames:v", "1", str(png)], timeout=120)
    if not ok or not png.exists() or png.stat().st_size < 512:
        ok = _run_ffmpeg([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path),
                          "-frames:v", "1", str(png)], timeout=120)
    if ok and png.exists() and png.stat().st_size >= 512:
        return cid
    png.unlink(missing_ok=True)
    return None


def _save_music_upload(up: UploadFile, slot: str) -> Path:
    allowed = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
    suffix = Path(up.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Formato audio non supportato per {slot}.")
    target_dir = STORAGE_DIR / "music" / "incoming"
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / f"{uuid.uuid4().hex}_{slot}{suffix}"
    total = 0
    try:
        with dest.open("wb") as output:
            while True:
                chunk = up.file.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > 200 * 1024 * 1024:
                    raise HTTPException(413, "Ogni file audio deve essere inferiore a 200 MB.")
                output.write(chunk)
        if total == 0:
            raise HTTPException(400, f"Il file {slot} e' vuoto.")
        return dest
    except Exception:
        dest.unlink(missing_ok=True)
        raise


def _has_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


# ------------------------------------------------------------------ interfaccia
def _remote_state(request) -> dict:
    local = is_loopback(request.client.host if request.client else "")
    port = config.APP_PORT
    return {"enabled": remote.enabled, "active": bool(config.REMOTE_ACTIVE), "local": local, "port": port,
            "pin": remote.pin if local else None,
            "urls": [f"http://{ip}:{port}/" for ip in local_addresses()] if local else [],
            "restart_needed": remote.enabled != bool(config.REMOTE_ACTIVE)}


@app.get("/remote")
def remote_state(request: Request):
    return _remote_state(request)


class _RemoteSet(BaseModel):
    enabled: bool


@app.post("/remote")
def remote_set(body: _RemoteSet, request: Request):
    if not is_loopback(request.client.host if request.client else ""):
        raise HTTPException(403, "Questa azione si fa solo dal computer")
    remote.set_enabled(body.enabled)
    return _remote_state(request)


@app.post("/remote/pin")
def remote_pin(request: Request):
    remote.regenerate_pin()
    return _remote_state(request)


class _Login(BaseModel):
    pin: str


@app.post("/remote/login")
def remote_login(body: _Login, request: Request):
    from fastapi.responses import JSONResponse
    ip = request.client.host if request.client else ""
    try:
        tok = remote.verify_pin(ip, body.pin)
    except PermissionError as e:
        raise HTTPException(429, str(e))
    if not tok:
        raise HTTPException(401, "PIN non valido")
    r = JSONResponse({"ok": True})
    r.set_cookie(COOKIE, tok, max_age=30 * 86400, httponly=True, samesite="strict", path="/")
    return r


@app.get("/", response_class=HTMLResponse)
def index():
    p = FRONTEND_DIR / "index.html"
    if not p.exists():
        raise HTTPException(404, f"Interfaccia non trovata: {p}")
    return HTMLResponse(p.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/overlay", response_class=HTMLResponse)
def overlay_page():
    """Pagina overlay trasparente per i video (logo circolare + anello a ritmo)."""
    p = FRONTEND_DIR / "overlay.html"
    if not p.exists():
        raise HTTPException(404, f"Overlay non trovato: {p}")
    return HTMLResponse(p.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.post("/overlay/open")
def overlay_open(src: str = "mic", size: int = 180, color: str = "", pos: str = ""):
    """Apre l'overlay nel browser vero del PC.

    Serve perche' nella finestra dell'app (WebView2/pywebview) window.open()
    viene ignorato in silenzio: il pulsante "Apri overlay" non faceva niente.
    Solo in un browser vero l'overlay puo' chiedere microfono/audio di sistema.
    """
    import webbrowser as _wb
    src = src if src in ("mic", "sys", "demo") else "mic"
    try:
        size = max(80, min(420, int(size)))
    except (TypeError, ValueError):
        size = 180
    qs = f"?src={src}&size={size}"
    if color == "black":
        qs += "&color=black"
    if pos in ("bl", "tr", "tl"):
        qs += f"&pos={pos}"
    url = f"http://127.0.0.1:{config.APP_PORT}/overlay{qs}"
    threading.Thread(target=_wb.open, args=(url,), daemon=True).start()
    return {"ok": True, "url": url}


_OVERLAY_VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".ts", ".mpg", ".mpeg", ".wmv", ".flv", ".3gp"}
_OVERLAY_VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
                        ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".m4v": "video/mp4"}


@app.post("/overlay/video")
def overlay_video_upload(file: UploadFile = File(...)):
    """Carica il video da mettere SOTTO il logo e lo ricodifica in MP4/H.264:
    i browser non leggono MKV, HEVC e tanti altri contenitori, ffmpeg li converte
    cosi' il video si VEDE davvero (nell'overlay e in OBS). Senza ffmpeg resta l'originale."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _OVERLAY_VIDEO_EXTS:
        raise HTTPException(400, "Formato video non supportato (usa mp4, webm, mov, mkv o avi).")
    OVERLAY_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stem = uuid.uuid4().hex[:12]
    orig = OVERLAY_VIDEOS_DIR / (stem + suffix)
    with open(orig, "wb") as out:
        shutil.copyfileobj(file.file, out, length=1 << 20)
    ff = _ffmpeg_bin()
    if ff:
        # MAI ricodificare sullo stesso percorso del file appena caricato: ffmpeg
        # tronca l'ingresso mentre scrive e la conversione fallisce (per gli .mp4
        # il vecchio codice cancellava perfino il file originale: 404 in overlay).
        tmp = OVERLAY_VIDEOS_DIR / (stem + ".tmp.mp4")
        ok = _run_ffmpeg([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(orig),
                          "-map", "0:v:0", "-map", "0:a?",
                          "-vf", "scale=min(1920\\,iw):-2",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                          "-pix_fmt", "yuv420p", "-tag:v", "avc1",
                          "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                          str(tmp)], timeout=1800)
        if ok and tmp.exists() and tmp.stat().st_size > 4096:
            final = OVERLAY_VIDEOS_DIR / (stem + ".mp4")
            tmp.replace(final)
            if final != orig:
                orig.unlink(missing_ok=True)
            return {"ok": True, "name": final.name, "url": f"/overlay/video/{final.name}", "transcoded": True}
        tmp.unlink(missing_ok=True)  # solo il temporaneo: l'originale resta sempre servibile
    return {"ok": True, "name": orig.name, "url": f"/overlay/video/{orig.name}", "transcoded": False}


@app.get("/overlay/video/{name}")
def overlay_video_file(name: str, request: Request):
    p = OVERLAY_VIDEOS_DIR / Path(name).name
    if p.suffix.lower() not in _OVERLAY_VIDEO_EXTS or not p.is_file():
        raise HTTPException(404, "Video non trovato")
    media = _OVERLAY_VIDEO_TYPES.get(p.suffix.lower(), "video/mp4")
    size = p.stat().st_size
    # Range esplicito: senza 206 i browser (e il Browser di OBS) faticano a
    # caricare/cercare nei video grandi; FileResponse qui ignora la richiesta.
    m = re.match(r"bytes=(\d*)-(\d*)", request.headers.get("range", "") or "")
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
        else:  # suffisso: ultimi N byte
            start = max(0, size - int(m.group(2))); end = size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"})
        length = end - start + 1

        def _gen():
            with open(p, "rb") as fh:
                fh.seek(start)
                left = length
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    left -= len(chunk)
                    yield chunk

        return StreamingResponse(_gen(), status_code=206, media_type=media, headers={
            "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes",
            "Content-Length": str(length), "Cache-Control": "no-store"})
    return FileResponse(str(p), media_type=media,
                        headers={"Cache-Control": "no-store", "Accept-Ranges": "bytes"})


def _overlay_logo_png(size: int, color: str) -> Path:
    """Logo BlackBone trasparente (anello a tacche + cerchio + 7 barre) per il video finale."""
    import logoburn
    return logoburn.logo_png(size, color)


@app.post("/overlay/render")
def overlay_render(name: str = "", size: int = 180, pos: str = "br", color: str = ""):
    """Crea il video FINALE con il logo sopra (ffmpeg sul file caricato: niente registrazione)
    e lo restituisce da scaricare. Logo animato a tempo di musica, audio del video invariato."""
    src = OVERLAY_VIDEOS_DIR / Path(name).name
    if src.suffix.lower() not in _OVERLAY_VIDEO_EXTS or not src.is_file():
        raise HTTPException(404, "Video non trovato: caricalo prima con «Video sotto il logo».")
    ff = _ffmpeg_bin()
    if not ff:
        raise HTTPException(503, "ffmpeg non disponibile: ripara l'installazione per scaricare il risultato.")
    try:
        size = max(80, min(420, int(size)))
    except (TypeError, ValueError):
        size = 180
    color = "black" if color == "black" else "white"
    pos = pos if pos in ("br", "bl", "tr", "tl") else "br"
    out = OVERLAY_VIDEOS_DIR / f"rendered-{src.stem}-{size}-{pos}-{color}.mp4"
    out.unlink(missing_ok=True)
    import logoburn
    ok = logoburn.burn_logo(src, out, size=size, pos=pos, color=color, ff=ff, timeout=1800)
    if not ok or not out.exists() or out.stat().st_size < 4096:
        out.unlink(missing_ok=True)
        raise HTTPException(500, "ffmpeg non è riuscito a creare il video finale (formato sorgente non letto?).")
    return {"ok": True, "name": out.name, "url": f"/overlay/video/{out.name}"}


@app.get("/health")
def health():
    return {"ok": True, "app": "blackbone-cover-ai"}


@app.get("/version")
def version():
    """Versione dell'app e note di rilascio (finestra "Novita'" e pagina Cronologia)."""
    from changelog import NOTES, HISTORY
    return {"version": config.VERSION, "build": config.BUILD, "notes": NOTES, "history": HISTORY}


# ------------------------------------------------------------------ avvio
# Niente licenze: l'app parte e basta. L'endpoint /startup e' quello che usa la
# schermata di avvio dell'interfaccia (controlli e ingresso in BlackBone).
try:  # protezione dei file (nascosti + copia di sicurezza)
    import protect as protect_mod
except Exception:  # noqa: BLE001
    protect_mod = None

_COVER_CACHE = {}
_BOOT_AT = time.time()


class FlexBody(BaseModel):
    password: str = ""
    id: str = ""
    tier: str = "standard"
    expires: str = ""
    device: str = ""
    customer: str = ""
    note: str = ""
    url: str = ""
    data: dict = {}


class UpdateBody(BaseModel):
    repo: str = ""
    feed: str = ""
    channel: str = ""
    token: str = ""
    url: str = ""
    version: str = ""
    file: str = ""
    tag: str = ""
    name: str = ""
    notes: str = ""
    assets: list = []
    draft: bool = False
    prerelease: bool = False
    no: bool = False


def is_developer() -> bool:
    """True sul computer del proprietario (i file restano visibili, la protezione non parte)."""
    try:
        if protect_mod is not None and protect_mod.is_owner():
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


@app.get("/startup")
def startup_info():
    """Stato di avvio di BlackBone: la schermata iniziale lo mostra e poi entra nell'app."""
    steps = []

    def step(key, label, ok, detail=""):
        steps.append({"key": key, "label": label, "ok": bool(ok), "detail": detail})

    step("engine", "Motore locale", True, f"versione {config.VERSION}")
    try:
        n_models = len(_list_models())
        step("models", "Modelli vocali", True, f"{n_models} installati")
    except Exception as exc:  # noqa: BLE001
        n_models = 0
        step("models", "Modelli vocali", False, str(exc)[:120])
    try:
        import system as system_mod
        gpu = system_mod._gpu_info() or {}
        name = gpu.get("name") or gpu.get("label") or ""
        step("gpu", "Scheda video", True, name or "nessuna GPU rilevata: uso la CPU")
    except Exception:  # noqa: BLE001
        step("gpu", "Scheda video", True, "controllo non disponibile")
    return {
        "ready": True,
        "version": config.VERSION,
        "build": config.BUILD,
        "uptime": round(time.time() - _BOOT_AT, 1),
        "models": n_models,
        "steps": steps,
    }


# ------------------------------------------------------------------ musica da Spotify
def _clean_art(text: str | None) -> dict | None:
    """Copertina/titolo/artista scelti dall'utente per una canzone: solo dati puliti."""
    if not text:
        return None
    try:
        d = json.loads(text)
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    import re as _re
    cid = str(d.get("cover_id") or "")
    if cid and not _re.fullmatch(r"[0-9a-f]{16}", cid):
        cid = ""
    out = {
        "title": str(d.get("title") or "")[:160].strip(),
        "artist": str(d.get("artist") or "")[:160].strip(),
        "cover_id": cid,
        "service": str(d.get("service") or "")[:20],
    }
    return out if (out["title"] or out["cover_id"]) else None


class SpotBody(BaseModel):
    url: str = ""


@app.post("/spot/resolve")
def spot_resolve(body: SpotBody):
    """Link Spotify/YouTube/SoundCloud -> titolo, artista, copertina (salvata in locale)."""
    import streaming
    try:
        return streaming.resolve(body.url)
    except streaming.StreamingError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"lettura del link non riuscita: {str(exc)[:160]}")


@app.get("/spot/now")
def spot_now():
    """Canzone che sta suonando adesso su questo PC (Spotify, YouTube Music, browser...)."""
    import streaming
    return streaming.now_playing()


@app.get("/spot/art/{cover_id}")
def spot_art(cover_id: str):
    """Copertina salvata (PNG)."""
    from fastapi.responses import FileResponse
    import streaming
    p = streaming.cover_path(cover_id)
    if p is None:
        raise HTTPException(404, "copertina non trovata")
    return FileResponse(str(p), media_type="image/png", headers={"Cache-Control": "public, max-age=604800"})








# ------------------------------------------------------------------ scheda Music: scarica e converti da un link
import musicdl as musicdl_mod  # noqa: E402
import studio_fx as studio_mod  # noqa: E402


class MusicDlBody(BaseModel):
    url: str = ""
    format: str = "mp3"
    token: str = ""
    album: bool = False


@app.post("/musicdl/start")
def musicdl_start(body: MusicDlBody):
    """Link YouTube/SoundCloud/Spotify/diretto -> scarica la canzone e la converte nel formato scelto."""
    try:
        return musicdl_mod.start(body.url, body.format, body.token, album=body.album)
    except musicdl_mod.MusicDlError as exc:
        raise HTTPException(400, str(exc))


@app.get("/musicdl")
def musicdl_list():
    return {"jobs": musicdl_mod.list_jobs(), "yt_dlp": musicdl_mod.yt_dlp_available()}


@app.get("/musicdl/{job_id}")
def musicdl_status(job_id: str):
    job = musicdl_mod.get_job(job_id)
    if job is None:
        raise HTTPException(404, "download non trovato")
    return job


@app.post("/musicdl/{job_id}/cancel")
def musicdl_cancel(job_id: str):
    if not musicdl_mod.cancel(job_id):
        raise HTTPException(409, "download inesistente o gia' concluso")
    return {"ok": True}


@app.delete("/musicdl/{job_id}")
def musicdl_delete(job_id: str):
    if not musicdl_mod.delete(job_id):
        raise HTTPException(404, "download non trovato")
    return {"ok": True}


@app.get("/musicdl/{job_id}/download")
def musicdl_download(job_id: str, inline: bool = False):
    """Il file convertito: allegato (download) oppure inline (anteprima/player)."""
    p = musicdl_mod.job_path(job_id)
    if p is None:
        raise HTTPException(404, "file non trovato")
    job = musicdl_mod.get_job(job_id) or {}
    headers = {} if inline else {"Content-Disposition": f'attachment; filename="{p.name}"'}
    return FileResponse(str(p), media_type="audio/*", filename=None if inline else p.name, headers=headers)


# ------------------------------------------------------------------ scheda Studio: effetti voce sui file
class StudioStartBody(BaseModel):
    source_type: str = ""      # "musicdl" (download Music) | "queue" (cover finita in Coda)
    source_id: str = ""
    fx: dict = {}
    format: str = "mp3"
    title: str = ""
    artist: str = ""
    cover_id: str = ""
    look: str = ""


def _studio_source(body: StudioStartBody):
    """Percorso del file di partenza da una fonte gia' presente nell'app."""
    if body.source_type == "musicdl":
        p = musicdl_mod.job_path(body.source_id or "")
        job = musicdl_mod.get_job(body.source_id or "") or {}
        return p, (job.get("file_name") or (p.name if p else "")), job
    if body.source_type == "queue":
        p = find_output(body.source_id or "", "final")
        job = manager.get(body.source_id or "") if body.source_id else None
        return p, (p.name if p else ""), (job or {})
    return None, "", {}


@app.post("/studio/start")
def studio_start(body: StudioStartBody):
    """Applica la catena effetti a un download Music o a una cover in Coda ed esporta."""
    p, name, src = _studio_source(body)
    if p is None:
        raise HTTPException(404, "file di partenza non trovato (finito o eliminato?)")
    title = body.title or str(src.get("title") or "")
    artist = body.artist or str(src.get("artist") or "")
    cover_id = body.cover_id or str(src.get("cover_id") or "")
    try:
        return studio_mod.start(p, name, body.fx, body.format, source_type=body.source_type or "file",
                                title=title, artist=artist, cover_id=cover_id, look=body.look)
    except studio_mod.StudioError as exc:
        raise HTTPException(400, str(exc))


@app.post("/studio/start-upload")
async def studio_start_upload(file: UploadFile = File(...), fx: str = Form("{}"),
                              format: str = Form("mp3"), title: str = Form(""), artist: str = Form(""),
                              look: str = Form("")):
    """Applica la catena effetti a un file audio caricato (o a un VIDEO: se ne usa l'audio, via ffmpeg)."""
    allowed = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus",
               ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, "Formato non supportato: usa un audio (mp3, wav, flac, m4a…) o un video (mp4, mkv, webm…).")
    try:
        fx_data = json.loads(fx or "{}")
    except ValueError:
        raise HTTPException(400, "effetti non validi")
    job_id = uuid.uuid4().hex[:12]
    dest_dir = studio_mod.STUDIO_DIR / "_incoming"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{job_id}{suffix}"
    _save_upload(file, dest)
    try:
        return studio_mod.start(dest, _safe_filename(file.filename), fx_data, format, source_type="file",
                                title=title, artist=artist, look=look)
    except studio_mod.StudioError as exc:
        raise HTTPException(400, str(exc))


@app.get("/studio/jobs")
def studio_jobs():
    return {"jobs": studio_mod.list_jobs(), "looks": list(studio_mod.LOOKS),
            "default_fx": studio_mod.DEFAULT_FX}


@app.get("/studio/{job_id}")
def studio_status(job_id: str):
    job = studio_mod.get_job(job_id)
    if job is None:
        raise HTTPException(404, "lavoro non trovato")
    return job


@app.post("/studio/{job_id}/cancel")
def studio_cancel(job_id: str):
    if not studio_mod.cancel(job_id):
        raise HTTPException(409, "lavoro inesistente o gia' concluso")
    return {"ok": True}


@app.delete("/studio/{job_id}")
def studio_delete(job_id: str):
    if not studio_mod.delete(job_id):
        raise HTTPException(404, "lavoro non trovato")
    return {"ok": True}


@app.get("/studio/{job_id}/download")
def studio_download(job_id: str, inline: bool = False):
    p = studio_mod.job_path(job_id)
    if p is None:
        raise HTTPException(404, "file non trovato")
    headers = {} if inline else {"Content-Disposition": f'attachment; filename="{p.name}"'}
    return FileResponse(str(p), media_type="audio/*", filename=None if inline else p.name, headers=headers)


# ------------------------------------------------------------------ aggiornamenti
# L'app controlla GitHub: se c'e' una release nuova te lo dice e, con un clic,
# la scarica e la installa. Chi distribuisce l'app pubblica la release dal pannello.
import updater as updater_mod  # noqa: E402


@app.get("/update/check")
def update_check(force: bool = False):
    """C'e' una versione nuova? (controlla GitHub, con cache di 15 minuti)"""
    return updater_mod.check(force=force)


@app.get("/update/state")
def update_state():
    """Avanzamento del download o dell'installazione in corso."""
    return updater_mod.state()


@app.post("/update/download")
def update_download(body: UpdateBody):
    """Scarica l'aggiornamento in background."""
    res = updater_mod.start_download(str(body.url or ""), str(body.version or ""))
    if not res.get("ok"):
        raise HTTPException(400, res.get("error", "download non riuscito"))
    return res


@app.post("/update/install")
def update_install(body: UpdateBody):
    """Installa il file scaricato (zip: sostituisce i file dell'app; exe: avvia l'installer)."""
    res = updater_mod.install(str(body.file or ""))
    if not res.get("ok"):
        raise HTTPException(400, res.get("error", "installazione non riuscita"))
    return res


@app.get("/update/settings")
def update_settings():
    """Dove cercare gli aggiornamenti e stato del token GitHub."""
    cfg = updater_mod.settings()
    cfg["has_token"] = bool(updater_mod.github_token())
    cfg["version"] = config.VERSION
    cfg["build"] = config.BUILD
    return cfg


@app.post("/update/settings")
def update_set_settings(body: UpdateBody):
    """Salva repository, feed e token GitHub (il token resta cifrato sul computer)."""
    if body.token:
        updater_mod.set_github_token(str(body.token))
    cfg = updater_mod.save_settings(
        repo=str(body.repo or ""),
        feed=str(body.feed or ""),
        channel=str(body.channel or ""),
    )
    cfg["has_token"] = bool(updater_mod.github_token())
    return cfg




@app.post("/update/restart")
def update_restart(body: UpdateBody):
    """Riavvia l'app dopo l'aggiornamento."""
    import subprocess

    if body.no:
        return {"ok": True, "restart": False}
    try:
        script = config.BASE_DIR / "restart.py"
        exe = Path(sys.executable)
        pythonw = exe.with_name("pythonw.exe")
        run = str(pythonw if pythonw.exists() else exe)
        subprocess.Popen([run, str(script)], cwd=str(config.BASE_DIR), close_fds=True)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}

    def _bye():
        time.sleep(1.2)
        os._exit(0)

    threading.Thread(target=_bye, daemon=True).start()
    return {"ok": True, "restart": True}


@app.get("/layout")
def layout_get():
    """Layout delle schede salvato su questo computer."""
    try:
        import layout as layout_mod

        return layout_mod.get_layout()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:160]}


@app.post("/layout")
def layout_save(body: FlexBody):
    """Salva il layout delle schede (riordine, larghezza, blocchi nascosti)."""
    try:
        import layout as layout_mod

        data = body.data if isinstance(body.data, dict) else {}
        return {"ok": True, "layout": layout_mod.save_layout(data)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}"[:160])


@app.delete("/layout")
def layout_clear():
    """Toglie il layout salvato: tutto torna come all'inizio."""
    try:
        import layout as layout_mod

        layout_mod.clear_layout()
        return {"ok": True}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}"[:160])


@app.get("/system/protect")
def system_protect():
    """Stato della protezione dei file (nascosti, copia di sicurezza)."""
    if protect_mod is None:
        return {"installed": False, "error": "modulo non disponibile"}
    return protect_mod.status()


@app.post("/system/protect")
def system_protect_action(body: FlexBody):
    """Nasconde i file dell'app / crea la copia di sicurezza / verifica l'integrita'."""
    if protect_mod is None:
        raise HTTPException(500, "modulo non disponibile")
    action = (body.data or {}).get("action", "") if isinstance(body.data, dict) else ""
    if action == "snapshot":
        res = protect_mod.make_snapshot()
    elif action == "hide":
        res = protect_mod.start_guard()
    elif action == "check":
        res = protect_mod.check_and_restore()
    elif action == "unhide":
        # toglie gli attributi nascosto/sistema: serve al proprietario per
        # aggiornare l'app a mano e all'installer per sostituire i file
        n = protect_mod.unhide_tree(protect_mod.DATA_ROOT)
        res = {"ok": True, "files": n}
    else:
        res = {"ok": False, "error": "azione sconosciuta"}
    res["status"] = protect_mod.status()
    return res


@app.get("/cover-art")
def cover_art(seed: str = "", text: str = "", size: int = 512):
    """Disegna la copertina di un brano (PNG): la stessa che va dentro il file esportato."""
    from fastapi.responses import Response

    try:
        import coverart as coverart_mod
    except Exception:  # noqa: BLE001
        raise HTTPException(500, "modulo non disponibile")
    size = max(64, min(1024, int(size or 512)))
    key = (str(seed), str(text), size)
    cached = _COVER_CACHE.get(key)
    if cached is None:
        try:
            cached = coverart_mod.render(seed, text, size)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"copertina non riuscita: {e}")
        if len(_COVER_CACHE) > 120:
            _COVER_CACHE.clear()
        _COVER_CACHE[key] = cached
    return Response(content=cached, media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


# ------------------------------------------------------------------ analisi della voce
@app.post("/analyze/voice")
async def analyze_voice(file: UploadFile = File(...)):
    """Estensione e qualita' di una voce (file audio caricato a mano)."""
    import numpy as np
    import soundfile as sf
    from pipeline import dsp
    ext = Path((file.filename or "voce.wav")).suffix.lower()
    if ext not in (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif", ".m4a", ".mp4"):
        ext = ".wav"
    tmp = UPLOADS_DIR / f"analisi_{uuid.uuid4().hex[:8]}{ext}"
    try:
        _save_upload(file, tmp)
        data, sr = sf.read(str(tmp), dtype="float32")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"File audio non leggibile: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    rng = dsp.f0_range(data, sr)
    qc = dsp.analyze_qc(data, sr)
    return {"range": rng, "qc": qc, "duration_s": round(len(data) / max(1, sr), 2)}


@app.get("/analyze/result/{job_id}")
def analyze_result(job_id: str):
    """Controllo automatico di una cover gia' pronta (clip, muti, salti di pitch)."""
    import numpy as np
    import soundfile as sf
    from pipeline import dsp
    from runner import find_output
    path = find_output(job_id, "final") or find_output(job_id, "vocals")
    if not path:
        raise HTTPException(404, "Risultato non trovato")
    try:
        data, sr = sf.read(str(path), dtype="float32")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"File audio non leggibile: {e}")
    return {"qc": dsp.analyze_qc(data, sr), "range": dsp.f0_range(data, sr),
            "file": path.name, "duration_s": round(len(data) / max(1, sr), 2)}


# ------------------------------------------------------------------ condivisione
@app.get("/share/qr")
def share_qr(data: str = "", fmt: str = "svg"):
    """Codice QR (SVG o PNG) con un testo o un indirizzo: per passare l'app al telefono."""
    from fastapi.responses import Response
    from share import qr_png, qr_svg
    data = (data or "").strip()[:1024]
    if not data:
        raise HTTPException(400, "serve il testo da codificare")
    try:
        if fmt.lower() == "png":
            return Response(qr_png(data), media_type="image/png",
                            headers={"Cache-Control": "no-store"})
        return Response(qr_svg(data), media_type="image/svg+xml",
                        headers={"Cache-Control": "no-store"})
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Impossibile generare il codice QR: {e}")


@app.get("/share/address")
def share_address():
    """Indirizzi utili per raggiungere l'app dal telefono."""
    from remote import local_addresses
    urls = [f"http://{ip}:{config.APP_PORT}" for ip in local_addresses()]
    return {"addresses": urls, "remote_active": config.REMOTE_ACTIVE}


@app.get("/capabilities")
def get_capabilities():
    caps = capabilities()
    try:
        from pipeline.pitch import available_methods
        caps["available_pitch_methods"] = available_methods()
    except Exception:
        caps["available_pitch_methods"] = ["rmvpe"]
    from pipeline.mix import find_ffmpeg
    caps["ffmpeg"] = bool(find_ffmpeg())
    try:
        import musicdl as _musicdl_mod
        caps["musicdl"] = True
        caps["yt_dlp"] = _musicdl_mod.yt_dlp_available()
    except Exception:  # noqa: BLE001
        caps["musicdl"] = False
        caps["yt_dlp"] = False
    caps["studio_fx"] = True
    caps["seedvc"] = config.SEED_VC_DIR.exists()
    from pipeline.separate import cache_size_mb
    caps["cache_mb"] = cache_size_mb()
    caps["output_dir"] = str(OUTPUT_DIR)
    caps["files"] = {
        "rmvpe": config.RMVPE_MODEL_PATH.exists(),
        "hubert": config.HUBERT_MODEL_PATH.exists() or _has_module("transformers"),
    }
    return caps


# ----------------------------------------------------------------------- modelli
def _read_meta(name: str) -> dict:
    f = MODELS_DIR / "rvc" / name / "meta.json"
    base = {"favorite": False, "note": "", "f0_up_key": 0, "color": ""}
    try:
        base.update({k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if k in base})
    except (OSError, ValueError):
        pass
    return base


def _list_models():
    rvc_dir = MODELS_DIR / "rvc"
    loaded = set()
    try:
        loaded = set(_lazy_hub().loaded())
    except Exception:
        pass
    out = []
    if rvc_dir.exists():
        for p in sorted(rvc_dir.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_dir():
                continue
            pth, idx = p / "model.pth", p / "index.index"
            if not pth.exists():
                continue
            out.append({
                "meta": _read_meta(p.name),
                "name": p.name,
                "has_index": idx.exists(),
                "size_mb": round(pth.stat().st_size / 1_000_000, 1),
                "loaded": p.name in loaded,
            })
    return out


@app.get("/models")
def list_models():
    return {"models": _list_models()}


class _Merge(BaseModel):
    model_a: str
    model_b: str
    name: str = ""
    alpha: float = 0.5


@app.post("/models/merge")
def models_merge(body: _Merge):
    """Unisce due modelli in una voce nuova (media dei pesi)."""
    for n in (body.model_a, body.model_b):
        if not (_model_dir(n) / "model.pth").exists():
            raise HTTPException(404, f"Modello '{n}' non trovato")
    name = "".join(c for c in (body.name or f"{body.model_a} + {body.model_b}") if c.isalnum() or c in ("-", "_", " ")).strip()
    if not name:
        raise HTTPException(400, "Nome del nuovo modello non valido")
    if (_model_dir(name) / "model.pth").exists():
        raise HTTPException(409, f"Esiste gia' un modello chiamato '{name}'")
    try:
        res = merge_models(MODELS_DIR, body.model_a, body.model_b, name, body.alpha)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Impossibile unire i modelli: {e}")
    _lazy_hub().invalidate(name)
    return res


@app.get("/models/{model_name}/fingerprint")
def model_fingerprint(model_name: str, ref_f0: float | None = None):
    """Impronta vocale: registro, luminosita' e tono consigliato."""
    if not (_model_dir(model_name) / "model.pth").exists():
        raise HTTPException(404, "Modello non trovato")
    try:
        return fingerprint(MODELS_DIR, config.TRAIN_DIR, model_name, ref_f0)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Impossibile analizzare la voce: {e}")


@app.post("/models/upload")
async def upload_model(name: str = Form(...), pth_file: UploadFile = File(...),
                       index_file: UploadFile | None = File(None)):
    """Carica un modello RVC (.pth + .index opzionale, oppure uno .zip che li contiene)."""
    safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", " ")).strip()
    if not safe:
        raise HTTPException(400, "Nome modello non valido")
    model_dir = MODELS_DIR / "rvc" / safe
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = (pth_file.filename or "").lower()
    try:
        if fname.endswith(".zip"):
            tmp = model_dir / "_tmp.zip"
            _save_upload(pth_file, tmp)
            with zipfile.ZipFile(tmp) as z:
                pths = [n for n in z.namelist() if n.lower().endswith(".pth") and not n.endswith("/")]
                idxs = [n for n in z.namelist() if n.lower().endswith(".index") and not n.endswith("/")]
                if not pths:
                    raise HTTPException(400, "Lo zip non contiene nessun file .pth")
                with z.open(pths[0]) as src, open(model_dir / "model.pth", "wb") as dst:
                    shutil.copyfileobj(src, dst)
                if idxs:
                    with z.open(idxs[0]) as src, open(model_dir / "index.index", "wb") as dst:
                        shutil.copyfileobj(src, dst)
            tmp.unlink(missing_ok=True)
        else:
            if not fname.endswith(".pth"):
                raise HTTPException(400, "Serve un file .pth (oppure uno .zip)")
            _save_upload(pth_file, model_dir / "model.pth")
            if index_file is not None and index_file.filename:
                _save_upload(index_file, model_dir / "index.index")
    except zipfile.BadZipFile:
        raise HTTPException(400, "File zip non valido")
    _lazy_hub().invalidate(safe)
    return {"name": safe, "status": "caricato"}


@app.delete("/models/{model_name}")
def delete_model(model_name: str):
    d = _model_dir(model_name)
    if not d.exists():
        raise HTTPException(404, "Modello non trovato")
    shutil.rmtree(d)
    _lazy_hub().invalidate(model_name)
    return {"status": "eliminato"}


class _Meta(BaseModel):
    favorite: bool | None = None
    note: str | None = None
    f0_up_key: int | None = None
    color: str | None = None


@app.put("/models/{model_name}/meta")
def set_model_meta(model_name: str, body: _Meta):
    d = _model_dir(model_name)
    if not (d / "model.pth").exists():
        raise HTTPException(404, "Modello non trovato")
    meta = _read_meta(model_name)
    if body.favorite is not None:
        meta["favorite"] = body.favorite
    if body.note is not None:
        meta["note"] = body.note[:200]
    if body.f0_up_key is not None:
        meta["f0_up_key"] = max(-24, min(24, body.f0_up_key))
    if body.color is not None:
        meta["color"] = body.color if re.fullmatch(r"#[0-9a-fA-F]{6}|", body.color) else ""
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


class _Rename(BaseModel):
    new_name: str


@app.post("/models/{model_name}/rename")
def rename_model(model_name: str, body: _Rename):
    src = _model_dir(model_name)
    new = "".join(c for c in body.new_name if c.isalnum() or c in ("-", "_", " ")).strip()
    if not new:
        raise HTTPException(400, "Nome non valido")
    dst = MODELS_DIR / "rvc" / new
    if not src.exists():
        raise HTTPException(404, "Modello non trovato")
    if dst.exists() and dst.resolve() != src.resolve():
        raise HTTPException(409, "Esiste gia' un modello con questo nome")
    if new != model_name:
        _lazy_hub().invalidate(model_name)
        src.rename(dst)
    return {"name": new}


@app.post("/models/{model_name}/warmup")
def warmup_model(model_name: str):
    """Precarica il modello in background (la UI lo chiama appena l'utente lo seleziona).

    Il ritardo serve: l'app desktop avvia la finestra (WebView2) nello stesso momento in cui
    il warmup caricherebbe torch/CUDA, e il conflitto fa crashare il processo con un
    access violation in msvcp140. Dopo WARMUP_DELAY secondi la finestra e' avviata.
    """
    _require_yue2_stopped()
    if not (_model_dir(model_name) / "model.pth").exists():
        raise HTTPException(404, "Modello non trovato")
    _lazy_hub().warmup_async(model_name, delay=WARMUP_DELAY)
    return {"status": "warmup avviato"}


# -------------------------------------------------------------------------- coda
def _enqueue(song: UploadFile, mode: str, model_name: str | None, reference: UploadFile | None,
             params_raw: dict | None, model_name2: str | None = None, art: dict | None = None) -> dict:
    _require_yue2_stopped()
    if mode not in ("rvc", "seedvc", "karaoke"):
        raise HTTPException(400, "mode deve essere 'rvc', 'seedvc' o 'karaoke'")
    try:
        params = parse_params(params_raw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    original_vocals_only = params.output_mode == "original_vocals"
    if original_vocals_only:
        model_name = None
        model_name2 = None
    if mode == "rvc" and not original_vocals_only:
        if not model_name:
            raise HTTPException(400, "model_name richiesto per mode=rvc")
        if not (_model_dir(model_name) / "model.pth").exists():
            raise HTTPException(404, f"Modello '{model_name}' non trovato")
    if model_name2:
        if mode != "rvc":
            raise HTTPException(400, "Il duetto funziona solo con i modelli RVC")
        if not (_model_dir(model_name2) / "model.pth").exists():
            raise HTTPException(404, f"Modello '{model_name2}' non trovato")
    if mode == "seedvc" and not original_vocals_only and not (reference and reference.filename):
        raise HTTPException(400, "reference audio richiesto per mode=seedvc")
    if params.sections and not original_vocals_only:
        if mode != "rvc":
            raise HTTPException(400, "I cantanti multipli per sezione funzionano solo con i modelli RVC")
        for sec in params.sections:
            m = sec.get("model")
            if m and not (_model_dir(m) / "model.pth").exists():
                raise HTTPException(404, f"Modello '{m}' non trovato (sezione da {sec['start']:.1f}s)")
    if params.voice_source_split and not original_vocals_only:
        if mode != "rvc" or not model_name2:
            raise HTTPException(400, "Il riconoscimento automatico dei cantanti richiede due modelli RVC.")
        if params.sections:
            raise HTTPException(400, "Il riconoscimento automatico dei cantanti non si combina con le sezioni.")
        if not downloads.is_installed("speaker_diarization"):
            raise HTTPException(
                400,
                "Installa 'Riconoscimento automatico voci' dalla scheda Scarica prima di avviare.",
            )
        if not downloads.is_installed("lead_backing_model") or not downloads.is_installed("bs_roformer"):
            raise HTTPException(
                400,
                "Installa UVR BVE e audio-separator dalla scheda Scarica prima di avviare.",
            )

    prefix = uuid.uuid4().hex[:8]
    fname = _safe_filename(song.filename, "canzone")
    song_path = UPLOADS_DIR / f"{prefix}_{fname}"
    _save_upload(song, song_path)
    # un VIDEO puo' fare da sorgente: la pipeline lavora sull'audio estratto (WAV),
    # il nome mostrato resta quello del video e la sua anteprima finisce tra le copertine
    is_video = Path(fname).suffix.lower() in VIDEO_EXTS
    video_poster = None
    video_src = None
    if is_video:
        audio_path = _extract_video_audio(song_path)
        if audio_path is None:
            song_path.unlink(missing_ok=True)
            raise HTTPException(400, "Non riesco a estrarre l'audio da questo video (ffmpeg mancante o formato non letto). "
                                     "Prova con un MP4, oppure ripara l'installazione per avere ffmpeg.")
        video_poster = _video_poster_id(song_path)
        video_src = str(song_path)  # il video originale resta: serve per il video finale in Coda
        song_path = audio_path
    ref_path = None
    if mode == "seedvc":
        ref_path = UPLOADS_DIR / f"{prefix}_ref_{_safe_filename(reference.filename, 'ref')}"
        _save_upload(reference, ref_path)
        if Path(ref_path).suffix.lower() in VIDEO_EXTS:
            ref_audio = _extract_video_audio(ref_path)
            if ref_audio is None:
                raise HTTPException(400, "Non riesco a estrarre l'audio dal video di riferimento.")
            ref_path = ref_audio

    # regole di coda: se una regola scatta, i parametri (o il modello) vengono corretti da soli
    fired_rules = []
    try:
        duration = _duration_of(song_path)
    except Exception:
        duration = 0.0
    raw_params = dict(params_raw or {})
    raw_params, model_name, fired_rules = apply_rules(
        read_rules(STORAGE_DIR), duration, len(manager.list_jobs()), raw_params, model_name)
    if model_name and not (_model_dir(model_name) / "model.pth").exists():
        model_name = None
    if fired_rules:
        try:
            params = parse_params(raw_params)
        except ValueError as e:
            raise HTTPException(400, str(e))


    # effetti Studio: la catena impostata nella scheda Studio viaggia con i
    # parametri e il runner la applica da sola alla voce convertita
    studio_fx = None
    studio_look = ""
    if isinstance(raw_params.get("studio_fx"), dict):
        import studio_fx as _studio_mod
        studio_fx = _studio_mod.validate_fx(raw_params["studio_fx"])
        studio_look = str(raw_params["studio_fx"].get("_look") or raw_params["studio_fx"].get("look") or "")[:40].strip()

    spec = {
        "name": Path(fname).stem, "filename": fname, "mode": mode,
        "model": ("Voci originali" if original_vocals_only else
                  model_name if mode == "rvc" else ("Seed-VC" if mode == "seedvc" else "Strumentale")),
        "model2": model_name2 or None,
        "params": params.to_dict(),
        "duration": duration,
        "_song_path": str(song_path), "_ref_path": str(ref_path) if ref_path else None,
    }
    if studio_fx is not None:
        spec["studio_fx"] = studio_fx
        if studio_look:
            spec["studio_look"] = studio_look
    if is_video:
        spec["video"] = True
        spec["_video_src"] = video_src
        if raw_params.get("make_video"):  # formato MP4: all'uscita, video originale + voce convertita
            spec["_make_video"] = True
    if video_poster:
        art = dict(art or {"title": "", "artist": "", "cover_id": "", "service": ""})
        if not art.get("cover_id"):
            art["cover_id"] = video_poster
            art["service"] = art.get("service") or "video"
    if art:
        spec["art"] = art
    job_id = manager.submit(spec)
    job = manager.get(job_id)
    if studio_fx is not None and studio_fx.get("on"):
        _planned = [label for key, label in (("eq", "Equalizzatore"), ("comp", "Compressore"),
                    ("filt", "Filtro"), ("dist", "Distorsione"), ("robot", "Robot"),
                    ("chorus", "Chorus"), ("echo", "Eco"), ("rev", "Riverbero"))
                    if isinstance(studio_fx.get(key), dict) and studio_fx[key].get("on")]
        if _planned:
            job = manager.annotate(job_id, studio_planned=_planned,
                                   studio_look=studio_look or None) or job
    if fired_rules:
        job = manager.annotate(job_id, rules_applied=fired_rules) or job
    return job


def _duration_of(path) -> float:
    """Durata del brano in secondi (0 se non si riesce a leggerla)."""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.samplerate:
            return round(info.frames / info.samplerate, 2)
    except Exception:
        pass
    try:
        import librosa
        return round(float(librosa.get_duration(path=str(path))), 2)
    except Exception:
        return 0.0


@app.post("/queue")
async def queue_add(
    song: UploadFile = File(...),
    mode: str = Form("rvc"),
    model_name: str | None = Form(None),
    reference: UploadFile | None = Form(None),
    params: str | None = Form(None),   # JSON con i parametri (anche parziali)
    model_name2: str | None = Form(None),   # seconda voce: duetto
    art: str | None = Form(None),           # {"title","artist","cover_id"}: copertina vera (da Spotify ecc.)
):
    try:
        raw = json.loads(params) if params else {}
        if not isinstance(raw, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(400, "params deve essere un oggetto JSON")
    return _enqueue(song, mode, model_name, reference, raw, model_name2, _clean_art(art))


@app.get("/queue")
def queue_list():
    return {"jobs": manager.list_jobs(), "paused": manager.paused}


class _Reorder(BaseModel):
    ids: list[str]


class _Pause(BaseModel):
    paused: bool


class _ConfirmationResponse(BaseModel):
    accepted: bool
    model_name2: str | None = None


@app.post("/queue/reorder")
def queue_reorder(body: _Reorder):
    manager.reorder(body.ids)
    return {"ok": True}


@app.post("/queue/clear")
def queue_clear():
    return {"removed": manager.clear_finished()}


@app.post("/queue/pause")
def queue_pause(body: _Pause):
    manager.set_paused(body.paused)
    return {"paused": manager.paused}


class _EnhanceRequest(BaseModel):
    engine: str = "deepfilternet"


class _RemixRequest(BaseModel):
    remix: dict | None = None


# tipi di Remix: stessa melodia e voce della cover, base riprocessata con
# carattere diverso (filtri, stereo, saturazione sulla sola strumentale)
REMIX_PRESETS = {
    "heavenly": {"mix_preset": "live", "gain_db": -1.0, "width": 1.35, "bass_db": 1.0, "mid_db": -1.0,
                 "air_db": -5.0, "drive": 0.05, "comp": 0.15, "pad_db": -14.0, "sub_db": 0.0,
                 "wash": 0.55, "soften": 0.5, "tempo": 0.98},
    "chill": {"mix_preset": "pop", "gain_db": -1.0, "width": 1.15, "bass_db": 1.5, "mid_db": -1.5,
              "air_db": -3.0, "drive": 0.1, "comp": 0.2, "pad_db": -20.0, "sub_db": 0.0,
              "wash": 0.35, "soften": 0.35, "tempo": 0.99},
    "pop": {"mix_preset": "pop", "gain_db": 1.0, "width": 1.15, "bass_db": 2.0, "mid_db": 0.0,
            "air_db": 2.0, "drive": 0.15, "comp": 0.3, "pad_db": 0.0, "sub_db": 0.0,
            "wash": 0.12, "soften": 0.0, "tempo": 1.0},
    "rock": {"mix_preset": "rock", "gain_db": 1.5, "width": 1.05, "bass_db": 3.0, "mid_db": -1.0,
             "air_db": 1.0, "drive": 0.35, "comp": 0.5, "pad_db": 0.0, "sub_db": -18.0,
             "wash": 0.08, "soften": 0.0, "tempo": 1.0},
    "lofi": {"mix_preset": "lofi", "gain_db": 0.0, "width": 0.85, "bass_db": 2.0, "mid_db": -2.0,
             "air_db": -5.0, "drive": 0.3, "comp": 0.2, "pad_db": -22.0, "sub_db": -12.0,
             "wash": 0.25, "soften": 0.6, "tempo": 0.96},
    "live": {"mix_preset": "live", "gain_db": 0.0, "width": 1.3, "bass_db": 1.0, "mid_db": 0.5,
             "air_db": 0.5, "drive": 0.05, "comp": 0.15, "pad_db": -24.0, "sub_db": 0.0,
             "wash": 0.4, "soften": 0.15, "tempo": 1.0},
    "bright": {"mix_preset": "pop", "gain_db": 2.0, "width": 1.3, "bass_db": 1.5, "mid_db": 2.0,
               "air_db": 4.0, "drive": 0.2, "comp": 0.4, "pad_db": -16.0, "sub_db": 0.0,
               "wash": 0.2, "soften": 0.0, "tempo": 1.02},
}


def _sanitize_remix(raw):
    """Valida le scelte Remix della UI e le completa con i valori del tipo scelto."""
    raw = raw if isinstance(raw, dict) else {}
    kind = str(raw.get("type") or "heavenly")
    if kind not in REMIX_PRESETS:
        kind = "heavenly"
    out = {"type": kind, **REMIX_PRESETS[kind]}
    for key, lo, hi in (("gain_db", -9.0, 9.0), ("width", 0.4, 2.2), ("bass_db", -9.0, 9.0),
                        ("mid_db", -9.0, 9.0), ("air_db", -9.0, 9.0), ("drive", 0.0, 1.0),
                        ("comp", 0.0, 1.0), ("tempo", 0.8, 1.25), ("pad_db", -60.0, 0.0),
                        ("sub_db", -60.0, 0.0), ("wash", 0.0, 1.0), ("soften", 0.0, 1.0)):
        if key in raw:
            try:
                out[key] = max(lo, min(hi, float(raw[key])))
            except (TypeError, ValueError):
                pass
    mp = str(raw.get("mix_preset") or out["mix_preset"])
    out["mix_preset"] = mp if mp in ("none", "pop", "rock", "lofi", "live") else out["mix_preset"]
    return out


@app.post("/queue/{job_id}/enhance")
def queue_enhance(job_id: str, body: _EnhanceRequest = _EnhanceRequest()):
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di migliorare una cover.")
    if yue2_studio.running:
        raise HTTPException(409, "Ferma prima lo studio YuE2 per liberare la GPU.")
    source = manager.get_private(job_id)
    if source is None:
        raise HTTPException(404, "Cover non trovata")
    if source.get("status") != "done":
        raise HTTPException(409, "Puoi migliorare solo una cover completata.")
    if source.get("mode") not in ("rvc", "seedvc") or source.get("music_generation"):
        raise HTTPException(409, "Il miglioramento e' disponibile solo per le cover vocali.")
    params = source.get("params") or (source.get("_spec") or {}).get("params") or {}
    if params.get("output_mode", "cover") != "cover":
        raise HTTPException(409, "Il miglioramento richiede una cover completa con base strumentale.")
    if body.engine != "deepfilternet":
        raise HTTPException(400, "Modello di miglioramento non valido.")
    if not downloads.is_installed(body.engine):
        raise HTTPException(409, "Installa prima DeepFilterNet 3 dalla scheda Scarica > Componenti opzionali.")
    source_spec = source.get("_spec") or {}
    song_path = Path(str(source_spec.get("_song_path") or ""))
    if not song_path.is_file():
        raise HTTPException(404, "La canzone originale non e' piu' disponibile per ricreare la base.")
    if find_output(job_id, "vocals") is None:
        raise HTTPException(404, "La voce convertita non e' piu' disponibile.")
    if any(
        job.get("mode") == "enhance"
        and job.get("enhanced_from") == job_id
        and job.get("status") in ("queued", "running")
        for job in manager.list_jobs()
    ):
        raise HTTPException(409, "Il miglioramento di questa cover e' gia' in coda.")


    spec = {
        "name": f"{source.get('name') or 'Cover'} · Migliorata",
        "mode": "enhance",
        "model": "DeepFilterNet 3",
        "model2": None,
        "enhancer": body.engine,
        "params": params,
        "duration": source.get("duration"),
        "enhanced_from": job_id,
    }
    return manager.get(manager.submit(spec))


@app.post("/queue/{job_id}/refine")
def queue_refine(job_id: str):
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di migliorare una cover.")
    if yue2_studio.running:
        raise HTTPException(409, "Ferma prima lo studio YuE2 per liberare la GPU.")
    source = manager.get_private(job_id)
    if source is None:
        raise HTTPException(404, "Cover non trovata")
    if source.get("status") != "done":
        raise HTTPException(409, "Puoi migliorare solo una cover completata.")
    if source.get("mode") != "rvc" or source.get("music_generation"):
        raise HTTPException(409, "La riduzione degli artefatti e' disponibile solo per le cover RVC.")
    source_spec = source.get("_spec") or {}
    song_path = Path(str(source_spec.get("_song_path") or ""))
    if not song_path.is_file():
        raise HTTPException(404, "La canzone originale non e' piu' disponibile per rifare la conversione.")
    params = source_spec.get("params") or source.get("params") or {}
    if params.get("output_mode", "cover") != "cover":
        raise HTTPException(409, "Il miglioramento richiede una cover completa.")
    if any(
        job.get("mode") == "rvc"
        and job.get("enhanced_from") == job_id
        and job.get("status") in ("queued", "running")
        for job in manager.list_jobs()
    ):
        raise HTTPException(409, "Il miglioramento di questa cover e' gia' in coda.")


    from runner import _artifact_reduction_params

    try:
        refined_params = _artifact_reduction_params(parse_params(params)).to_dict()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    spec = dict(source_spec)
    spec.update({
        "name": f"{source.get('name') or 'Cover'} · Meno artefatti",
        "mode": "rvc",
        "params": refined_params,
        "duration": source.get("duration"),
        "enhanced_from": job_id,
    })
    return manager.get(manager.submit(spec))


@app.post("/queue/{job_id}/remix-backing")
def queue_remix_backing(job_id: str, body: _RemixRequest = _RemixRequest()):
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di fare il Remix.")
    if yue2_studio.running:
        raise HTTPException(409, "Ferma prima lo studio YuE2 per liberare la GPU.")
    source = manager.get_private(job_id)
    if source is None:
        raise HTTPException(404, "Cover non trovata")
    if source.get("status") != "done":
        raise HTTPException(409, "Puoi fare il Remix solo su una cover completata.")
    if source.get("mode") not in ("rvc", "seedvc") or source.get("music_generation"):
        raise HTTPException(409, "Il Remix e' disponibile solo per le cover RVC/Seed-VC.")
    source_spec = source.get("_spec") or {}
    song_path = Path(str(source_spec.get("_song_path") or ""))
    final_path = None
    if not song_path.is_file():
        # canzone caricata gia' rimossa: si riparte dalla cover finita
        # (voce AI gia' dentro, separata di nuovo) invece di fallire
        from runner import find_output
        final_path = find_output(job_id)
    if not song_path.is_file() and final_path is None:
        raise HTTPException(404, "La canzone originale non e' piu' disponibile e manca anche la cover finita da cui ripartire.")
    params = source_spec.get("params") or source.get("params") or {}
    if params.get("output_mode", "cover") != "cover":
        raise HTTPException(409, "Il Remix richiede una cover completa (voce + base).")
    if any(
        job.get("enhanced_from") == job_id
        and job.get("status") in ("queued", "running")
        for job in manager.list_jobs()
    ):
        raise HTTPException(409, "Un miglioramento o un Remix di questa cover e' gia' in coda.")

    remix = _sanitize_remix(body.remix)
    from runner import _remix_backing_params
    try:
        remix_params = _remix_backing_params(parse_params(params), remix).to_dict()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    spec = dict(source_spec)
    spec.update({
        "name": f"{source.get('name') or 'Cover'} · Remix",
        "mode": source.get("mode"),
        "params": remix_params,
        "duration": source.get("duration"),
        "enhanced_from": job_id,
        "_remix": remix,
    })
    if final_path is not None:
        spec["_remix_from_final"] = str(final_path)
    return manager.get(manager.submit(spec))


@app.get("/queue/{job_id}")
def queue_get(job_id: str):
    j = manager.get(job_id)
    if j is None:
        raise HTTPException(404, "Job non trovato")
    return j


@app.get("/queue/{job_id}/details")
def queue_details(job_id: str):
    """Dati di un lavoro che la lista della Coda non porta (stile, testo, spartito, seed...).

    Servono alla pagina di dettaglio che si apre dal titolo; restano fuori dalla lista per non
    appesantire il controllo periodico della Coda."""
    job = manager.get_private(job_id)
    if job is None:
        raise HTTPException(404, "Job non trovato")
    spec = job.get("_spec") or {}
    song = spec.get("_song_options")
    if song:
        return {"kind": "song", **song}
    base = spec.get("_music_options")
    if base:
        return {"kind": "base", **{k: v for k, v in base.items() if k != "seed"}, "seed": base.get("seed")}
    return {"kind": "cover"}


@app.post("/queue/{job_id}/cancel")
def queue_cancel(job_id: str):
    if not manager.cancel(job_id):
        raise HTTPException(409, "Job inesistente o gia' concluso")
    return manager.get(job_id)


@app.post("/queue/{job_id}/confirmation")
def queue_confirmation(job_id: str, body: _ConfirmationResponse):
    job = manager.get_private(job_id)
    if job is None:
        raise HTTPException(404, "Job non trovato")
    if body.accepted:
        if not body.model_name2:
            raise HTTPException(400, "Seleziona la seconda voce prima di continuare.")
        if body.model_name2 == job.get("model"):
            raise HTTPException(400, "La seconda voce deve essere diversa dalla prima.")
        if not (_model_dir(body.model_name2) / "model.pth").exists():
            raise HTTPException(404, f"Modello '{body.model_name2}' non trovato")
    if not manager.respond_confirmation(job_id, body.accepted, body.model_name2):
        raise HTTPException(409, "Il lavoro non attende una conferma.")
    return manager.get(job_id)


@app.post("/queue/{job_id}/retry")
def queue_retry(job_id: str):
    _require_yue2_stopped()
    new_id = manager.retry(job_id)
    if not new_id:
        raise HTTPException(409, "Si possono riprovare solo i job falliti o annullati")
    return manager.get(new_id)


class _Rerun(BaseModel):
    model_name: str | None = None
    model_name2: str | None = None   # "" = toglie il duetto
    params: dict | None = None       # solo le chiavi da cambiare
    preview: bool | None = None


@app.post("/queue/{job_id}/rerun")
def queue_rerun(job_id: str, body: _Rerun):
    """Rimette in coda la stessa canzone con un'altra voce e/o altri parametri (senza ricaricare il file)."""
    _require_yue2_stopped()
    priv = manager.get_private(job_id)
    if not priv or not priv.get("_spec"):
        raise HTTPException(404, "Job non trovato")
    if priv.get("music_generation"):
        raise HTTPException(409, "Per creare una nuova variante musicale, avvia una nuova generazione.")
    spec = dict(priv["_spec"])
    if spec.get("mode") == "enhance":
        if spec.get("enhancer") == "voicefixer":
            spec["enhancer"] = "deepfilternet"
            spec["model"] = "DeepFilterNet 3"
        if spec.get("enhancer") != "deepfilternet":
            raise HTTPException(400, "Modello di miglioramento non valido.")
        if not downloads.is_installed("deepfilternet"):
            raise HTTPException(
                409, "Installa prima DeepFilterNet 3 dalla scheda Scarica > Componenti opzionali."
            )
    song = Path(spec.get("_song_path") or "")
    if not song.exists():
        raise HTTPException(410, "La canzone originale non e' piu' disponibile: caricala di nuovo.")
    merged = dict(spec.get("params") or {})
    merged.update(body.params or {})
    if body.preview is not None:
        merged["preview"] = body.preview
    try:
        spec["params"] = parse_params(merged).to_dict()
    except ValueError as e:
        raise HTTPException(400, str(e))
    if body.model_name and spec.get("mode") == "rvc":
        if not (_model_dir(body.model_name) / "model.pth").exists():
            raise HTTPException(404, f"Modello '{body.model_name}' non trovato")
        spec["model"] = body.model_name
    if body.model_name2 is not None and spec.get("mode") == "rvc":
        if body.model_name2 and not (_model_dir(body.model_name2) / "model.pth").exists():
            raise HTTPException(404, f"Modello '{body.model_name2}' non trovato")
        spec["model2"] = body.model_name2 or None
    return manager.get(manager.submit(spec))


@app.delete("/queue/{job_id}")
def queue_remove(job_id: str):
    if manager.get(job_id) is None:
        raise HTTPException(404, "Job non trovato")
    priv = manager.get_private(job_id) or {}
    spec = priv.get("_spec") or {}
    song = spec.get("_song_path")
    manager.remove(job_id)
    (OUTPUT_DIR / f"{job_id}_withvoice.mp4").unlink(missing_ok=True)  # video finale con la voce: via con il lavoro
    (OUTPUT_DIR / f".{job_id}_withvoice.branded").unlink(missing_ok=True)
    # la canzone non sparisce: va nel cestino e si puo' recuperare per qualche giorno
    if song and Path(song).exists():
        trash.add(Path(song), name=Path(song).name, job_id=job_id)
    return {"ok": True}


# --------------------------------------------------------------- regole di coda
@app.get("/rules")
def rules_list():
    return {"rules": read_rules(STORAGE_DIR)}


class _Rules(BaseModel):
    rules: list


@app.put("/rules")
def rules_save(body: _Rules):
    return {"rules": write_rules(STORAGE_DIR, body.rules)}


# ---------------------------------------------------------------------- cestino
@app.get("/trash")
def trash_list():
    return {"items": trash.list(), "days": trash.days}


@app.post("/trash/{item_id}/restore")
def trash_restore(item_id: str):
    r = trash.restore(item_id)
    if not r.get("ok"):
        raise HTTPException(400, r.get("error") or "Impossibile ripristinare")
    return r


@app.post("/trash/empty")
def trash_empty():
    return {"removed": trash.empty()}


# --------------------------------------------------------- esportazione in blocco
@app.post("/system/export-all")
def system_export_all(kind: str = "cover", folder: str | None = None):
    """Copia tutti i risultati completati in una cartella, con nomi ordinati."""
    if kind not in ("cover", "vocals"):
        raise HTTPException(400, "kind deve essere 'cover' o 'vocals'")
    dest = Path(folder).expanduser() if folder else (Path.home() / "Downloads" / "BlackBone AI - esiti")
    try:
        res = export_all(manager.list_jobs(), OUTPUT_DIR, dest, "final" if kind == "cover" else "vocals")
    except OSError as e:
        raise HTTPException(500, f"Cartella non scrivibile: {e}")
    return res


# --------------------------------------------------------------------- plugin
@app.get("/plugins")
def plugins_list():
    return {"plugins": available_plugins()}


# ---------------------------------------------------------------- stato sistema
@app.get("/system/status")
def system_status():
    st = system_status_info(manager.list_jobs(), {"base": config.BASE_DIR})
    st["queue"] = queue_summary()
    return st


@app.get("/system/stats")
def system_stats():
    """Statistiche complete: sistema, coda, app activity, user activity."""
    import time
    jobs = manager.list_jobs()
    st = system_status_info(jobs, {"base": config.BASE_DIR})
    st["queue"] = queue_summary(jobs)
    # App activity
    running_jobs = [j for j in jobs if j.get("status") == "running"]
    queued_jobs = [j for j in jobs if j.get("status") == "queued"]
    st["app_activity"] = {
        "running_count": len(running_jobs),
        "queued_count": len(queued_jobs),
        "running_jobs": [{"id": j.get("id"), "name": j.get("name"), "model": j.get("model"),
                          "progress": j.get("progress", 0), "started": j.get("started")}
                         for j in running_jobs],
        "queued_jobs": [{"id": j.get("id"), "name": j.get("name"), "model": j.get("model")}
                        for j in queued_jobs[:10]],
    }
    # User activity (from assistant history and recent actions)
    # We track last user message time and last action
    st["user_activity"] = {
        "last_assistant_message": getattr(app.state, "last_assistant_message_time", 0),
        "last_user_message": getattr(app.state, "last_user_message_time", 0),
        "last_rvc_request": getattr(app.state, "last_rvc_request_time", 0),
        "last_upload": getattr(app.state, "last_upload_time", 0),
    }
    st["timestamp"] = time.time()
    return st


def queue_summary(jobs: list | None = None) -> dict:
    """Riepilogo della coda: quante canzoni, quanto tempo, eventuali errori."""
    jobs = jobs if jobs is not None else manager.list_jobs()
    done = [j for j in jobs if j.get("status") == "done"]
    errors = [j for j in jobs if j.get("status") == "error"]
    secs = [(j.get("finished") or 0) - (j.get("started") or 0) for j in done
            if j.get("started") and j.get("finished")]
    return {
        "total": len(jobs), "done": len(done), "errors": len(errors),
        "queued": sum(1 for j in jobs if j.get("status") == "queued"),
        "running": sum(1 for j in jobs if j.get("status") == "running"),
        "cancelled": sum(1 for j in jobs if j.get("status") == "cancelled"),
        "total_s": round(sum(secs)), "avg_s": round(sum(secs) / len(secs)) if secs else None,
        "error_list": [{"name": j.get("name"), "model": j.get("model"), "error": j.get("error")}
                       for j in errors[-10:]],
    }


# ------------------------------------------------- compatibilita' con la UI vecchia
@app.post("/convert")
async def convert_legacy(
    song: UploadFile = File(...), mode: str = Form("rvc"), model_name: str | None = Form(None),
    reference: UploadFile | None = File(None), f0_up_key: int = Form(0),
):
    j = _enqueue(song, mode, model_name, reference, {"f0_up_key": f0_up_key})
    return {"job_id": j["id"], "status_url": f"/status/{j['id']}"}


@app.get("/status/{job_id}")
def status_legacy(job_id: str):
    return queue_get(job_id)


# --------------------------------------------------------------------- download
@app.get("/download/{job_id}")
def download(job_id: str, kind: str = "final", inline: int = 0):
    if kind not in ("final", "vocals", "original") or not re.fullmatch(r"[0-9a-f]{8}", job_id):
        raise HTTPException(404, "File non trovato")
    if kind == "original":  # per il confronto A/B nell'interfaccia
        priv = manager.get_private(job_id)
        raw = (priv or {}).get("_orig_path") or ((priv or {}).get("_spec") or {}).get("_song_path")
        p = Path(raw) if raw else None
        if not p or not p.exists():
            raise HTTPException(404, "Originale non piu' disponibile")
        return FileResponse(str(p), content_disposition_type="inline")
    p = find_output(job_id, kind)
    if p is None:
        raise HTTPException(404, "File non trovato")
    job = manager.get(job_id) or {}
    base = f"{job.get('name', 'cover')} - {job.get('model', 'BlackBone')}" + (f" + {job['model2']}" if job.get("model2") else "")
    if kind == "vocals":
        base += " (voce)"
    base = _safe_filename(base) + p.suffix
    return FileResponse(str(p), filename=base, content_disposition_type="inline" if inline else "attachment")


def _video_codec_is_h264(path: Path, ff_path: str) -> bool:
    """True se il primo stream video e' H.264 (l'unico che browser e OBS leggono ovunque in MP4)."""
    probe = str(Path(ff_path).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
    if not Path(probe).exists():
        probe = shutil.which("ffprobe") or ""
    if not probe:
        return False  # senza ffprobe: prudenza, si ricodifica
    try:
        r = subprocess.run([probe, "-hide_banner", "-loglevel", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
                           capture_output=True, timeout=60,
                           **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
        return r.stdout.decode("utf-8", "replace").strip().lower() == "h264"
    except Exception:  # noqa: BLE001
        return False


def _mux_video_with_voice(video_path: Path, audio_path: Path, out_path: Path) -> bool:
    """MP4 finale: video originale (copiato, niente ricodifica se possibile) +
    audio convertito al suo posto. Se la copia del video non entra in un MP4
    (codec esotici), ricodifica in H.264. True solo se il file e' valido.
    In automatico ci brucia il logo BlackBone in basso a destra."""
    ff = _ffmpeg_bin()
    if not ff or not video_path.exists() or not audio_path.exists():
        return False
    base = [ff, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_path), "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    ok = bool(_run_ffmpeg([*base, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                           "-movflags", "+faststart", str(out_path)], timeout=1800)
              and out_path.exists() and out_path.stat().st_size > 4096
              and _video_codec_is_h264(out_path, ff))
    if not ok:
        out_path.unlink(missing_ok=True)
        ok = bool(_run_ffmpeg([*base, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                               "-pix_fmt", "yuv420p", "-vf", "scale=min(1920\\,iw):-2",
                               "-c:a", "aac", "-b:a", "192k",
                               "-movflags", "+faststart", str(out_path)], timeout=1800)
                  and out_path.exists() and out_path.stat().st_size > 4096)
    if not ok:
        return False
    try:
        import logoburn
        tmp = out_path.with_name(out_path.stem + "_logo.mp4")
        if logoburn.burn_logo(out_path, tmp, ff=ff):
            tmp.replace(out_path)
            out_path.with_name(f".{out_path.stem}.branded").write_text("1", encoding="ascii")
    except Exception:  # noqa: BLE001
        pass
    return True


def _queue_video_file(job_id: str) -> Path | None:
    """Il video finale (voce convertita) di un job nato da un video, se gia' creato."""
    p = OUTPUT_DIR / f"{job_id}_withvoice.mp4"
    return p if p.exists() and p.stat().st_size > 4096 else None


@app.post("/queue/{job_id}/make-video")
def queue_make_video(job_id: str):
    """Crea (una volta sola) il video finale: immagini del sorgente + voce convertita.
    Si scarica e si riusa in Studio e nell'overlay video."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Lavoro non trovato")
    priv = manager.get_private(job_id)
    if not priv:
        raise HTTPException(404, "Lavoro non trovato")
    if not priv.get("video"):
        raise HTTPException(400, "Questo lavoro e' nato da un audio, non da un video: non c'e' nessun video da ricostruire.")
    if priv.get("status") != "done":
        raise HTTPException(400, "Prima finisci la conversione, poi creo il video con la voce.")
    existing = _queue_video_file(job_id)
    if existing:
        marker = OUTPUT_DIR / f".{job_id}_withvoice.branded"
        if not marker.exists():
            try:
                import logoburn
                tmp = OUTPUT_DIR / f"{job_id}_withvoice_logo.mp4"
                if logoburn.burn_logo(existing, tmp, ff=_ffmpeg_bin()):
                    tmp.replace(existing)
                    marker.write_text("1", encoding="ascii")
            except Exception:  # noqa: BLE001
                pass
        return {"ok": True, "name": existing.name, "url": f"/queue/{job_id}/video-file", "exists": True}
    spec = priv.get("_spec") or {}
    video_path = Path(spec.get("_video_src") or "")
    audio_path = find_output(job_id, "final")
    if not video_path.exists():
        raise HTTPException(404, "Il video originale di questo lavoro non e' piu' disponibile su questo disco.")
    if audio_path is None:
        raise HTTPException(404, "La cover convertita non e' piu' disponibile.")
    if not _ffmpeg_bin():
        raise HTTPException(503, "ffmpeg non disponibile: ripara l'installazione per creare il video finale.")
    out_path = OUTPUT_DIR / f"{job_id}_withvoice.mp4"
    if not _mux_video_with_voice(video_path, audio_path, out_path):
        out_path.unlink(missing_ok=True)
        raise HTTPException(500, "ffmpeg non e' riuscito a unire video e voce (formato sorgente non letto?).")
    return {"ok": True, "name": out_path.name, "url": f"/queue/{job_id}/video-file", "exists": False}


@app.get("/queue/{job_id}/video-file")
def queue_video_file(job_id: str, request: Request):
    """Serve il video finale (con Range: l'overlay e il browser lo leggono bene)."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Video non trovato")
    p = _queue_video_file(job_id)
    if p is None:
        raise HTTPException(404, "Video finale non ancora creato: premi «Video con la voce (MP4)».")
    size = p.stat().st_size
    m = re.match(r"bytes=(\d*)-(\d*)", request.headers.get("range", "") or "")
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
        else:
            start = max(0, size - int(m.group(2))); end = size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"})
        length = end - start + 1

        def _gen():
            with open(p, "rb") as fh:
                fh.seek(start)
                left = length
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    left -= len(chunk)
                    yield chunk

        return StreamingResponse(_gen(), status_code=206, media_type="video/mp4", headers={
            "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes",
            "Content-Length": str(length), "Cache-Control": "no-store"})
    job = manager.get(job_id) or {}
    base = _safe_filename(f"{job.get('name', 'cover')} - {job.get('model', 'BlackBone')} (video)") + ".mp4"
    return FileResponse(str(p), media_type="video/mp4", filename=base,
                        headers={"Cache-Control": "no-store", "Accept-Ranges": "bytes"})


def _sub_audio_path(job_id: str) -> Path | None:
    """Audio da trascrivere per i sottotitoli: voce isolata se c'e', altrimenti la cover."""
    return find_output(job_id, "vocals") or find_output(job_id, "final")


_subs_jobs: dict[str, dict] = {}
_subs_jobs_lock = threading.Lock()
_subs_run_lock = threading.Lock()


def _subs_state(job_id: str) -> dict:
    with _subs_jobs_lock:
        return dict(_subs_jobs.get(job_id) or {})


# messaggi di progresso sottotitoli: il backend manda una chiave (subs_*)
# e il testo italiano come riserva; il frontend traduce la chiave con T()
_SUBS_MSG_IT = {
    "subs_searching": "Cerco sottotitoli online…",
    "subs_loading": "Carico il modello Whisper…",
    "subs_reading": "Leggo la voce…",
    "subs_transcribing": "Trascrivo la voce, parola per parola…",
    "subs_preparing": "Preparo i sottotitoli…",
    "subs_found_online": "Sottotitoli trovati online",
    "subs_ready": "Sottotitoli pronti",
}


def _subs_set(job_id: str, state: str, progress: float, message: str = "", error: str = "",
              message_key: str = "", error_key: str = "") -> None:
    with _subs_jobs_lock:
        _subs_jobs[job_id] = {"state": state, "progress": float(progress), "message": message, "error": error,
                             "message_key": message_key, "error_key": error_key}


def _run_subs_job(job_id: str, audio_path, style_in, language_in=None, task_in="transcribe") -> None:
    """Worker sottotitoli: cerca prima sottotitoli online (file affiancato,
    YouTube, OpenSubtitles), poi trascrive con Whisper parola per parola a
    chunk aggiornando il progresso consultabile via endpoint."""
    import subtitles as subs
    import subtitles_online as subs_online
    existing = subs.load_data(job_id)
    style = subs.sanitize_style(style_in) if style_in is not None else (existing["style"] if existing else subs.sanitize_style(None))
    with _subs_run_lock:
        try:
            _subs_set(job_id, "running", 0.02, _SUBS_MSG_IT["subs_searching"], message_key="subs_searching")
            # --- 1) ricerca sottotitoli gia' pronti online/locale ---
            priv = manager.get_private(job_id)
            online = None
            if priv:
                try:
                    online = subs_online.find_online(priv)
                except Exception:  # noqa: BLE001
                    online = None
            if online and online[0]:
                cues, words, label = online
                cues, words = subs._dedupe_cues(cues, words or [])
                data = subs.save_data(job_id, {"cues": cues, "words": words, "style": style, "source": label})
                subs.ass_path(job_id).write_text(
                    subs.build_ass(data["cues"], data["style"], data["words"]), encoding="utf-8")
                _subs_set(job_id, "done", 1.0, f"Sottotitoli trovati online ({label})", message_key="subs_found_online")
                return
            # --- 2) fallback: trascrizione Whisper parola per parola ---
            def _cb(frac, key):
                _subs_set(job_id, "running", frac, _SUBS_MSG_IT.get(key, key), message_key=key)
            cues, words = subs.transcribe(audio_path, progress_cb=_cb, language=language_in, task=task_in)
            data = subs.save_data(job_id, {"cues": cues, "words": words, "style": style, "source": "whisper"})
            subs.ass_path(job_id).write_text(
                subs.build_ass(data["cues"], data["style"], data["words"]), encoding="utf-8")
            _subs_set(job_id, "done", 1.0, "Sottotitoli trascritti con Whisper", message_key="subs_ready")
        except Exception as exc:  # noqa: BLE001
            _subs_set(job_id, "error", 0.0, "", str(exc) or "Trascrizione non riuscita",
                      error_key=str(getattr(exc, "key", "") or ""))


@app.post("/queue/{job_id}/subtitles")
def queue_subtitles_create(job_id: str, payload: dict | None = Body(default=None)):
    """Avvia (in background) la creazione dei sottotitoli: cerca online,
    poi Whisper parola per parola. Body opzionale {style:{...}}.
    - cache pronta con parole -> ritorna subito i dati;
    - altrimenti avvia il worker e ritorna {running:true}: il progresso si
    segue con GET /queue/{id}/subtitles/progress."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Lavoro non trovato")
    priv = manager.get_private(job_id)
    if not priv:
        raise HTTPException(404, "Lavoro non trovato")
    if priv.get("status") != "done":
        raise HTTPException(400, "Prima finisci la conversione, poi creo i sottotitoli.")
    import subtitles as subs
    style_in = (payload or {}).get("style") if isinstance(payload, dict) else None
    language_in = (payload or {}).get("language") if isinstance(payload, dict) else None
    task_in = (payload or {}).get("task") if isinstance(payload, dict) else "transcribe"
    force_in = (payload or {}).get("force") if isinstance(payload, dict) else None
    if force_in:
        p = subs.cues_path(job_id)
        if p.exists():
            p.unlink(missing_ok=True)
        ap = subs.ass_path(job_id)
        if ap.exists():
            ap.unlink(missing_ok=True)
    cached = subs.load_data(job_id)
    if cached is not None and cached.get("words"):
        if style_in is not None:
            cached = subs.apply_style(job_id, style_in) or cached
        elif not subs.ass_path(job_id).exists():
            subs.ass_path(job_id).write_text(
                subs.build_ass(cached["cues"], cached["style"], cached["words"]), encoding="utf-8")
        return {"ok": True, "cached": True, "running": False, "cues": cached["cues"], "words": cached["words"],
                "style": cached["style"], "source": cached.get("source", "whisper"), "count": len(cached["cues"])}
    state = _subs_state(job_id)
    if state.get("state") == "running":
        return {"ok": True, "running": True, "started": False, **state}
    audio = _sub_audio_path(job_id)
    if audio is None:
        raise HTTPException(404, "La voce convertita non e' piu' disponibile per la trascrizione.")
    _subs_set(job_id, "running", 0.02, _SUBS_MSG_IT["subs_loading"], message_key="subs_loading")
    threading.Thread(target=_run_subs_job, args=(job_id, audio, style_in, language_in, task_in), daemon=True).start()
    return {"ok": True, "running": True, "started": True, "state": "running", "progress": 0.02,
            "message": _SUBS_MSG_IT["subs_loading"], "message_key": "subs_loading"}


@app.get("/queue/{job_id}/subtitles/progress")
def queue_subtitles_progress(job_id: str):
    """Stato avanzamento sottotitoli: idle|running|done|error + progress 0..1."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Lavoro non trovato")
    state = _subs_state(job_id)
    if not state:
        return {"ok": True, "state": "idle", "progress": 0.0, "message": "", "error": "", "message_key": "", "error_key": ""}
    return {"ok": True, **state}


@app.get("/queue/{job_id}/subtitles")
def queue_subtitles_get(job_id: str):
    """Cue+parole+stile pronti (cache): 404 se non esistono, 409 se in corso."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Lavoro non trovato")
    if _subs_state(job_id).get("state") == "running":
        raise HTTPException(409, "Sottotitoli in creazione")
    import subtitles as subs
    data = subs.load_data(job_id)
    if data is None:
        raise HTTPException(404, "Sottotitoli non ancora creati per questo lavoro.")
    return {"ok": True, "cached": True, "cues": data["cues"], "words": data["words"],
            "style": data["style"], "source": data.get("source", "whisper"), "count": len(data["cues"])}


@app.post("/queue/{job_id}/subtitles/edit")
def queue_subtitles_edit(job_id: str, payload: dict | None = Body(default=None)):
    """Salva modifiche manuali a cues/parole/stile dei sottotitoli e rigenera
    l'ASS. Invalida il video coi sottotitoli bruciati se esiste (verra'
    ricreato al prossimo download)."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Lavoro non trovato")
    import subtitles as subs
    data = subs.load_data(job_id)
    if data is None:
        raise HTTPException(404, "Sottotitoli non ancora creati per questo lavoro.")
    if not isinstance(payload, dict):
        raise HTTPException(400, "Body JSON richiesto con cues/words/style.")
    cues = payload.get("cues")
    words = payload.get("words")
    style = payload.get("style")
    if cues is not None and not isinstance(cues, list):
        raise HTTPException(400, "cues deve essere una lista.")
    if words is not None and not isinstance(words, list):
        raise HTTPException(400, "words deve essere una lista.")
    if style is not None and not isinstance(style, dict):
        raise HTTPException(400, "style deve essere un oggetto.")
    data = subs.save_data(job_id, {
        "cues": cues if cues is not None else data["cues"],
        "words": words if words is not None else data["words"],
        "style": subs.sanitize_style(style) if style is not None else data["style"],
        "source": data.get("source", "whisper"),
    })
    p = subs.ass_path(job_id)
    p.write_text(subs.build_ass(data["cues"], data["style"], data["words"]), encoding="utf-8")
    out_path = OUTPUT_DIR / f"{job_id}_subtitled.mp4"
    out_path.unlink(missing_ok=True)
    return {"ok": True, "cues": data["cues"], "words": data["words"], "style": data["style"], "count": len(data["cues"])}


@app.get("/queue/{job_id}/video-subtitled")
def queue_video_subtitled(job_id: str):
    """Video finale coi sottotitoli bruciati dentro (ffmpeg/libass + ASS stilato).
    Lo crea una sola volta e lo riusa finche' ASS e video sorgente non cambiano."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id or ""):
        raise HTTPException(404, "Video non trovato")
    video = _queue_video_file(job_id)
    if video is None:
        raise HTTPException(404, "Prima crea il video con la voce, poi aggiungo i sottotitoli.")
    import subtitles as subs
    ass = subs.ass_path(job_id)
    if not ass.exists():
        raise HTTPException(404, "Sottotitoli non ancora creati: attiva prima il pulsante CC nel video.")
    ff = _ffmpeg_bin()
    if not ff:
        raise HTTPException(503, "ffmpeg non disponibile: ripara l'installazione per creare il video coi sottotitoli.")
    out_path = OUTPUT_DIR / f"{job_id}_subtitled.mp4"
    fresh = (out_path.exists() and out_path.stat().st_size > 4096
             and out_path.stat().st_mtime >= ass.stat().st_mtime
             and out_path.stat().st_mtime >= video.stat().st_mtime)
    if not fresh:
        tmp_path = OUTPUT_DIR / f"{job_id}_subtitled_tmp.mp4"
        tmp_path.unlink(missing_ok=True)
        # cwd=OUTPUT_DIR: al filtro subtitles di libass basta il nome file ASS,
        # niente escape di percorsi Windows con backslash e due punti.
        try:
            r = subprocess.run(
                [str(ff), "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(video),
                 "-vf", f"subtitles={ass.name}",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                 "-c:a", "copy", "-movflags", "+faststart", str(tmp_path)],
                capture_output=True, timeout=1800, cwd=str(OUTPUT_DIR),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            ok = r.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 4096
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(500, "ffmpeg non e' riuscito a bruciare i sottotitoli nel video.")
        tmp_path.replace(out_path)
    job = manager.get(job_id) or {}
    base = _safe_filename(f"{job.get('name', 'cover')} - {job.get('model', 'BlackBone')} (sottotitoli)") + ".mp4"
    return FileResponse(str(out_path), media_type="video/mp4", filename=base,
                        headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- assistant (modello 3D che parla)
_ASST_VENDOR = FRONTEND_DIR / "vendor"
_ASST_MODEL = FRONTEND_DIR / "assets" / "BlackBone.vrm"


@app.get("/assistant/settings")
def assistant_settings_get():
    import assistant as asst
    return {"ok": True, "settings": asst.get_settings(), "voices": asst.VOICES}


@app.post("/assistant/settings")
def assistant_settings_post(payload: dict | None = Body(default=None)):
    import assistant as asst
    return {"ok": True, "settings": asst.save_settings(payload or {})}


@app.post("/assistant/chat")
def assistant_chat(payload: dict | None = Body(default=None)):
    import assistant as asst
    p = payload or {}
    context = ""
    file_result = None
    att = p.get("attachment") if isinstance(p.get("attachment"), dict) else None
    stored = str((att or {}).get("stored") or "")
    rvc_mode = asst.wants_rvc_conversion(p.get("messages") or [])
    rvc_voice = str(p.get("voice") or "")
    out_rvc = None
    if att and re.fullmatch(r"[0-9a-f]{16}(\.[a-z0-9]{1,5})?", stored):
        info = asst.probe_media(asst.ATTACH_DIR / stored, str(att.get("name") or stored))
        context = (f"[ATTACHMENT: file '{info['name']}', format {info['format']}, type {info['kind']}, "
                   f"duration {info['duration_s']:.0f}s, size {info['size'] / 1048576:.1f} MB"
                   + (f", video {info['video_codec']} {info['width']}x{info['height']}" if info["has_video"] else "")
                   + (f", audio {info['audio_codec']}" if info["has_audio"] else "")
                   + "] The user attached this file and you can see THIS metadata (not its content). "
                     "Briefly tell them what it is; never claim to hear or see its content beyond these facts.")
        mode = asst.wants_conversion(p.get("messages") or [])
        if mode:
            try:
                file_result = asst.convert_media(stored, mode, str(att.get("name") or ""))
                context += (f" [CONVERSION DONE: it was converted to {file_result['format']} "
                            f"({file_result['size'] / 1048576:.1f} MB, '{file_result['label']}'). "
                            "The download/play card is shown under your reply: tell the user it's ready.]")
            except Exception as e:  # noqa: BLE001
                context += (f" [CONVERSION FAILED: {e}] Apologize honestly, say what went wrong "
                            "and what the user can try instead.]")
        if rvc_mode and att and stored:
            try:
                if not rvc_voice:
                    voices = asst.list_rvc_voices()
                    rvc_only = [v for v in voices if v.startswith("rvc:")]
                    if not rvc_only:
                        raise asst.AssistantError(
                            "Nessun modello vocale RVC disponibile. Scarica una voce nella scheda Voice Models.",
                            "asst_err_rvc")
                    # cerca il nome della voce nel testo dell'utente (match esatto o fuzzy)
                    rvc_names = [v[4:] for v in rvc_only]
                    last_user = ""
                    for m in reversed(p.get("messages") or []):
                        if isinstance(m, dict) and m.get("role") == "user":
                            last_user = str(m.get("content") or "")
                            break
                    rvc_voice = None
                    lu = last_user.lower()
                    exact = [n for n in rvc_names if n.lower() in lu]
                    if exact:
                        rvc_voice = "rvc:" + sorted(exact, key=len, reverse=True)[0]
                    else:
                        import difflib as _difflib
                        words = re.findall(r"[A-Za-z0-9_]+", lu)
                        best = None
                        best_score = 0.0
                        for w in words:
                            for n in rvc_names:
                                score = _difflib.SequenceMatcher(None, w, n.lower()).ratio()
                                if score > best_score and score >= 0.6:
                                    best_score = score
                                    best = n
                        if best:
                            rvc_voice = "rvc:" + best
                    if not rvc_voice:
                        rvc_voice = rvc_only[0]
                rvc_result = asst.rvc_convert(stored, rvc_voice)
                vt = rvc_result.get("voice_type", "rvc")
                vname = rvc_result.get("voice", rvc_voice)
                if vt == "music":
                    context += (f" [RVC_DONE: conversione vocale AI usando il file '{vname}' come riferimento "
                                f"(modello base '{rvc_result['voice']}'). "
                                f"File in elaborazione: {rvc_result['output']}.]")
                else:
                    context += (f" [RVC_DONE: conversione vocale AI avviata con '{vname}'. "
                                f"File in elaborazione: {rvc_result['output']}.]")
                out_rvc = {"voice": rvc_result.get("voice", rvc_voice), "output": rvc_result["output"],
                           "message": rvc_result["message"], "voice_type": vt}
            except Exception as e:  # noqa: BLE001
                context += (f" [RVC_FAILED: {e}] Apologize honestly, say what went wrong "
                            "and what the user can try instead.]")
    if rvc_mode and not (att and stored):
        context += (" [RVC_NEED_FILE: l'utente chiede una conversione vocale AI (cover/RVC) "
                    "ma non ha allegato nessun file audio/video. Digli di allegare prima il file, "
                    "poi chiedi di nuovo.]")
    try:
        r = asst.chat(p.get("messages") or [], str(p.get("lang") or "it"), bool(p.get("idle")),
                      str(p.get("mood") or ""), context)
        chat_ok = True
    except asst.AssistantError as e:
        r = None
        chat_ok = False
        chat_error = str(e)
        chat_error_key = e.key
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        r = None
        chat_ok = False
        chat_error = f"Errore imprevisto: {e}"
        chat_error_key = "asst_err_unavailable"
    out = {"ok": True}
    if chat_ok:
        out.update(r)
    else:
        out["error"] = chat_error
        out["error_key"] = chat_error_key
        out["chat_unavailable"] = True
    if file_result:
        out["file"] = file_result
    if out_rvc:
        out["rvc"] = out_rvc
        import time as _t
        app.state.last_rvc_request_time = _t.time()
    if att and stored:
        import time as _t
        app.state.last_upload_time = _t.time()
    import time as _t
    app.state.last_user_message_time = _t.time()
    if chat_ok and r:
        app.state.last_assistant_message_time = _t.time()
    if not chat_ok and not out_rvc and not file_result:
        return JSONResponse(out, status_code=502)
    return out


@app.get("/assistant/music-files")
def assistant_music_files():
    import assistant as asst
    return {"ok": True, "files": asst.list_music_files()}


@app.post("/assistant/music-select")
def assistant_music_select(payload: dict | None = Body(default=None)):
    import assistant as asst
    p = payload or {}
    src_path = str(p.get("path") or "")
    if not src_path:
        return JSONResponse({"ok": False, "error": "Percorso file mancante.", "error_key": "asst_err_rvc"}, status_code=400)
    try:
        r = asst.select_music_file(src_path)
        return {"ok": True, **r}
    except asst.AssistantError as e:
        return JSONResponse({"ok": False, "error": str(e), "error_key": e.key}, status_code=502)
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        return JSONResponse({"ok": False, "error": f"Errore selezione musica: {e}", "error_key": "asst_err_rvc"}, status_code=502)


@app.post("/assistant/rvc-convert")
def assistant_rvc_convert(payload: dict | None = Body(default=None)):
    import assistant as asst
    p = payload or {}
    stored = str(p.get("stored") or "")
    voice = str(p.get("voice") or "")
    if not re.fullmatch(r"[0-9a-f]{16}(\.[a-z0-9]{1,5})?", stored):
        return JSONResponse({"ok": False, "error": "File allegato non valido.",
                             "error_key": "asst_err_rvc"}, status_code=400)
    try:
        r = asst.rvc_convert(stored, voice)
        return {"ok": True, **r}
    except asst.AssistantError as e:
        return JSONResponse({"ok": False, "error": str(e), "error_key": e.key}, status_code=502)
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        return JSONResponse({"ok": False, "error": f"Errore avvio conversione vocale: {e}",
                             "error_key": "asst_err_rvc"}, status_code=502)


@app.post("/assistant/attach")
def assistant_attach(file: UploadFile = File(...)):
    import assistant as asst
    import uuid as _uuid
    raw_name = (file.filename or "file").strip() or "file"
    ext = Path(raw_name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", ext):
        ext = ""
    stored = f"{_uuid.uuid4().hex[:16]}{ext}"
    dest = asst.ATTACH_DIR / stored
    n = 0
    with open(dest, "wb") as fh:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            n += len(chunk)
            if n > 1_500_000_000:
                fh.close()
                dest.unlink(missing_ok=True)
                return JSONResponse({"ok": False, "error": "File troppo grande (max 1,5 GB).",
                                     "error_key": "asst_err_attach"}, status_code=413)
            fh.write(chunk)
    info = asst.probe_media(dest, raw_name)
    return {"ok": True, "attachment": info}


@app.get("/assistant/files/{name}")
def assistant_files(name: str):
    import assistant as asst
    if not re.fullmatch(r"[0-9a-f]{16}\.(mp3|wav)", name or ""):
        raise HTTPException(404, "File non trovato")
    p = asst.FILES_DIR / name
    if not p.exists():
        raise HTTPException(404, "File non trovato")
    media = "audio/mpeg" if name.endswith(".mp3") else "audio/wav"
    return FileResponse(str(p), media_type=media, headers={"Cache-Control": "no-store"})


@app.post("/assistant/speak")
def assistant_speak(payload: dict | None = Body(default=None)):
    import assistant as asst
    p = payload or {}
    try:
        name = asst.speak(str(p.get("text") or ""), str(p.get("voice") or asst.DEFAULT_VOICE),
                           str(p.get("emotion") or "neutral"), int(p.get("pitch_shift") or 0))
    except asst.AssistantError as e:
        return JSONResponse({"ok": False, "error": str(e), "error_key": e.key}, status_code=502)
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        return JSONResponse({"ok": False, "error": f"Voce non riuscita: {e}",
                             "error_key": "asst_err_voice"}, status_code=502)
    return {"ok": True, "audio": f"/assistant/audio/{name}"}


# --------------------------------------------------------------------------- #
# sample generation: breve campione della voce RVC che legge un testo
# --------------------------------------------------------------------------- #
class VoiceSampleBody(BaseModel):
    text: str = ""
    model: str = ""
    tts_voice: str = "it-IT-IsabellaNeural"
    emotion: str = "neutral"


@app.get("/voice/sample-models")
def voice_sample_models():
    """Lista i modelli RVC installati (cartelle con model.pth)."""
    rvc_dir = MODELS_DIR / "rvc"
    models = []
    if rvc_dir.exists():
        for d in sorted(rvc_dir.iterdir()):
            if d.is_dir() and (d / "model.pth").exists():
                meta = {}
                mp = d / "meta.json"
                if mp.exists():
                    try:
                        meta = json.loads(mp.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                models.append({
                    "name": d.name,
                    "label": meta.get("name") or d.name,
                    "tgt_sr": meta.get("tgt_sr"),
                })
    return {"models": models}


@app.post("/voice/sample")
def voice_sample(body: VoiceSampleBody):
    """Genera un breve campione parlato (TTS) convertito con il modello RVC scelto."""
    import soundfile as sf
    import numpy as np
    import edge_tts
    import asyncio
    import assistant as asst
    from convert import RVCConverter, ConvertParams
    from pipeline.params import parse_params

    text = (body.text or "").strip()
    if not text:
        return JSONResponse({"ok": False, "error": "Scrivi un testo da leggere."}, status_code=400)
    if not body.model:
        return JSONResponse({"ok": False, "error": "Scegli un modello vocale."}, status_code=400)

    model_dir = MODELS_DIR / "rvc" / body.model
    if not (model_dir / "model.pth").exists():
        return JSONResponse({"ok": False, "error": f"Modello '{body.model}' non trovato."}, status_code=404)

    # --- 1) TTS: genera audio parlato con edge-tts ---
    name = uuid.uuid4().hex[:16] + ".mp3"
    tts_path = AUDIO_DIR / name
    try:
        rate_p, pitch_hz, vol_p = asst.PROSODY.get(str(body.emotion or "neutral").lower(), asst.PROSODY["neutral"])
        rate_s = f"{rate_p:+d}%"
        pitch_s = f"{pitch_hz:+d}Hz"
        volume_s = f"{vol_p:+d}%"
        asyncio.run(edge_tts.Communicate(text[:600], body.tts_voice,
                                         rate=rate_s, pitch=pitch_s, volume=volume_s).save(str(tts_path)))
        if not tts_path.exists() or tts_path.stat().st_size < 512:
            raise RuntimeError("edge-tts ha prodotto audio vuoto")
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        return JSONResponse({"ok": False, "error": f"TTS fallito: {e}",
                             "error_key": "sample_tts"}, status_code=502)

    # --- 2) RVC: converti l'audio parlato con il modello scelto ---
    try:
        audio, sr = sf.read(str(tts_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1).astype(np.float32)
        converter = RVCConverter(body.model)
        params = ConvertParams()
        params.f0_up_key = 0
        params.index_rate = 0.4
        params.protect = 0.33
        params.filter_radius = 3
        params.rms_mix_rate = 0.25
        params.vocal_clean = 0.0
        params.vibrato = 0.6
        params.tempo = 1.0
        params.orig_mix = 0.0
        params.breath = 0.0
        params.de_ess = 0.0
        params.expressive = True
        params.auto_tune = 0.0
        params.key_shift = 0
        out = converter.convert(audio, sr, params)
        out_sr = converter.tgt_sr
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        try:
            tts_path.unlink(missing_ok=True)
        except Exception:
            pass
        return JSONResponse({"ok": False, "error": f"Conversione RVC fallita: {e}",
                             "error_key": "sample_rvc"}, status_code=502)

    # --- 3) Salva il campione risultante ---
    samples_dir = STORAGE_DIR / "voice_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    out_name = uuid.uuid4().hex[:16] + ".wav"
    out_path = samples_dir / out_name
    try:
        sf.write(str(out_path), out, out_sr, subtype="PCM_16")
    except Exception as e:  # noqa: BLE001
        try:
            tts_path.unlink(missing_ok=True)
        except Exception:
            pass
        return JSONResponse({"ok": False, "error": f"Salvataggio fallito: {e}",
                             "error_key": "sample_save"}, status_code=502)

    try:
        tts_path.unlink(missing_ok=True)
    except Exception:
        pass
    return {"ok": True, "audio": f"/assistant/files/{out_name}", "name": out_name,
            "model": body.model, "duration_s": round(len(out) / out_sr, 2)}


@app.get("/assistant/files/{name}")
def assistant_file(name: str):
    """Serve i file generati (es. campioni voice sample, interpretazioni)."""
    import assistant as asst
    # voice_samples sono in storage/voice_samples, gli altri in FILES_DIR
    p = STORAGE_DIR / "voice_samples" / name
    if not p.exists():
        p = asst.FILES_DIR / name
    if not p.exists() or not p.is_file():
        raise HTTPException(404, "File non trovato")
    return FileResponse(str(p))


@app.get("/assistant/audio/{name}")
def assistant_audio(name: str):
    import assistant as asst
    if not re.fullmatch(r"[0-9a-f]{16}\.mp3", name or ""):
        raise HTTPException(404, "Audio non trovato")
    p = asst.AUDIO_DIR / name
    if not p.exists():
        raise HTTPException(404, "Audio non trovato")
    return FileResponse(str(p), media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.post("/assistant/transcribe")
def assistant_transcribe(audio: UploadFile = File(...), lang: str = Form("it")):
    import assistant as asst
    import uuid as _uuid
    ext = Path(audio.filename or "").suffix.lower()
    if ext not in (".webm", ".wav", ".mp3", ".ogg", ".m4a", ".opus"):
        ext = ".webm"
    dest = UPLOADS_DIR / f"asst_mic_{_uuid.uuid4().hex[:10]}{ext}"
    try:
        dest.write_bytes(audio.file.read())
        text = asst.transcribe(dest, lang)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"Trascrizione non riuscita: {e}",
                             "error_key": "asst_err_stt"}, status_code=502)
    finally:
        dest.unlink(missing_ok=True)
    return {"ok": True, "text": text}


@app.get("/assistant/model.vrm")
def assistant_model():
    if not _ASST_MODEL.exists():
        raise HTTPException(404, "Modello 3D non trovato")
    return FileResponse(str(_ASST_MODEL), media_type="model/gltf-binary",
                        headers={"Cache-Control": "no-store"})


@app.get("/assistant/vendor/{path:path}")
def assistant_vendor(path: str):
    if not re.fullmatch(
            r"(three\.module\.min\.js|three-vrm\.module\.min\.js|addons/(loaders|utils)/[A-Za-z0-9._-]+\.js)",
            path or ""):
        raise HTTPException(404, "File non trovato")
    p = _ASST_VENDOR / path
    if not p.exists():
        raise HTTPException(404, "File non trovato")
    return FileResponse(str(p), media_type="text/javascript", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- scarica modelli
@app.post("/music/generate")
def music_generate(
    vocal: UploadFile | None = File(None),
    reference: UploadFile | None = File(None),
    bpm: int = Form(120),
    key: str = Form("auto"),
    style: str = Form("auto"),
    preset: str = Form("balanced"),
    description: str = Form(""),
    duration: float = Form(60),
    similarity: int = Form(70),
    match_vocal_duration: bool = Form(True),
    follow_reference_tempo: bool = Form(True),
):
    if not downloads.is_installed("yue2_groove"):
        raise HTTPException(409, "Installa YuE2 Groove da Scarica > Componenti.")
    if not downloads.is_installed("demucs"):
        raise HTTPException(
            409,
            "Installa il componente YuE2 Groove, che include il separatore htdemucs "
            "necessario per ottenere la base senza voci.",
        )
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di generare con YuE2.")
    if not 60 <= bpm <= 200:
        raise HTTPException(400, "Il BPM deve essere compreso tra 60 e 200.")
    if not 15 <= duration <= 240:
        raise HTTPException(400, "La durata deve essere compresa tra 15 e 240 secondi.")
    if not 0 <= similarity <= 100:
        raise HTTPException(400, "La somiglianza deve essere compresa tra 0 e 100.")
    valid_keys = {"auto", *(f"{note} {mode}" for note in NOTE_NAMES for mode in ("major", "minor"))}
    if key not in valid_keys:
        raise HTTPException(400, "Tonalita' non valida.")
    if style not in MUSIC_STYLES:
        raise HTTPException(400, "Stile musicale non valido.")
    if preset not in MUSIC_PRESETS:
        raise HTTPException(400, "Preset musicale non valido.")
    if len(description) > 400:
        raise HTTPException(400, "La descrizione della base non puo' superare 400 caratteri.")

    vocal_path = reference_path = None
    try:
        if vocal:
            vocal_path = _save_music_upload(vocal, "vocal")
        if reference:
            reference_path = _save_music_upload(reference, "reference")
        has_vocal = vocal_path is not None
        spec = {
            "name": (
                f"Voce originale + base musicale · {MUSIC_STYLES[style]}"
                if has_vocal else f"Base musicale · {MUSIC_STYLES[style]}"
            ),
            "filename": "voce-originale-base-musicale.wav" if has_vocal else "base-musicale.wav",
            "mode": "music",
            "model": "YuE2 Groove",
            "model2": None,
            "params": {},
            "duration": duration,
            "music_generation": True,
            "music_style": MUSIC_STYLES[style],
            "music_preset": MUSIC_PRESETS[preset],
            "music_bpm": bpm,
            "_music_vocal_path": str(vocal_path) if vocal_path else None,
            "_music_reference_path": str(reference_path) if reference_path else None,
            "_music_options": {
                "bpm": bpm, "key": key, "style": style, "preset": preset,
                "description": description.strip(), "duration": duration,
                "similarity": similarity, "match_vocal_duration": match_vocal_duration,
                "follow_reference_tempo": follow_reference_tempo,
                "seed": secrets.randbelow(2**31 - 1) + 1,
            },
        }
        job_id = manager.submit(spec)
        return manager.get(job_id)
    except Exception:
        for path in (vocal_path, reference_path):
            if path:
                path.unlink(missing_ok=True)
        raise


class _SongPhase(BaseModel):
    temperature: float | None = Field(None, ge=0, le=5)
    top_p: float | None = Field(None, ge=0.05, le=1)
    top_k: int | None = Field(None, ge=1, le=1000)
    repetition_penalty: float | None = Field(None, ge=1, le=2)
    penalty_window: int | None = Field(None, ge=1, le=100)
    min_tokens: int | None = Field(None, ge=0, le=18000)
    max_tokens: int | None = Field(None, ge=64, le=18000)


class _SongRequest(BaseModel):
    style: str = Field(..., max_length=2000)
    lyrics: str = Field(..., max_length=20000)
    cot: str = "full"
    seed: int = -1
    cfg_scale: float = Field(0, ge=0, le=20)
    abc: str = Field("", max_length=60000)
    title: str = Field("", max_length=80)
    abc_sampling: _SongPhase = Field(default_factory=_SongPhase)
    semantic_sampling: _SongPhase = Field(default_factory=_SongPhase)


def _phase_values(phase: "_SongPhase") -> dict:
    data = phase.model_dump() if hasattr(phase, "model_dump") else phase.dict()   # pydantic v2 / v1
    return {key: value for key, value in data.items() if value is not None}


@app.post("/music/song")
def music_song(req: _SongRequest):
    """Canzone completa con YuE2 Groove: stessa Coda delle basi, parametri scelti dall'interfaccia."""
    if not downloads.is_installed("yue2_groove"):
        raise HTTPException(409, "Installa YuE2 Groove da Scarica > Componenti.")
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di generare con YuE2.")
    style, lyrics, abc = req.style.strip(), req.lyrics.strip(), req.abc.strip()
    if not style:
        raise HTTPException(400, "Scrivi lo stile della canzone.")
    if not lyrics:
        raise HTTPException(400, "Scrivi il testo della canzone.")
    if req.cot not in ("full", "melody", "off"):
        raise HTTPException(400, "Modalita' di piano non valida.")
    if abc and req.cot == "off":
        raise HTTPException(400, "Uno spartito ABC richiede il piano 'full' o 'melody'.")
    for label, phase in (("ABC", req.abc_sampling), ("semantica", req.semantic_sampling)):
        if (phase.min_tokens is not None and phase.max_tokens is not None
                and phase.min_tokens > phase.max_tokens):
            raise HTTPException(400, f"Fase {label}: i token minimi superano i massimi.")
    seed = req.seed if req.seed >= 0 else secrets.randbelow(2**31 - 1) + 1
    sem_max = req.semantic_sampling.max_tokens or 9000
    title = req.title.strip() or "Canzone completa"
    spec = {
        "name": f"{title} · YuE2 Groove",
        "filename": "canzone-yue2.flac",
        "mode": "music",
        "model": "YuE2 Groove",
        "model2": None,
        "params": {},
        "duration": round(sem_max / 25),
        "music_generation": True,
        "music_song": True,
        "music_style": style[:60],
        "music_preset": {"full": "piano completo", "melody": "solo melodia", "off": "senza piano"}[req.cot],
        "_song_options": {
            "style": style, "lyrics": lyrics, "cot": req.cot, "seed": seed,
            "cfg_scale": req.cfg_scale, "abc": abc,
            "abc_sampling": _phase_values(req.abc_sampling),
            "semantic_sampling": _phase_values(req.semantic_sampling),
        },
    }
    return manager.get(manager.submit(spec))


class _PlanRequest(BaseModel):
    style: str = Field(..., max_length=2000)
    lyrics: str = Field(..., max_length=20000)
    cot: str = "full"
    seed: int = -1
    cfg_scale: float = Field(0, ge=0, le=20)
    abc_sampling: _SongPhase = Field(default_factory=_SongPhase)


def _plan_public(plan: dict) -> dict:
    return {key: value for key, value in plan.items() if not key.startswith("_")}


def _run_plan(plan_id: str, opts: dict) -> None:
    plan = _plans[plan_id]

    def on_progress(fraction: float, desc: str) -> None:
        plan["percent"] = round(max(0.0, min(1.0, fraction)) * 100, 1)
        if desc:
            plan["message"] = f"YuE2 Groove · {desc}"

    try:
        _prepare_yue2()
        plan["message"] = "Avvio di YuE2 Groove"
        abc = yue2_studio.plan(
            style=opts["style"], lyrics=opts["lyrics"], seed=opts["seed"], job_id=plan_id,
            cancel_event=plan["_cancel"], progress_cb=on_progress,
            params={"cot": opts["cot"], "cfg_scale": opts["cfg_scale"], "abc_sampling": opts["abc_sampling"]},
        )
        plan.update(status="done", percent=100.0, message="Spartito pronto", abc=abc)
    except InterruptedError:
        plan.update(status="cancelled", message="Annullato")
    except Exception as exc:  # noqa: BLE001 - l'errore va mostrato nella sezione, non nel log
        if plan["_cancel"].is_set():
            plan.update(status="cancelled", message="Annullato")
        else:
            plan.update(status="error", message="Errore", error=str(exc)[-1200:])
    finally:
        _release_yue2_if_idle()


@app.post("/music/plan")
def music_plan(req: _PlanRequest):
    """Crea solo lo spartito ABC (il "piano" di YuE2) da stile e testo, senza generare l'audio."""
    if not downloads.is_installed("yue2_groove"):
        raise HTTPException(409, "Installa YuE2 Groove da Scarica > Componenti.")
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di usare YuE2.")
    style, lyrics = req.style.strip(), req.lyrics.strip()
    if not style:
        raise HTTPException(400, "Scrivi lo stile della canzone.")
    if not lyrics:
        raise HTTPException(400, "Scrivi il testo della canzone.")
    if req.cot not in ("full", "melody"):
        raise HTTPException(400, "Per creare lo spartito il piano deve essere Completo o Solo melodia.")
    phase = _phase_values(req.abc_sampling)
    if (phase.get("min_tokens") is not None and phase.get("max_tokens") is not None
            and phase["min_tokens"] > phase["max_tokens"]):
        raise HTTPException(400, "I token minimi della fase ABC superano i massimi.")
    with _plans_lock:
        if any(p["status"] == "running" for p in _plans.values()):
            raise HTTPException(409, "C'e' gia' uno spartito in creazione: attendi che finisca.")
        plan_id = uuid.uuid4().hex[:8]
        _plans[plan_id] = {
            "id": plan_id, "status": "running", "percent": 0.0, "message": "In attesa di YuE2",
            "abc": "", "error": None, "created": time.time(), "_cancel": threading.Event(),
        }
        for old_id in sorted(_plans, key=lambda k: _plans[k]["created"])[:-8]:   # tiene gli ultimi 8
            if _plans[old_id]["status"] != "running":
                _plans.pop(old_id, None)
    seed = req.seed if req.seed >= 0 else secrets.randbelow(2**31 - 1) + 1
    opts = {"style": style, "lyrics": lyrics, "cot": req.cot, "seed": seed,
            "cfg_scale": req.cfg_scale, "abc_sampling": phase}
    threading.Thread(target=_run_plan, args=(plan_id, opts), daemon=True, name=f"yue2-plan-{plan_id}").start()
    return _plan_public(_plans[plan_id])


@app.get("/music/plan/{plan_id}")
def music_plan_state(plan_id: str):
    if not re.fullmatch(r"[0-9a-f]{8}", plan_id) or plan_id not in _plans:
        raise HTTPException(404, "Spartito non trovato.")
    return _plan_public(_plans[plan_id])


@app.post("/music/plan/{plan_id}/cancel")
def music_plan_cancel(plan_id: str):
    plan = _plans.get(plan_id) if re.fullmatch(r"[0-9a-f]{8}", plan_id) else None
    if not plan:
        raise HTTPException(404, "Spartito non trovato.")
    if plan["status"] != "running":
        raise HTTPException(409, "La creazione dello spartito non e' piu' attiva.")
    plan["_cancel"].set()
    plan["message"] = "Annullamento..."
    return {"ok": True}


@app.post("/yue2/start")
def yue2_start(request: Request):
    if not request.client or not is_loopback(request.client.host):
        raise HTTPException(403, "Lo studio YuE2 incorporato e' disponibile solo sul PC.")
    if not downloads.is_installed("yue2_groove"):
        raise HTTPException(409, "Installa YuE2 Groove da Scarica > Componenti prima di avviare lo studio.")
    if not yue2_studio.running:
        if trainer.running:
            raise HTTPException(409, "Attendi la fine dell'allenamento prima di avviare YuE2.")
        if any(job.get("status") in ("queued", "running") for job in manager.list_jobs()):
            raise HTTPException(409, "Attendi il completamento dei lavori in coda prima di avviare YuE2.")
        try:
            _prepare_yue2()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
    global _yue2_manual
    try:
        url = yue2_studio.start()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    _yue2_manual = True
    return {"url": url}


@app.post("/yue2/stop")
def yue2_stop(request: Request):
    if not request.client or not is_loopback(request.client.host):
        raise HTTPException(403, "Lo studio YuE2 incorporato e' disponibile solo sul PC.")
    global _yue2_manual
    _yue2_manual = False
    yue2_studio.stop()
    return {"ok": True}


@app.get("/music/generate/{job_id}")
def music_generation_state(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{8}", job_id):
        raise HTTPException(404, "Generazione non trovata.")
    job = manager.get(job_id)
    if not job or not job.get("music_generation"):
        raise HTTPException(404, "Generazione non trovata.")
    return job


@app.post("/music/generate/{job_id}/cancel")
def music_generation_cancel(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{8}", job_id):
        raise HTTPException(404, "Generazione non trovata.")
    job = manager.get(job_id)
    if not job or not job.get("music_generation"):
        raise HTTPException(404, "Generazione non trovata.")
    if not manager.cancel(job_id):
        raise HTTPException(409, "La generazione non e' piu' attiva.")
    return {"ok": True}


@app.get("/music/generate/{job_id}/download")
def music_generation_download(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{8}", job_id):
        raise HTTPException(404, "File non trovato.")
    job = manager.get(job_id)
    if not job or not job.get("music_generation"):
        raise HTTPException(404, "File non trovato.")
    path = find_output(job_id)
    if not path:
        raise HTTPException(404, "File non trovato.")
    kind = "canzone" if job.get("music_song") else "base"
    ext = path.suffix.lstrip(".").lower() or "wav"
    return FileResponse(
        str(path), filename=f"BlackBone-{kind}-{job_id}.{ext}",
        media_type="audio/flac" if ext == "flac" else "audio/wav",
    )


# ---------------------------------------------------------------- scarica modelli
@app.get("/downloads")
def downloads_state():
    return {"items": downloads.catalog(), "jobs": downloads.list_jobs()}


class _DlStart(BaseModel):
    key: str


class _DlVoice(BaseModel):
    url: str
    name: str
    index_url: str = ""
    file_type: str = "auto"


@app.post("/downloads/start")
def downloads_start(body: _DlStart):
    try:
        return downloads.start(body.key)
    except KeyError:
        raise HTTPException(404, "Elemento sconosciuto")


@app.delete("/downloads/{key}")
def downloads_remove(key: str):
    if any(job.get("status") in ("queued", "running") for job in manager.list_jobs()):
        raise HTTPException(409, "Attendi la fine dei lavori in coda prima di rimuovere un componente.")
    if trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento prima di rimuovere un componente.")
    if key == "yue2_groove" and yue2_studio.running:
        raise HTTPException(409, "Ferma prima lo studio YuE2.")
    try:
        return downloads.remove(key)
    except KeyError:
        raise HTTPException(404, "Elemento sconosciuto o non rimovibile")
    except DownloadBusyError as e:
        raise HTTPException(409, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))


@app.post("/downloads/voice")
def downloads_voice(body: _DlVoice):
    try:
        return downloads.start_voice(body.url, body.name, body.index_url, body.file_type)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/downloads/search")
def downloads_search(q: str = "", sort: str = "downloads"):
    try:
        return {"results": downloads.hf_search(q, sort)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Non riesco a raggiungere Hugging Face ({e}). Controlla la connessione a Internet.")


@app.get("/downloads/voice-models/search")
def downloads_voice_models_search(q: str = "", page: int = 1):
    try:
        return downloads.voice_models_search(q, page=page)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Non riesco a raggiungere Voice Models ({e}). Controlla la connessione a Internet.")


@app.get("/downloads/files")
def downloads_files(repo: str):
    try:
        return downloads.hf_files(repo)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Non riesco a raggiungere Hugging Face ({e}).")


class _DlHf(BaseModel):
    repo: str
    name: str = ""
    file: str = ""
    index: str = ""


@app.post("/downloads/hf")
def downloads_hf(body: _DlHf):
    try:
        return downloads.start_hf_voice(body.repo, body.name, body.file, body.index)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Non riesco a raggiungere Hugging Face ({e}).")


@app.post("/downloads/{job_id}/cancel")
def downloads_cancel(job_id: str):
    if not downloads.cancel(job_id):
        raise HTTPException(409, "Download inesistente o gia' concluso")
    return {"ok": True}


# ------------------------------------------------------------------ allenamento
_AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


@app.get("/training")
def training_state(tail: int = 120):
    st = trainer.get_state()
    name = st.get("name")
    return {"state": st, "log": trainer.read_log(name, min(max(tail, 1), 500)) if name else [],
            "experiments": trainer.experiments(),
            "ready": {"code": downloads.is_installed("rvc_code"),
                      **{sr: downloads.is_installed(f"pre_G{sr}") and downloads.is_installed(f"pre_D{sr}") for sr in ("32k", "40k", "48k")}}}


@app.get("/training/dataset-info")
def training_dataset_info(name: str):
    """Quanto audio c'e' nel dataset e se basta per un buon allenamento."""
    if not _NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome esperimento non valido")
    return trainer.dataset_info(name)


@app.get("/training/estimate")
def training_estimate(name: str, epochs: int = 200):
    """Stima del tempo di allenamento (GPU + dati + epoche)."""
    if not _NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome esperimento non valido")
    return trainer.estimate(name, max(1, min(5000, int(epochs))))


@app.get("/training/curve")
def training_curve(name: str):
    """Curva della perdita (una coppia per epoca)."""
    if not _NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome esperimento non valido")
    return {"points": trainer.loss_curve(name)}


def _extract_audio_zip(fobj, dest: Path, max_total: int = 3_000_000_000) -> int:
    """Estrae solo i file audio da uno zip (nomi appiattiti: niente percorsi, niente zip-slip)."""
    n = total = 0
    with zipfile.ZipFile(fobj) as z:
        for info in z.infolist():
            if info.is_dir() or Path(info.filename).suffix.lower() not in _AUDIO_EXT:
                continue
            total += info.file_size
            if total > max_total:
                raise HTTPException(400, "Lo zip e' troppo grande.")
            out = dest / f"{uuid.uuid4().hex[:8]}_{_safe_filename(Path(info.filename).stem)[:60]}{Path(info.filename).suffix.lower()}"
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


@app.post("/training/dataset")
async def training_dataset(name: str = Form(...), files: list[UploadFile] = File(...)):
    try:
        TrainConfig.parse({"name": name})
    except ValueError as e:
        raise HTTPException(400, str(e))
    if trainer.running and trainer.state.get("name") == name:
        raise HTTPException(409, "Questo esperimento e' in allenamento.")
    d = trainer.dataset_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext == ".zip":
            saved += _extract_audio_zip(f.file, d)
            continue
        if ext not in _AUDIO_EXT:
            continue
        dest = d / (f"{uuid.uuid4().hex[:8]}_" + _safe_filename(Path(f.filename).stem)[:60] + ext)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved += 1
    if not saved:
        raise HTTPException(400, "Nessun file audio valido (wav, mp3, flac, ogg, m4a).")
    return {"saved": saved, "experiments": trainer.experiments()}


@app.delete("/training/dataset/{name}")
def training_dataset_clear(name: str):
    if trainer.running and trainer.state.get("name") == name:
        raise HTTPException(409, "Questo esperimento e' in allenamento.")
    try:
        TrainConfig.parse({"name": name})
    except ValueError as e:
        raise HTTPException(400, str(e))
    shutil.rmtree(trainer.dataset_dir(name), ignore_errors=True)
    return {"experiments": trainer.experiments()}


@app.post("/training/start")
def training_start(body: dict):
    _require_yue2_stopped()
    try:
        cfg = TrainConfig.parse(body)
        trainer.start(cfg)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return trainer.get_state()


@app.post("/training/stop")
def training_stop():
    if not trainer.stop():
        raise HTTPException(409, "Nessun allenamento in corso.")
    return {"ok": True}


@app.delete("/training/{name}")
def training_delete(name: str):
    try:
        trainer.delete_experiment(name)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(409, str(e))
    return {"experiments": trainer.experiments()}


# ------------------------------------------------------------ allenamento separazione sorgente
_SEP_NAME_RE = re.compile(r"^[\w\- ]{1,64}$")


def _sep_exp_dir(name: str) -> Path:
    return config.SEP_TRAIN_DIR / name


def _sep_split_dir(name: str, split: str) -> Path:
    return _sep_exp_dir(name) / split


@app.post("/sep-training/dataset")
async def sep_training_dataset(
    name: str = Form(...),
    split: str = Form("train"),
    mix: list[UploadFile] = File(default=[]),
    vocals: list[UploadFile] = File(default=[]),
    instrumental: list[UploadFile] = File(default=[]),
):
    if not _SEP_NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome esperimento non valido")
    if split not in ("train", "val"):
        raise HTTPException(400, "Split deve essere 'train' o 'val'")
    if sep_trainer is not None and sep_trainer.running and sep_trainer.cfg.run_name == name:
        raise HTTPException(409, "Questo esperimento e' in allenamento.")

    base = _sep_split_dir(name, split)
    for sub in ("mix", "vocals", "instrumental"):
        (base / sub).mkdir(parents=True, exist_ok=True)

    saved = {"mix": 0, "vocals": 0, "instrumental": 0}
    for role, files in (("mix", mix), ("vocals", vocals), ("instrumental", instrumental)):
        for f in files:
            ext = Path(f.filename or "").suffix.lower()
            if ext not in _AUDIO_EXT:
                continue
            dest = base / role / (f"{uuid.uuid4().hex[:8]}_" + _safe_filename(Path(f.filename).stem)[:60] + ext)
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)
            saved[role] += 1

    total = sum(saved.values())
    if total == 0:
        raise HTTPException(400, "Nessun file audio valido (wav, mp3, flac, ogg, m4a).")
    return {"saved": saved, "experiments": sep_training_experiments()}


@app.get("/sep-training/dataset-info")
def sep_training_dataset_info(name: str):
    if not _SEP_NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome esperimento non valido")
    exp = _sep_exp_dir(name)
    out = {}
    for split in ("train", "val"):
        split_out = {}
        for role in ("mix", "vocals", "instrumental"):
            d = exp / split / role
            files = [f for f in d.iterdir()] if d.exists() else []
            total_s = 0.0
            for f in files:
                if f.is_file() and f.suffix.lower() in _AUDIO_EXT:
                    try:
                        import soundfile as sf
                        total_s += sf.info(str(f)).frames / sf.info(str(f)).samplerate
                    except Exception:
                        pass
            split_out[role] = {"files": len([f for f in files if f.is_file()]), "seconds": round(total_s, 1)}
        out[split] = split_out
    return {"name": name, "splits": out}


@app.post("/sep-training/start")
def sep_training_start(body: dict):
    global sep_trainer
    if trainer is not None and trainer.running:
        raise HTTPException(409, "Attendi la fine dell'allenamento RVC prima di allenare la separazione.")
    if sep_trainer is not None and sep_trainer.running:
        raise HTTPException(409, "C'e' gia' un allenamento di separazione in corso.")

    try:
        cfg = SepTrainConfig(**{k: v for k, v in body.items() if k in SepTrainConfig.__dataclass_fields__})
    except (TypeError, ValueError) as e:
        raise HTTPException(400, str(e))

    name = str(body.get("run_name", "sep_run_1")).strip()
    if not _SEP_NAME_RE.match(name):
        raise HTTPException(400, "Nome run non valido: lettere, numeri, spazi, - e _.")
    cfg.run_name = name
    cfg.dataset_root = str(_sep_exp_dir(name))

    exp = _sep_exp_dir(name)
    train_mix = exp / "train" / "mix"
    val_mix = exp / "val" / "mix"
    if not train_mix.exists() or not any(f.is_file() for f in train_mix.iterdir()):
        raise HTTPException(400, "Manca il dataset di train (cartella train/mix con file audio).")

    sep_trainer = SepTrainer(cfg)
    train_loader, val_loader = build_loaders(cfg, target_stem_idx=cfg.target_stem)

    def _run():
        try:
            sep_trainer.fit(train_loader, val_loader)
        except Exception as exc:
            sep_trainer.status = "error"
            print(f"[sep-training] errore: {exc}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return sep_trainer.get_state()


@app.post("/sep-training/stop")
def sep_training_stop():
    if sep_trainer is None or not sep_trainer.running:
        raise HTTPException(409, "Nessun allenamento di separazione in corso.")
    sep_trainer.stop()
    return {"ok": True}


@app.get("/sep-training/state")
def sep_training_state():
    if sep_trainer is None:
        return {"status": "idle", "name": None, "epoch": 0, "epochs": 0,
                "train_loss": 0.0, "val_loss": 0.0, "best_val": 0.0}
    return sep_trainer.get_state()


@app.get("/sep-training/curve")
def sep_training_curve(name: str):
    if not _SEP_NAME_RE.match(name or ""):
        raise HTTPException(400, "Nome esperimento non valido")
    log_path = _sep_exp_dir(name) / "runs" / name / "log.csv"
    points = []
    if log_path.exists():
        import csv
        with open(log_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                points.append({"epoch": int(row["epoch"]),
                               "train_loss": float(row["train_loss"]),
                               "val_loss": float(row["val_loss"])})
    return {"points": points}


@app.get("/sep-training/experiments")
def sep_training_experiments():
    out = []
    if not config.SEP_TRAIN_DIR.exists():
        return out
    for d in sorted(config.SEP_TRAIN_DIR.iterdir()):
        if not d.is_dir() or not _SEP_NAME_RE.match(d.name):
            continue
        train_dir = d / "train" / "mix"
        val_dir = d / "val" / "mix"
        train_files = len([f for f in train_dir.iterdir()]) if train_dir.exists() else 0
        val_files = len([f for f in val_dir.iterdir()]) if val_dir.exists() else 0
        runs_dir = d / "runs" / d.name / "checkpoints"
        ckpts = sorted([p.name for p in runs_dir.glob("*.pt")]) if runs_dir.exists() else []
        out.append({
            "name": d.name,
            "train_files": train_files,
            "val_files": val_files,
            "checkpoints": ckpts,
            "best": "best.pt" in ckpts,
        })
    return out


@app.delete("/sep-training/{name}")
def sep_training_delete(name: str):
    if sep_trainer is not None and sep_trainer.running and sep_trainer.cfg.run_name == name:
        raise HTTPException(409, "Questo esperimento e' in allenamento: fermalo prima.")
    try:
        shutil.rmtree(_sep_exp_dir(name), ignore_errors=True)
    except OSError as e:
        raise HTTPException(409, str(e))
    return {"experiments": sep_training_experiments()}


@app.get("/sep-training/models")
def sep_training_models():
    """Elenca i modelli di fine-tuning disponibili in models/separation/."""
    sep_dir = config.MODELS_DIR / "separation"
    out = []
    if sep_dir.exists():
        for p in sorted(sep_dir.glob("*.pt")):
            out.append({"key": f"ft_{p.stem}", "label": f"Fine-Tuning: {p.stem}", "path": str(p)})
    return {"models": out}


# ------------------------------------------------------------ preset dell'utente
_PRESETS_FILE = STORAGE_DIR / "presets.json"


def _read_presets() -> dict:
    try:
        d = json.loads(_PRESETS_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


class _Preset(BaseModel):
    name: str
    values: dict


@app.get("/presets")
def presets_list():
    return {"presets": _read_presets()}


@app.put("/presets")
def presets_save(body: _Preset):
    name = body.name.strip()[:40]
    if not name:
        raise HTTPException(400, "Nome preset vuoto")
    try:
        clean = parse_params(body.values).to_dict()
    except ValueError as e:
        raise HTTPException(400, str(e))
    keep = {k: v for k, v in clean.items() if k in body.values}  # solo quello che l'utente ha impostato
    data = _read_presets()
    if len(data) >= 50 and name not in data:
        raise HTTPException(400, "Troppi preset (max 50)")
    data[name] = keep
    _PRESETS_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {"presets": data}


@app.delete("/presets/{name}")
def presets_delete(name: str):
    data = _read_presets()
    if name not in data:
        raise HTTPException(404, "Preset non trovato")
    data.pop(name)
    _PRESETS_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {"presets": data}


# ---------------------------------------------------------------------- statistiche
def _dir_mb(path: Path) -> float:
    total = 0
    try:
        for f in path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except OSError:
        pass
    return round(total / 1_000_000, 1)


@app.get("/stats")
def stats():
    import time
    jobs = manager.list_jobs()
    done = [j for j in jobs if j["status"] == "done"]
    secs = [(j["finished"] - j["started"]) for j in done if j.get("started") and j.get("finished")]
    by_model: dict[str, int] = {}
    for j in done:
        by_model[j.get("model", "?")] = by_model.get(j.get("model", "?"), 0) + 1
    day = 86400
    today0 = int(time.time() // day) * day
    per_day = [0] * 14
    for j in done:
        k = 13 - int((today0 - (int(j["finished"] // day) * day)) // day) if j.get("finished") else None
        if k is not None and 0 <= k < 14:
            per_day[k] += 1
    free = shutil.disk_usage(str(STORAGE_DIR)).free
    return {
        "total": len(jobs), "done": len(done),
        "errors": sum(1 for j in jobs if j["status"] == "error"),
        "cancelled": sum(1 for j in jobs if j["status"] == "cancelled"),
        "avg_s": round(sum(secs) / len(secs)) if secs else None,
        "total_s": round(sum(secs)),
        "by_model": sorted(by_model.items(), key=lambda kv: -kv[1])[:8],
        "per_day": per_day,
        "outputs_mb": _dir_mb(OUTPUT_DIR), "uploads_mb": _dir_mb(UPLOADS_DIR),
        "cache_mb": _dir_mb(config.CACHE_DIR), "disk_free_gb": round(free / 1e9, 1),
    }


# ------------------------------------------------------------------------ sistema
@app.post("/system/open-output")
def open_output(job_id: str | None = None):
    """Apre la cartella dei risultati in Esplora risorse (solo Windows)."""
    if os.name != "nt":
        raise HTTPException(501, "Disponibile solo su Windows")
    target = find_output(job_id) if job_id and re.fullmatch(r"[0-9a-f]{8}", job_id) else None
    if target:
        subprocess.Popen(["explorer", "/select,", str(target)])
    else:
        os.startfile(str(OUTPUT_DIR))  # noqa
    return {"ok": True}


@app.post("/queue/{job_id}/save-to-downloads")
def save_to_downloads(job_id: str, kind: str = "final"):
    """Copia il risultato nella cartella Download dell'utente (con un nome leggibile, senza sovrascrivere)."""
    if kind not in ("final", "vocals") or not re.fullmatch(r"[0-9a-f]{8}", job_id):
        raise HTTPException(404, "File non trovato")
    p = find_output(job_id, kind)
    if p is None:
        raise HTTPException(404, "File non trovato")
    job = manager.get(job_id) or {}
    base = f"{job.get('name', 'cover')} - {job.get('model', 'BlackBone')}" + (f" + {job['model2']}" if job.get("model2") else "") + (" (voce)" if kind == "vocals" else "")
    if (job.get("params") or {}).get("preview"):
        base += " (anteprima)"
    stem = _safe_filename(base)
    dest_dir = Path.home() / "Downloads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / (stem + p.suffix)
    n = 2
    while dest.exists():
        dest = dest_dir / f"{stem} ({n}){p.suffix}"
        n += 1
    shutil.copy2(p, dest)
    return {"path": str(dest), "name": dest.name}


@app.post("/assistant/save-to-downloads")
def assistant_save_to_downloads(payload: dict | None = Body(default=None)):
    """Copia un file convertito dall'assistente nella cartella Download dell'utente."""
    import assistant as asst
    p = payload or {}
    filename = str(p.get("filename") or "")
    if not re.fullmatch(r"[0-9a-f]{16}\.(wav|mp3|flac|ogg)", filename):
        return JSONResponse({"ok": False, "error": "Nome file non valido.", "error_key": "asst_err_rvc"}, status_code=400)
    src = asst.FILES_DIR / filename
    if not src.exists():
        return JSONResponse({"ok": False, "error": "File non trovato.", "error_key": "asst_err_rvc"}, status_code=404)
    # nome leggibile
    voice = str(p.get("voice") or "voice")
    base = f"cover_{voice}_{src.stem}"
    stem = _safe_filename(base)
    dest_dir = Path.home() / "Downloads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / (stem + src.suffix)
    n = 2
    while dest.exists():
        dest = dest_dir / f"{stem} ({n}){src.suffix}"
        n += 1
    shutil.copy2(src, dest)
    return {"ok": True, "path": str(dest), "name": dest.name}


@app.post("/assistant/vocal-interpretations")
def assistant_vocal_interpretations(payload: dict | None = Body(default=None)):
    """
    Genera interpretazioni espressive diverse da una traccia vocale esistente.
    Non serve registrare: prende il file vocale (già separato o allegato) e ne
    crea varianti con stili diversi (melancholic, aggressive, intimate, energetic, storyteller).
    """
    import assistant as asst
    from pipeline.dsp import generate_interpretations
    p = payload or {}
    stored = str(p.get("stored") or "")
    voice_file = str(p.get("voice_file") or "")  # path assoluto opzionale
    styles = p.get("styles") or ["melancholic", "aggressive", "intimate", "energetic"]
    n_per_style = int(p.get("n_per_style") or 1)
    seed = int(p.get("seed") or 42)

    # Risolve il file sorgente
    src_path = None
    if voice_file and Path(voice_file).exists():
        src_path = voice_file
    elif stored and re.fullmatch(r"[0-9a-f]{16}(\.[a-z0-9]{1,5})?", stored):
        src_path = str(asst.ATTACH_DIR / stored)
    else:
        return JSONResponse({"ok": False, "error": "File vocale non specificato o non trovato.",
                             "error_key": "asst_err_rvc"}, status_code=400)

    try:
        out_dir = asst.FILES_DIR / "interpretations"
        results = generate_interpretations(src_path, str(out_dir), styles, n_per_style, seed)
        # Ritorna info per il frontend (path relativi serviti da /assistant/files/)
        files = []
        for r in results:
            name = Path(r["path"]).name
            files.append({
                "name": name,
                "url": f"/assistant/files/{name}",
                "style": r["style"],
                "seed": r["seed"],
                "phrases": r["phrases"],
            })
        return {"ok": True, "files": files, "count": len(files)}
    except Exception as e:  # noqa: BLE001
        import traceback as _tb
        _tb.print_exc()
        return JSONResponse({"ok": False, "error": f"Errore generazione interpretazioni: {e}",
                             "error_key": "asst_err_rvc"}, status_code=502)


@app.post("/system/open-models")
def open_models():
    if os.name != "nt":
        raise HTTPException(501, "Disponibile solo su Windows")
    (MODELS_DIR / "rvc").mkdir(parents=True, exist_ok=True)
    os.startfile(str(MODELS_DIR / "rvc"))  # noqa
    return {"ok": True}


@app.post("/system/clear-uploads")
def clear_uploads():
    """Cancella le canzoni caricate che non servono piu' (quelle dei job,
    anche finiti, restano: servono per Riprova, migliora e Remix)."""
    busy = set()
    for j in manager.list_jobs():
        priv = manager.get_private(j["id"]) or {}
        p = str((priv.get("_spec") or {}).get("_song_path") or "")
        if p:
            busy.add(p)
    n = 0
    for f in UPLOADS_DIR.iterdir():
        if f.is_file() and str(f) not in busy:
            try:
                f.unlink()
                n += 1
            except OSError:
                pass
    return {"removed": n}


@app.post("/system/clear-cache")
def clear_cache():
    n = 0
    for p in config.CACHE_DIR.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    return {"removed": n}
