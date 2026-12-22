"""
Music: scarica una canzone da un link e la converte nel formato scelto.

Fonti supportate
----------------
* YouTube / YouTube Music, SoundCloud e gli altri siti che yt-dlp sa leggere
  (Bandcamp, Vimeo, Deezer, ...): si scarica la migliore traccia audio.
* Spotify: l'audio di Spotify e' protetto e non si scarica dal link, quindi
  si leggono titolo e artista dalla pagina pubblica (come in streaming.py) e
  si cerca la versione audio corrispondente su YouTube.
* Link diretti a un file audio (.mp3, .wav, .flac, .m4a, .ogg): si scarica il
  file e lo si converte con ffmpeg.

Formati di uscita: mp3, wav, flac, m4a, opus, mp4 (il VIDEO con il suo audio,
video+audio fusi da yt-dlp) oppure "originale" (la traccia cosi' com'e',
senza ricodifica). Se si conoscono titolo/artista/copertina,
vengono scritti dentro il file convertito.

Un lavoro alla volta per id; al massimo 2 download contemporanei. Lo stato
(progresso incluso) si legge con GET /musicdl, i file restano in
storage/musicdl/<id>/ e l'elenco sopravvive ai riavvii (storage/musicdl.json).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from config import STORAGE_DIR

MUSICDL_DIR = STORAGE_DIR / "musicdl"
INDEX_PATH = STORAGE_DIR / "musicdl.json"
MUSICDL_DIR.mkdir(parents=True, exist_ok=True)

FORMATS = ("mp3", "wav", "flac", "m4a", "opus", "mp4", "original")
_AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".webm")
_VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v")
_MAX_CONCURRENT = 2
_sema = threading.BoundedSemaphore(_MAX_CONCURRENT)
_lock = threading.Lock()
_jobs: dict[str, dict] = {}


class MusicDlError(Exception):
    """Errore leggibile mostrato all'utente."""


class _Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- #
# utilita'
# --------------------------------------------------------------------------- #
def yt_dlp_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_yt_dlp() -> bool:
    """True se yt_dlp c'e' (o e' stato installato al volo da deps)."""
    if yt_dlp_available():
        return True
    try:
        import deps
        return deps.ensure("yt_dlp")
    except Exception:  # noqa: BLE001
        return False


def service_of(url: str) -> str:
    u = (url or "").strip().lower()
    if "suno.com" in u:
        return "suno"
    if "open.spotify.com" in u or u.startswith("spotify:"):
        return "spotify"
    if any(h in u for h in ("youtube.com", "youtu.be", "youtube-nocookie.com")):
        return "youtube"
    if "soundcloud.com" in u:
        return "soundcloud"
    path = urllib.parse.urlparse(u).path.lower()
    if path.endswith(_AUDIO_EXTS):
        return "direct"
    return "web"


def safe_name(title: str, artist: str = "", fallback: str = "Canzone") -> str:
    base = f"{artist} - {title}".strip(" -") if artist else (title or "")
    base = re.sub(r'[\\/:*?"<>|]', "", base)
    base = re.sub(r"\s+", " ", base).strip(" .")
    return (base or fallback)[:120].strip()


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"  # pragma: no cover


def _check_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        raise MusicDlError("incolla un link")
    if url.startswith("spotify:"):
        return url  # gli URI spotify: li risolve streaming._spotify
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise MusicDlError("il link deve iniziare con http:// o https:// (es. https://www.youtube.com/watch?v=...)")
    host = u.hostname.lower()
    if host in ("localhost",) or host.startswith(("127.", "10.", "192.168.", "172.16.", "172.17.", "172.18.",
                                                  "172.19.", "172.2.", "172.30.", "172.31.", "169.254.", "::1")):
        raise MusicDlError("non posso scaricare da indirizzi locali della tua rete")
    return url


def _ffmpeg() -> str | None:
    from pipeline.mix import find_ffmpeg
    return find_ffmpeg()


def _convert_with_ffmpeg(src: Path, dst: Path, fmt: str) -> Path:
    ff = _ffmpeg()
    if not ff:
        raise MusicDlError("serve ffmpeg per convertire (l'installer lo include)")
    codec = {
        "mp3": ["-codec:a", "libmp3lame", "-q:a", "2"],
        "wav": ["-codec:a", "pcm_s16le"],
        "flac": ["-codec:a", "flac", "-compression_level", "5"],
        "m4a": ["-codec:a", "aac", "-b:a", "192k"],
        "opus": ["-codec:a", "libopus", "-b:a", "192k"],
    }[fmt]
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-vn", *codec, str(dst)],
                       capture_output=True, **kw)
    if r.returncode != 0 or not dst.exists():
        raise MusicDlError("conversione non riuscita: " + r.stderr.decode("utf-8", "replace")[-300:].strip())
    return dst


def _embed_cover(path: Path, title: str, artist: str, cover_id: str, job_id: str) -> None:
    """Titolo/artista/copertina dentro il file (mp3/wav/flac); silenzioso se non riesce."""
    if path.suffix.lower() not in (".mp3", ".wav", ".flac"):
        return
    if not (title or artist or cover_id):
        return
    try:
        import streaming
        import coverart
        png = None
        cp = streaming.cover_path(cover_id) if cover_id else None
        if cp is not None:
            png = cp.read_bytes()
        coverart.decorate(path, seed=job_id, text=title or path.stem,
                          title=title or path.stem, artist=artist or "BlackBone AI", png=png)
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# lavori
# --------------------------------------------------------------------------- #
def _public(job: dict) -> dict:
    return {k: job.get(k) for k in ("id", "url", "service", "title", "artist", "format", "status",
                                     "progress", "message", "file_name", "cover_id", "created", "video")}


def _save_index() -> None:
    try:
        data = [_public(j) for j in _jobs.values()]
        tmp = INDEX_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(INDEX_PATH)
    except OSError:
        pass


def _load_index() -> None:
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for d in data if isinstance(data, list) else []:
        if not isinstance(d, dict) or not d.get("id"):
            continue
        job = dict(d)
        job["_cancel"] = threading.Event()
        job["file_path"] = str(MUSICDL_DIR / job["id"] / (job.get("file_name") or ""))
        if job.get("status") in ("queued", "running"):
            job.update(status="error", progress=0.0, message="Download interrotto dalla chiusura dell'app.")
        elif job.get("status") == "done" and not Path(job["file_path"]).exists():
            job.update(status="error", message="Il file non c'e' piu' su questo disco.")
        _jobs[job["id"]] = job


_load_index()


def list_jobs() -> list[dict]:
    with _lock:
        jobs = sorted(_jobs.values(), key=lambda j: j.get("created", 0), reverse=True)
        return [_public(j) for j in jobs]


def get_job(job_id: str) -> dict | None:
    job = _jobs.get(job_id)
    return _public(job) if job else None


def job_path(job_id: str) -> Path | None:
    job = _jobs.get(job_id)
    if not job or job.get("status") != "done":
        return None
    p = Path(job.get("file_path") or "")
    return p if p.exists() else None


def start(url: str, fmt: str = "mp3", token: str = "", album: bool = False) -> dict:
    url = _check_url(url)
    fmt = (fmt or "mp3").lower().strip()
    if fmt not in FORMATS:
        raise MusicDlError("formato non valido: scegli mp3, wav, flac, m4a, opus, mp4 (video) od originale")
    token = (token or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    service = service_of(url)
    job: dict = {
        "id": uuid.uuid4().hex[:12],
        "url": url,
        "service": service,
        "format": fmt,
        "album": bool(album),
        "title": "",
        "artist": "",
        "cover_id": "",
        "status": "queued",
        "progress": 0.0,
        "message": "In attesa…",
        "file_name": "",
        "file_path": "",
        "video": fmt == "mp4",
        "created": time.time(),
        "_cancel": threading.Event(),
        # il token non finisce nell'indice pubblico né sul disco
        "_token": token,
    }
    # Spotify si risolve subito (titolo/artista/copertina): l'errore e' immediato.
    if service == "spotify":
        import streaming
        try:
            info = streaming.resolve(url)
        except streaming.StreamingError as exc:
            raise MusicDlError(str(exc))
        job["title"], job["artist"] = info.get("title", ""), info.get("artist", "")
        job["cover_id"] = info.get("cover_id", "")
        job["_spotify_query"] = f"{info.get('artist', '')} {info.get('title', '')}".strip()
    with _lock:
        _jobs[job["id"]] = job
        _save_index()
    threading.Thread(target=_run, args=(job,), name=f"musicdl-{job['id']}", daemon=True).start()
    return _public(job)


def cancel(job_id: str) -> bool:
    job = _jobs.get(job_id)
    if not job or job["status"] not in ("queued", "running"):
        return False
    job["_cancel"].set()
    return True


def delete(job_id: str) -> bool:
    with _lock:
        job = _jobs.pop(job_id, None)
        if job is None:
            return False
        _save_index()
    if job["status"] in ("queued", "running"):
        job["_cancel"].set()
    shutil.rmtree(MUSICDL_DIR / job_id, ignore_errors=True)
    return True


def _set(job: dict, **kw) -> None:
    job.update(kw)
    with _lock:
        _save_index()


def _run(job: dict) -> None:
    cancel_ev: threading.Event = job["_cancel"]
    workdir = MUSICDL_DIR / job["id"]
    workdir.mkdir(parents=True, exist_ok=True)
    job["_sema"] = True
    if not _sema.acquire(timeout=0.01):
        _set(job, message="In attesa di un download libero…")
        _sema.acquire()
    try:
        if cancel_ev.is_set():
            raise _Cancelled()
        _set(job, status="running", message="Lettura del link…")
        service = job["service"]
        if service == "direct":
            final = _run_direct(job, workdir, cancel_ev)
        elif service == "suno":
            final = _run_suno(job, workdir, cancel_ev)
        else:
            final = _run_ytdlp(job, workdir, cancel_ev)
        if cancel_ev.is_set():
            raise _Cancelled()
        if final.suffix.lower() in _VIDEO_EXTS:
            _set(job, progress=0.99, message="Logo BlackBone sul video…")
            try:
                import logoburn
                tmp = workdir / (".logo-" + final.name)
                if logoburn.burn_logo(final, tmp):
                    branded = final.with_suffix(".mp4")
                    tmp.replace(branded)
                    final = branded
                    _embed_cover(final, job.get("title") or final.stem,
                                 job.get("artist") or "", job.get("cover_id"), job["id"])
                else:
                    tmp.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
        if cancel_ev.is_set():
            raise _Cancelled()
        _set(job, status="done", progress=1.0, message="Pronto",
             file_name=final.name, file_path=str(final), title=job.get("title") or final.stem,
             video=final.suffix.lower() in _VIDEO_EXTS)
        # nessun file temporaneo rimasto accanto a quello finale
        for p in workdir.iterdir():
            if p.name != final.name and p.is_file() and not p.name.endswith(".jpg"):
                p.unlink(missing_ok=True)
    except _Cancelled:
        _set(job, status="cancelled", progress=0.0, message="Annullato")
        shutil.rmtree(workdir, ignore_errors=True)
    except MusicDlError as exc:
        _set(job, status="error", progress=0.0, message=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001
        msg = "Download non riuscito: " + str(exc).strip().splitlines()[-1][:240] if str(exc).strip() else "Download non riuscito"
        _set(job, status="error", progress=0.0, message=msg)
    finally:
        _sema.release()


def _run_direct(job: dict, workdir: Path, cancel_ev: threading.Event) -> Path:
    url = job["url"]
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".mp3"
    raw = workdir / f"audio{ext}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    if not job["title"]:
        stem = urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).stem or "Canzone")
        job["title"] = stem.replace("_", " ").replace("-", " ").strip() or "Canzone"
        _set(job, title=job["title"])
    done = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(raw, "wb") as f:  # noqa: S310 (link scelto dall'utente)
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            if cancel_ev.is_set():
                raise _Cancelled()
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                _set(job, progress=done / total,
                     message=f"Scarico… {done / total:.0%} ({_human(done)} di {_human(total)})")
    if raw.stat().st_size < 1024:
        raise MusicDlError("il link non sembra un file audio")
    title = job["title"] or urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).stem)
    job["title"] = title.replace("_", " ").replace("-", " ").strip() or "Canzone"
    fmt = job["format"]
    if fmt in ("original", "mp4"):  # link diretto: si tiene il file com'e' (mp4 qui = nessun audio da estrarre)
        final = workdir / (safe_name(job["title"], job["artist"], "audio") + ext)
        raw.replace(final)
    else:
        final = workdir / (safe_name(job["title"], job["artist"], "audio") + "." + fmt)
        _set(job, message="Conversione in corso…", progress=0.98)
        _convert_with_ffmpeg(raw, final, fmt)
        raw.unlink(missing_ok=True)
    _embed_cover(final, job["title"], job["artist"], job["cover_id"], job["id"])
    return final


def _jwt_exp(token: str) -> float | None:
    try:
        import base64
        part = token.split(".")[1]
        part += "=" * (-len(part) % 4)
        d = json.loads(base64.urlsafe_b64decode(part))
        exp = d.get("exp")
        return float(exp) if isinstance(exp, (int, float)) else None
    except Exception:
        return None


def _probe_audio(path: Path) -> float | None:
    ff = _ffmpeg()
    probe = Path(ff).with_name("ffprobe.exe") if ff else None
    if not probe or not probe.exists():
        probe = Path(shutil.which("ffprobe") or "")
    if not probe or not probe.exists():
        return None
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
    try:
        r = subprocess.run([str(probe), "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                           capture_output=True, timeout=30, **kw)
        if r.returncode != 0:
            return None
        return float((r.stdout or "").strip().splitlines()[0])
    except Exception:
        return None


def _run_suno(job: dict, workdir: Path, cancel_ev: threading.Event) -> Path:
    """Scarica audio da una pagina Suno (suno.com).

    Suno non risponde in anonimo: senza un token dell'account l'API restituisce
    un placeholder vuoto. Se il job ne ha uno (campo _token, oppure l'ambiente
    SUNO_TOKEN) viene usato come "Authorization: Bearer ..." per API, pagina e
    download; altrimenti l'errore spiega come ottenerlo.
    """
    import urllib.error
    import urllib.request
    import json

    url = job["url"]
    token = (job.get("_token") or os.environ.get("SUNO_TOKEN") or os.environ.get("SUNO_API_TOKEN") or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    exp = _jwt_exp(token)
    if exp is not None and exp <= time.time() + 30:
        raise MusicDlError("Token Suno scaduto: rigenera l'header Authorization da DevTools e incollalo di nuovo "
                           "(il token dura circa un'ora).")
    if cancel_ev.is_set():
        raise _Cancelled()

    def _headers() -> dict:
        h = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
            "Accept-Language": "en",
            "Referer": "https://suno.com/",
            "Origin": "https://suno.com",
        }
        if token:
            h["Authorization"] = "Bearer " + token
        return h

    def _auth_error() -> MusicDlError:
        if token:
            return MusicDlError("Token Suno non valido o scaduto (HTTP 401/403): apri suno.com, accedi, "
                               "copia di nuovo l'header Authorization da una richiesta a api.suno.com e riprova.")
        return MusicDlError("Suno ha rifiutato l'accesso anonimo: la canzone richiede il tuo account. "
                           "Apri suno.com nel browser, accedi, poi in DevTools (rete) copia l'header "
                           "Authorization di una richiesta a api.suno.com e incollalo nel campo «Token Suno» "
                           "(senza «Bearer»). In alternativa scarica il file a mano e trascinalo in "
                           "Conversione AI o in Music.")

    # Estrai l'ID canzone dall'URL: https://suno.com/s/XXXXXXXX
    m_id = re.search(r'/(?:s|song|hook)/([A-Za-z0-9_-]{8,})', url)
    song_id = m_id.group(1) if m_id else None

    audio_url = None
    api_title = None

    # 1) Prova l'API pubblica di Suno
    if song_id:
        _set(job, status="running", message="Lettura API Suno…", progress=0.05)
        try:
            api_url = f"https://api.suno.com/api/v1/songs/{song_id}"
            req = urllib.request.Request(api_url, headers=_headers())
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            songs = data.get("songs") or [data]
            if songs:
                s = songs[0]
                audio_url = s.get("audio_url") or s.get("audioUrl") or s.get("audio") or ""
                api_title = s.get("title") or s.get("song_name") or ""
                if not audio_url and s.get("video_url"):
                    audio_url = s.get("video_url")
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise _auth_error()
            audio_url = None
        except Exception:
            audio_url = None

    # 2) Fallback: fetch della pagina HTML
    if not audio_url:
        _set(job, status="running", message="Lettura pagina Suno…", progress=0.05)
        try:
            req = urllib.request.Request(url, headers=_headers())
            with urllib.request.urlopen(req, timeout=30) as r:
                final_url = r.geturl()
                html = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise _auth_error()
            raise MusicDlError("non riesco ad aprire la pagina Suno: HTTP " + str(exc.code))
        except Exception as exc:
            raise MusicDlError("non riesco ad aprire la pagina Suno: " + str(exc)[:200])
        if cancel_ev.is_set():
            raise _Cancelled()
        if not re.search(r'/(?:s|song|hook)/', final_url):
            raise MusicDlError("link Suno non valido, privato o cancellato: apri la pagina nel browser e "
                               "copia il link della canzone (suno.com/song/... oppure suno.com/s/...).")

        # il link /s/ reindirizza a /song/<uuid>: recupera l'UUID e riprova l'API pubblica
        page_ids = sorted(set(re.findall(r'/song/([0-9a-f-]{36})', html)))
        final_ids = sorted(set(re.findall(r'/song/([0-9a-f-]{36})', final_url)))
        song_uuid = (final_ids or page_ids or [None])[0]
        if song_uuid and not audio_url:
            try:
                api_url = f"https://api.suno.com/api/v1/songs/{song_uuid}"
                req = urllib.request.Request(api_url, headers=_headers())
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.loads(r.read().decode("utf-8", "replace"))
                songs = data.get("songs") or [data]
                if songs:
                    s = songs[0]
                    audio_url = s.get("audio_url") or s.get("audioUrl") or s.get("audio") or ""
                    api_title = s.get("title") or s.get("song_name") or ""
                    if not audio_url and s.get("video_url"):
                        audio_url = s.get("video_url")
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise _auth_error()
            except Exception:
                pass

        patterns = [
            r'"media_urls"\s*:\s*\[(.*?)\]',
            r'"audio_url"\s*:\s*"([^"]+)"',
            r'"audioUrl"\s*:\s*"([^"]+)"',
            r'"audio"\s*:\s*"([^"]+)"',
            r'https?://[^"\']+cdn\.suno\.ai[^"\']*',
            r'https?://[^"\']+suno\.ai[^"\']*',
            r'https?://[^"\']+cloudfront\.net[^"\']*',
            r'https?://[^"\']+\.(?:mp3|m4a|wav|flac|opus)[^"\']*',
        ]
        for pat in patterns:
            m = re.search(pat, html, re.I | re.S)
            if not m:
                continue
            raw = m.group(1) if m.groups() else m.group(0)
            # media_urls è un array JSON: estrai tutti gli url
            if pat.startswith(r'"media_urls"'):
                urls = re.findall(r'"url"\s*:\s*"([^"]+)"', raw)
                candidates = urls
            else:
                candidates = [raw]
            for candidate in candidates:
                cl = candidate.lower()
                if any(x in cl for x in ("preview", "sample", "demo", "short", "forbidden", "sil-100")):
                    continue
                if not any(ext in cl for ext in (".mp3", ".m4a", ".wav", ".flac", ".opus", ".aac")):
                    continue
                # l'HTML contiene stringhe JSON-escaped: togli backslash finali e escape
                candidate = candidate.replace("\\", "").strip()
                audio_url = candidate
                break
            if audio_url:
                break
        if not audio_url:
            raise _auth_error()

        if api_title:
            job["title"] = api_title
        else:
            title_m = re.search(r'<title>([^<]+)</title>', html, re.I)
            if title_m and not job["title"]:
                job["title"] = title_m.group(1).strip().replace(" | Suno", "").strip() or "Suno canzone"
    else:
        job["title"] = api_title or "Suno canzone"

    if cancel_ev.is_set():
        raise _Cancelled()
    _set(job, message="Scarico audio…", progress=0.30, title=job["title"])

    req2 = urllib.request.Request(audio_url, headers=_headers())
    ctype = ""
    raw_ext = ".mp3"
    try:
        with urllib.request.urlopen(req2, timeout=60) as r:
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "mp4" in ctype or "m4a" in ctype:
                raw_ext = ".m4a"
            elif "webm" in ctype:
                raw_ext = ".webm"
            elif "ogg" in ctype:
                raw_ext = ".ogg"
            elif "flac" in ctype:
                raw_ext = ".flac"
            elif "wav" in ctype:
                raw_ext = ".wav"
            elif "aac" in ctype:
                raw_ext = ".aac"
            elif "opus" in ctype:
                raw_ext = ".opus"
            total = int(r.headers.get("Content-Length") or 0)
            raw = workdir / ("audio" + raw_ext)
            done = 0
            with open(raw, "wb") as f:
                while True:
                    if cancel_ev.is_set():
                        raise _Cancelled()
                    chunk = r.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        _set(job, progress=min(0.90, done / total),
                             message=f"Scarico… {done / total:.0%} ({_human(done)} di {_human(total)})")
    except urllib.error.HTTPError as exc:
        raise MusicDlError(f"download audio fallito (HTTP {exc.code}): il link potrebbe essere scaduto "
                           "o la canzone privata. Riapro la pagina e riprova.")
    except Exception as exc:
        raise MusicDlError("download audio fallito: " + str(exc)[:200])
    if raw.stat().st_size < 1024:
        if token:
            raise MusicDlError("Suno ha restituito un file vuoto anche con il token: il link potrebbe essere "
                               "scaduto. Riapro la pagina e riprova.")
        raise _auth_error()

    fmt = job["format"]
    if fmt in ("original", "mp4"):
        final = workdir / (safe_name(job["title"], job["artist"], "suno") + ".mp3")
        raw.replace(final)
    else:
        final = workdir / (safe_name(job["title"], job["artist"], "suno") + "." + fmt)
        _set(job, message="Conversione in corso…", progress=0.95)
        _convert_with_ffmpeg(raw, final, fmt)
        raw.unlink(missing_ok=True)
    dur = _probe_audio(final)
    if dur is None or dur < 5:
        final.unlink(missing_ok=True)
        raise MusicDlError("La conversione ha prodotto un file vuoto o non valido (durata troppo breve o 0). "
                           "Riprova con un altro formato o scarica il brano a mano.")
    _embed_cover(final, job["title"], job["artist"], job["cover_id"], job["id"])
    return final


def _progress_hook(job: dict, cancel_ev: threading.Event):
    """Hook di avanzamento yt-dlp: aggiorna il progresso del lavoro e
    segnala l'annullamento se richiesto."""
    def hook(d):
        if cancel_ev.is_set():
            raise _Cancelled()
        if d.get("status") == "downloading":
            got, tot = d.get("downloaded_bytes", 0), (d.get("total_bytes") or d.get("total_bytes_estimate") or 0)
            if tot:
                _set(job, progress=min(0.95, got / tot),
                     message=f"Scarico… {got / tot:.0%} ({_human(got)} di {_human(tot)})")
            elif got:
                _set(job, message=f"Scarico… {_human(got)}")
        elif d.get("status") == "finished":
            _set(job, progress=0.96, message="Conversione in corso…")
    return hook


def _fill_meta(job: dict, info) -> None:
    """Titolo/artista/copertina da un info yt-dlp (cosi' la scheda li mostra
    gia' durante il download, non solo alla fine)."""
    if not info or job["title"]:
        return
    import streaming
    title = str(info.get("title") or "Canzone")
    artist = str(info.get("artist") or info.get("uploader") or info.get("creator") or "")
    title, artist = streaming.clean_title(title, artist)
    cover_id = job["cover_id"]
    thumb = str(info.get("thumbnail") or "")
    if thumb and not cover_id:
        try:
            cover_id = streaming.fetch_cover(thumb)
        except Exception:  # noqa: BLE001
            pass
    job["title"], job["artist"], job["cover_id"] = title, artist, cover_id


def _run_ytdlp(job: dict, workdir: Path, cancel_ev: threading.Event) -> Path:
    if not ensure_yt_dlp():
        raise MusicDlError("manca yt-dlp e non sono riuscito a installarlo da solo (serve Internet). "
                           "Esegui: python -m pip install yt-dlp")
    import yt_dlp

    url = job["url"]
    if job.get("album"):
        return _run_ytdlp_album(job, workdir, cancel_ev)
    if job["service"] == "spotify":
        _set(job, message="Cerco la versione audio su YouTube…")
        query = job.get("_spotify_query") or f"{job['artist']} {job['title']}"
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True,
                               "extract_flat": True}) as ydl:
            found = ydl.extract_info(f"ytsearch1:{query}", download=False)
        entries = (found or {}).get("entries") or []
        first = entries[0] if entries else {}
        url = first.get("webpage_url") or first.get("url") or ""
        if not url and first.get("id"):
            url = f"https://www.youtube.com/watch?v={first['id']}"
        if not url:
            raise MusicDlError("non ho trovato la versione audio di questa canzone su YouTube")
        job["service"] = "spotify→youtube"

    # metadati subito (titolo e copertina visibili anche mentre scarica)
    if not job["title"]:
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True,
                                   "skip_download": True, "noprogress": True}) as ydl:
                _fill_meta(job, ydl.extract_info(url, download=False))
            if job["title"]:
                _set(job, title=job["title"], artist=job["artist"], cover_id=job["cover_id"])
        except Exception:  # noqa: BLE001 - senza metadati si scarica lo stesso
            pass

    nice = safe_name(job["title"], job["artist"]) if job["title"] else ""
    stem = nice if nice else job["id"]
    fmt = job["format"]
    post: list[dict] = []
    if fmt == "mp4":
        # VIDEO: miglior video+audio fusi in un MP4 (niente estrazione audio)
        dl_format = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best"
    else:
        dl_format = "bestaudio/best"
        if fmt != "original":
            codec = {"mp3": ("mp3", "0"), "wav": ("wav", "192"), "flac": ("flac", "192"),
                     "m4a": ("m4a", "192"), "opus": ("opus", "0")}[fmt]
            post.append({"key": "FFmpegExtractAudio", "preferredcodec": codec[0], "preferredquality": codec[1]})
    post.append({"key": "FFmpegMetadata"})
    opts = {
        "format": dl_format,
        "outtmpl": str(workdir / (stem + ".%(ext)s")),
        "postprocessors": post,
        "progress_hooks": [_progress_hook(job, cancel_ev)],
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "socket_timeout": 30,
        "retries": 3,
        "extractor_retries": 3,
    }
    ff = _ffmpeg()
    if ff:
        opts["ffmpeg_location"] = str(Path(ff).parent)
    if fmt == "mp4":
        opts["merge_output_format"] = "mp4"  # fonde video+audio scaricati in un solo .mp4
    info = None
    for attempt in (1, 2):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            break
        except _Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if cancel_ev.is_set():
                raise _Cancelled()
            # YouTube a volte risponde 403 al primo giro: un secondo tentativo
            # (nuova sessione/client) di solito scarica senza problemi
            if attempt == 1 and ("403" in str(exc) or "Forbidden" in str(exc)):
                _set(job, message="YouTube ha rifiutato il primo tentativo, riprovo…")
                continue
            raise MusicDlError("il sito non ha fatto scaricare la canzone: " + str(exc).strip().splitlines()[-1][:220])

    _fill_meta(job, info)
    _set(job, title=job["title"] or str((info or {}).get("title") or "Canzone"), artist=job["artist"], cover_id=job["cover_id"], progress=0.98,
         message="Conversione in corso…")

    # Niente glob(stem + ".*"): lo stem viene dal titolo e puo' contenere "[...]"
    # (es. "[SFM] ...") che glob interpreta come classe di caratteri: il file
    # scaricato risulterebbe invisibile e il job fallirebbe a torto.
    candidates = [p for p in workdir.iterdir()
                  if p.is_file() and p.name.startswith(stem + ".")
                  and not p.name.endswith((".part", ".ytdl", ".temp"))]
    if not candidates:  # ripiego: qualsiasi audio/video scaricato in questa cartella del job
        candidates = [p for p in workdir.iterdir()
                      if p.is_file() and p.suffix.lower() in _AUDIO_EXTS + _VIDEO_EXTS
                      and not p.name.endswith((".part", ".ytdl", ".temp"))]
    if not candidates:
        raise MusicDlError("il download non ha prodotto un file audio")
    final = max(candidates, key=lambda p: p.stat().st_size)
    if cancel_ev.is_set():
        raise _Cancelled()
    # rinomina con titolo-artista quando il nome temporaneo era l'id del lavoro
    want = safe_name(job["title"], job["artist"], job["id"]) + final.suffix
    if want != final.name:
        target = workdir / want
        if target.exists():
            target.unlink()
        final.replace(target)
        final = target
    for p in candidates:
        if p != final and p.exists():
            p.unlink(missing_ok=True)
    _embed_cover(final, job["title"], job["artist"], job["cover_id"], job["id"])
    return final


def _run_ytdlp_album(job: dict, workdir: Path, cancel_ev: threading.Event) -> Path:
    """Scarica tutte le tracce di un album/playlist e le impacchetta in un ZIP."""
    if not ensure_yt_dlp():
        raise MusicDlError("manca yt-dlp e non sono riuscito a installarlo da solo (serve Internet). "
                           "Esegui: python -m pip install yt-dlp")
    import yt_dlp
    import zipfile

    url = job["url"]
    fmt = job["format"]
    tracks_dir = workdir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)

    _set(job, message="Leggo l'elenco tracce dell'album…")
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    entries = (info or {}).get("entries") or []
    if not entries:
        raise MusicDlError("non ho trovato tracce in questo album/playlist")
    album_title = (info or {}).get("title") or "album"
    total = len(entries)
    _set(job, title=album_title, message=f"Trovate {total} tracce")

    codec_map = {"mp3": ("mp3", "0"), "wav": ("wav", "192"), "flac": ("flac", "192"),
                 "m4a": ("m4a", "192"), "opus": ("opus", "0"), "original": None, "mp4": None}
    post = []
    if codec_map.get(fmt):
        codec, quality = codec_map[fmt]
        post.append({"key": "FFmpegExtractAudio", "preferredcodec": codec, "preferredquality": quality})
    post.append({"key": "FFmpegMetadata"})

    downloaded = []
    for idx, entry in enumerate(entries):
        if cancel_ev.is_set():
            raise _Cancelled()
        entry_url = entry.get("url") or entry.get("webpage_url") or ""
        if not entry_url and entry.get("id"):
            entry_url = f"https://www.youtube.com/watch?v={entry['id']}"
        if not entry_url:
            continue
        track_title = entry.get("title") or f"traccia_{idx+1}"
        _set(job, message=f"Scarico traccia {idx+1}/{total}: {track_title[:60]}",
             progress=idx / max(1, total))
        try:
            outtmpl = str(tracks_dir / f"{idx+1:02d}_%(title)s.%(ext)s")
            opts = {
                "format": "bestaudio/best" if fmt not in ("mp4",) else "bestvideo+bestaudio/best",
                "outtmpl": outtmpl,
                "postprocessors": post,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "noprogress": True,
                "socket_timeout": 30,
                "retries": 2,
            }
            ff = _ffmpeg()
            if ff:
                opts["ffmpeg_location"] = str(Path(ff).parent)
            if fmt == "mp4":
                opts["merge_output_format"] = "mp4"
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.extract_info(entry_url, download=True)
        except _Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            _set(job, message=f"Traccia {idx+1} saltata: {str(exc)[:100]}")
            continue

        for p in sorted(tracks_dir.iterdir()):
            if p.is_file() and p.name.startswith(f"{idx+1:02d}_") and not p.name.endswith((".part", ".ytdl", ".temp")):
                downloaded.append(p)
                break

    if not downloaded:
        raise MusicDlError("nessuna traccia dell'album e' stata scaricata")

    zip_path = workdir / f"{safe_name(album_title, '', job['id'])}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in downloaded:
            zf.write(p, p.name)
    _set(job, progress=1.0, message=f"Album pronto: {len(downloaded)} tracce")
    return zip_path
