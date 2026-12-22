"""
Musica da Spotify (e YouTube / SoundCloud): titolo, artista e copertina vera.

Cosa fa
-------
* da un link Spotify/YouTube/SoundCloud legge titolo, artista e copertina
  (pagine pubbliche e oEmbed: nessun login, nessuna chiave);
* "ora in riproduzione": legge dal controllo multimediale di Windows la
  canzone che sta suonando (Spotify, YouTube Music, il browser...) con la sua
  copertina;
* salva le copertine in storage/covers cosi' il file esportato (MP3/WAV/FLAC)
  porta dentro l'immagine vera invece di quella generata.

Cosa NON fa
-----------
Spotify protegge l'audio (DRM): da un link non si puo' scaricare il brano.
Qui si prende solo l'identita' della canzone (nome, artista, copertina); il
file audio resta quello che l'utente ha gia'.

Nessuna operazione di questo modulo blocca l'app: se qualcosa fallisce si
restituisce un errore leggibile.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from config import STORAGE_DIR

COVERS_DIR = STORAGE_DIR / "covers"
COVERS_DIR.mkdir(parents=True, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
# da quali siti si accettano le copertine remote
IMAGE_HOSTS = ("scdn.co", "spotifycdn.com", "ytimg.com", "sndcdn.com",
               "googleusercontent.com", "ggpht.com", "mzstatic.com")
_ID_RE = re.compile(r"^[0-9a-f]{16}$")


class StreamingError(Exception):
    pass


# --------------------------------------------------------------------------- #
# rete
# --------------------------------------------------------------------------- #
def _get(url: str, timeout: int = 12, accept: str = "*/*") -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept,
                                               "Accept-Language": "en,it;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (url controllato sotto)
        return r.read(8 * 1024 * 1024)


def _get_json(url: str, timeout: int = 12) -> dict:
    return json.loads(_get(url, timeout, "application/json").decode("utf-8", "replace"))


def _host_ok(url: str, hosts) -> bool:
    try:
        u = urllib.parse.urlparse(url)
        h = (u.hostname or "").lower()
        return u.scheme in ("http", "https") and any(h == d or h.endswith("." + d) for d in hosts)
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# copertine: salvate come PNG, nome = impronta del contenuto
# --------------------------------------------------------------------------- #
def cover_path(cover_id: str) -> Path | None:
    if not cover_id or not _ID_RE.match(cover_id):
        return None
    p = COVERS_DIR / f"{cover_id}.png"
    return p if p.exists() else None


def store_cover(raw: bytes) -> str:
    """Salva i byte di un'immagine (jpg/png/webp) come PNG 640 max e ritorna l'id."""
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = min(w, h)
        if side > 0 and w != h:  # quadrata: le copertine dei brani lo sono
            left, top = (w - side) // 2, (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
        if im.size[0] > 640:
            im = im.resize((640, 640), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    cid = hashlib.sha1(data).hexdigest()[:16]
    p = COVERS_DIR / f"{cid}.png"
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
    _trim_cache()
    return cid


def fetch_cover(url: str) -> str:
    """Scarica una copertina da un sito fidato e ritorna l'id."""
    if not _host_ok(url, IMAGE_HOSTS):
        raise StreamingError("indirizzo della copertina non consentito")
    try:
        return store_cover(_get(url, 15, "image/*"))
    except StreamingError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StreamingError(f"copertina non scaricata: {exc}") from exc


def _trim_cache(keep: int = 400) -> None:
    try:
        files = sorted(COVERS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime)
        for p in files[:-keep]:
            p.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# link -> informazioni sul brano
# --------------------------------------------------------------------------- #
_SPOTIFY_RE = re.compile(
    r"open\.spotify\.com/(?:intl-[a-z]+/)?(track|album|playlist|episode|show|artist)/([A-Za-z0-9]+)")
_SPOTIFY_URI_RE = re.compile(r"spotify:(track|album|playlist|episode|show|artist):([A-Za-z0-9]+)")


def _spotify(url: str) -> dict:
    m = _SPOTIFY_RE.search(url) or _SPOTIFY_URI_RE.search(url)
    if not m:
        raise StreamingError("non e' un link Spotify valido")
    kind, sid = m.group(1), m.group(2)
    canonical = f"https://open.spotify.com/{kind}/{sid}"
    info = {"service": "spotify", "kind": kind, "id": sid, "url": canonical,
            "title": "", "artist": "", "album": "", "cover_remote": "", "duration": 0}
    # 1) pagina di incorporamento: ha nome, artisti e copertina grande
    try:
        html = _get(f"https://open.spotify.com/embed/{kind}/{sid}", 12, "text/html").decode("utf-8", "replace")
        m2 = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html, re.S)
        if m2:
            data = json.loads(m2.group(1))
            ent = (((data.get("props") or {}).get("pageProps") or {}).get("state") or {}).get("data", {}).get("entity") or {}
            info["title"] = str(ent.get("name") or ent.get("title") or "")
            arts = ent.get("artists") or []
            if arts:
                info["artist"] = ", ".join(str(a.get("name", "")) for a in arts if a.get("name"))
            elif ent.get("subtitle"):
                info["artist"] = str(ent["subtitle"])
            srcs = (ent.get("coverArt") or {}).get("sources") or (ent.get("visualIdentity") or {}).get("image") or []
            srcs = [s for s in srcs if isinstance(s, dict) and s.get("url")]
            if srcs:
                best = max(srcs, key=lambda s: int(s.get("width") or s.get("maxWidth") or 0))
                info["cover_remote"] = str(best["url"])
            dur = ent.get("duration")
            if isinstance(dur, (int, float)) and dur:
                info["duration"] = round(dur / 1000.0, 1) if dur > 10000 else round(float(dur), 1)
    except Exception:  # noqa: BLE001
        pass
    # 2) oEmbed ufficiale: titolo e copertina (ripiego)
    if not info["title"] or not info["cover_remote"]:
        try:
            oe = _get_json("https://open.spotify.com/oembed?url=" + urllib.parse.quote(canonical, safe=""))
            info["title"] = info["title"] or str(oe.get("title") or "")
            info["cover_remote"] = info["cover_remote"] or str(oe.get("thumbnail_url") or "")
        except Exception:  # noqa: BLE001
            pass
    if not info["title"] and not info["cover_remote"]:
        raise StreamingError("Spotify non ha risposto: controlla internet e che il link sia pubblico")
    return info


def _oembed(service: str, endpoint: str, url: str) -> dict:
    try:
        oe = _get_json(endpoint + urllib.parse.quote(url, safe=""))
    except Exception as exc:  # noqa: BLE001
        raise StreamingError(f"il sito non ha risposto: {exc}") from exc
    thumb = str(oe.get("thumbnail_url") or "")
    if service == "youtube":  # la miniatura di default e' piccola e con bande nere: meglio quella quadrata
        m = re.search(r"/vi/([\w-]{11})/", thumb)
        if m:
            thumb = f"https://i.ytimg.com/vi/{m.group(1)}/hqdefault.jpg"
    return {"service": service, "kind": "track", "id": "", "url": url,
            "title": str(oe.get("title") or ""), "artist": str(oe.get("author_name") or ""),
            "album": "", "cover_remote": thumb, "duration": 0}


def clean_title(title: str, artist: str = "") -> tuple[str, str]:
    """Toglie le code tipo '(Official Video)' e separa 'Artista - Titolo' dei titoli YouTube."""
    t = re.sub(r"\s*[\(\[](official|lyric|lyrics|audio|video|music video|hd|4k|visuali[sz]er)[^\)\]]*[\)\]]", "",
               title or "", flags=re.I).strip()
    a = (artist or "").strip()
    a = re.sub(r"\s*-\s*topic$", "", a, flags=re.I)
    if " - " in t:
        left, right = t.split(" - ", 1)
        if left and right and (not a or a.lower() in left.lower() or len(left) < 40):
            a, t = left.strip(), right.strip()
    return t, a


def resolve(url: str) -> dict:
    """Informazioni di un link + copertina gia' salvata (cover_id)."""
    url = (url or "").strip()
    if not url:
        raise StreamingError("incolla un link")
    low = url.lower()
    if "spotify" in low:
        info = _spotify(url)
        if info["kind"] not in ("track", "episode"):
            raise StreamingError("incolla il link di una canzone (non di un album o di una playlist)")
    elif "youtu" in low:
        info = _oembed("youtube", "https://www.youtube.com/oembed?format=json&url=", url)
        info["title"], info["artist"] = clean_title(info["title"], info["artist"])
    elif "soundcloud.com" in low:
        info = _oembed("soundcloud", "https://soundcloud.com/oembed?format=json&url=", url)
    else:
        raise StreamingError("per ora: link di Spotify, YouTube o SoundCloud")
    info["cover_id"] = ""
    if info.get("cover_remote"):
        try:
            info["cover_id"] = fetch_cover(info["cover_remote"])
        except StreamingError:
            info["cover_id"] = ""
    info.pop("cover_remote", None)
    return info


# --------------------------------------------------------------------------- #
# ora in riproduzione (controllo multimediale di Windows)
# --------------------------------------------------------------------------- #
_NOW = {"at": 0.0, "data": {"ok": False, "err": "non ancora letto"}, "sig": "", "cover_id": ""}
_NOW_LOCK = threading.Lock()


async def _now_async() -> dict:
    from winsdk.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as Manager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status,
    )
    mgr = await Manager.request_async()
    ses = mgr.get_current_session()
    if ses is None:
        return {"ok": True, "playing": False, "title": ""}
    props = await ses.try_get_media_properties_async()
    pb = ses.get_playback_info()
    tl = ses.get_timeline_properties()
    out = {
        "ok": True,
        "app": str(ses.source_app_user_model_id or ""),
        "title": str(props.title or ""),
        "artist": str(props.artist or props.album_artist or ""),
        "album": str(props.album_title or ""),
        "playing": pb.playback_status == Status.PLAYING,
        "pos": 0.0, "dur": 0.0,
    }
    try:
        out["pos"] = float(tl.position.total_seconds())
        out["dur"] = float(tl.end_time.total_seconds())
    except Exception:  # noqa: BLE001
        pass
    out["_thumb"] = None
    try:
        if props.thumbnail is not None:
            from winsdk.windows.storage.streams import Buffer, DataReader, InputStreamOptions
            stream = await props.thumbnail.open_read_async()
            size = int(stream.size)
            if 0 < size < 8 * 1024 * 1024:
                buf = Buffer(size)
                await stream.read_async(buf, size, InputStreamOptions.READ_AHEAD)
                rd = DataReader.from_buffer(buf)
                arr = bytearray(buf.length)
                rd.read_bytes(arr)
                out["_thumb"] = bytes(arr)
    except Exception:  # noqa: BLE001
        out["_thumb"] = None
    return out


def now_playing() -> dict:
    """Canzone in riproduzione adesso (con copertina). Letta al massimo ogni 1,2 secondi."""
    import asyncio

    with _NOW_LOCK:
        if time.time() - _NOW["at"] < 1.2:
            return dict(_NOW["data"])
        try:
            raw = asyncio.run(_now_async())
        except ImportError:
            data = {"ok": False, "err": "manca il pacchetto 'winsdk' (pip install winsdk): serve a leggere la canzone che sta suonando"}
        except Exception as exc:  # noqa: BLE001
            data = {"ok": False, "err": f"controllo multimediale non disponibile: {str(exc)[:120]}"}
        else:
            thumb = raw.pop("_thumb", None)
            sig = f"{raw.get('app')}|{raw.get('title')}|{raw.get('artist')}"
            if raw.get("title"):
                if sig != _NOW["sig"]:
                    _NOW["sig"] = sig
                    _NOW["cover_id"] = ""
                if thumb and not _NOW["cover_id"]:
                    try:
                        _NOW["cover_id"] = store_cover(thumb)
                    except Exception:  # noqa: BLE001
                        _NOW["cover_id"] = ""
                raw["cover_id"] = _NOW["cover_id"]
            data = raw
        _NOW["at"] = time.time()
        _NOW["data"] = data
        return dict(data)
