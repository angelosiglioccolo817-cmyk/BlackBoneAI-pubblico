"""Ricerca sottotitoli gia' pronti (prima di trascrivere con Whisper):
1) file sottotitoli affiancato al video/audio sorgente (nome esatto o
   nome simile nella stessa cartella);
2) caption YouTube via yt-dlp: ID/URL nel job, oppure ricerca per titolo
   con guardie (somiglianza titolo e durata entro ±8%) perche' i tempi
   combacino con la voce convertita;
3) OpenSubtitles REST, solo se e' configurata una chiave API
   (variabile BLACKBONE_OPENSUBTITLES_KEY o storage/opensubtitles_key.txt).
Le caption automatiche YouTube vengono "srotolate" (rimossa la ripetizione
a scorrimento) e ogni risultato passa un gate di plausibilita' rispetto
alla durata del brano: se non convince, si ricade su Whisper.
Ogni fonte ha timeout brevi e qualsiasi errore ricade in silenzio.
Ritorna (cues, words, etichetta) oppure None."""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from config import STORAGE_DIR
import subtitles as subs

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"}
YT_RE = re.compile(r"(?:youtube\.com/(?:watch\?[^ \s\"']*v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})")
_SUB_EXTS = (".srt", ".vtt", ".ass", ".ssa")
_TOKEN_STOP = {"the", "a", "an", "official", "video", "music", "audio", "hd", "hq", "lyrics",
               "full", "version", "ver", "mv", "pv"}


def _job_duration(job):
    spec = job.get("_spec") or {}
    for v in (job.get("duration"), spec.get("duration")):
        try:
            d = float(v)
            if d > 0:
                return d
        except (TypeError, ValueError):
            continue
    return 0.0


def _tokens(s):
    toks = re.findall(r"[^\W_]+", str(s or "").lower(), flags=re.UNICODE)
    return [t for t in toks if len(t) >= 3 and t not in _TOKEN_STOP]


def _norm_stem(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def _clean_query_name(job):
    name = str(job.get("name") or "").strip()
    name = re.split(r"\s*·\s*", name)[0].strip()
    name = re.sub(r"\((?:ai\s*)?cover\)", "", name, flags=re.I).strip()
    name = re.sub(r"\b(ai cover|karaoke|remix)\b", "", name, flags=re.I).strip(" -")
    return re.sub(r"\s+", " ", name).strip()


def _fetch(url, timeout=8, headers=None, data=None, method=None):
    """GET con retry su 429/5xx (YouTube limita spesso le richieste caption:
    un paio di tentativi con backoff risolvono buona parte dei casi)."""
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=data, method=method, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise last


def _iter_strings(obj, depth=0):
    if depth > 4:
        return
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v, depth + 1)


def _sidecar(job):
    spec = job.get("_spec") or {}
    paths = []
    for key in ("_video_src", "_song_path"):
        v = spec.get(key) or job.get(key)
        if v:
            paths.append(Path(str(v)))
    # 1) nome esatto (stessa base del sorgente)
    for p in paths:
        try:
            for ext in _SUB_EXTS:
                cand = p.with_suffix(ext)
                if cand.exists() and cand.stat().st_size > 20:
                    text = cand.read_text(encoding="utf-8", errors="ignore")
                    cues, words = subs.parse_subtitle_text(text, ext)
                    if cues:
                        return cues, words, "file sottotitoli affiancato"
        except Exception:  # noqa: BLE001
            continue
    # 2) fuzzy: nella stessa cartella, file il cui nome richiama il sorgente
    #    o il titolo del brano (uploads rinominati, uuid davanti al nome...)
    targets = [_norm_stem(p.stem) for p in paths]
    jobfile = str(job.get("filename") or spec.get("filename") or "")
    if jobfile:
        targets.append(_norm_stem(Path(jobfile).stem))
    name_toks = set(_tokens(job.get("name") or ""))
    dirs = []
    for p in paths:
        if p.parent not in dirs:
            dirs.append(p.parent)
    for d in dirs:
        try:
            files = [f for f in d.iterdir()
                     if f.is_file() and f.suffix.lower() in _SUB_EXTS and f.stat().st_size > 20]
        except Exception:  # noqa: BLE001
            continue
        best = None
        for f in files:
            fs = _norm_stem(f.stem)
            score = 0.0
            for t in targets:
                if t and len(t) >= 6 and (t in fs or fs in t):
                    score = max(score, 0.9)
            toks = set(_tokens(f.stem))
            if name_toks and toks:
                ov = len(name_toks & toks) / len(name_toks)
                if ov >= 0.7:
                    score = max(score, ov)
            if score >= 0.7 and (best is None or score > best[0]):
                best = (score, f)
        if best:
            try:
                text = best[1].read_text(encoding="utf-8", errors="ignore")
                cues, words = subs.parse_subtitle_text(text, best[1].suffix.lower())
                if cues:
                    return cues, words, "file sottotitoli affiancato"
            except Exception:  # noqa: BLE001
                continue
    return None


def _deroll(cues):
    """Caption automatiche YouTube 'a scorrimento': ogni cue ripete il testo
    della precedente piu' qualche parola nuova. Rimozione del prefisso
    ripetuto (funziona anche senza spazi, es. giapponese). Le ripetizioni
    vere con resto vuoto vengono tenute."""
    out = []
    prev_raw, prev_end = "", None
    for c in cues or []:
        txt = str(c.get("text") or "")
        raw = txt
        if out and prev_end is not None:
            try:
                gap = float(c.get("start", 0)) - prev_end
            except (TypeError, ValueError):
                gap = 9.9
            if gap < 0.35 and len(prev_raw) >= 4 and txt.startswith(prev_raw):
                rest = txt[len(prev_raw):].strip(" .-—")
                if rest:
                    c = {**c, "text": rest}
        out.append(c)
        prev_raw = raw
        try:
            prev_end = float(c.get("end", 0))
        except (TypeError, ValueError):
            prev_end = None
    return out


def _yt_captions(video_id):
    import yt_dlp
    url = f"https://www.youtube.com/watch?v={video_id}"
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "writesubtitles": False,
            "socket_timeout": 10}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False) or {}
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}

    def _pref(src):
        for lang in ("it", "en"):
            if src.get(lang):
                return lang, src[lang]
        return None, None

    def _has_fmt(fmts):
        return any(f.get("ext") in ("vtt", "srv3", "json3", "tts", "srt") and f.get("url") for f in fmts)

    lang, fmts = _pref(manual)
    is_auto = False
    if not fmts:
        lang, fmts = _pref(auto)
        is_auto = True
    if not fmts:
        for src, ia in ((manual, False), (auto, True)):
            hit = next(((lg, f) for lg, f in src.items() if f and _has_fmt(f)), (None, None))
            if hit[1]:
                lang, fmts, is_auto = hit[0], hit[1], ia
                break
    if not fmts:
        return None
    ordered = []
    for ext_pref in ("vtt", "srv3", "json3", "tts", "srt"):
        ordered.extend(f for f in fmts if f.get("ext") == ext_pref and f.get("url"))
    cues, words = [], []
    for pick in ordered:
        try:
            raw = _fetch(pick["url"], timeout=15)
        except Exception:  # noqa: BLE001 - prova il formato successivo
            continue
        text = raw.decode("utf-8", errors="ignore")
        ext = pick.get("ext") or ""
        if ext == "json3":
            out = _parse_json3(text)
            cues, words = (out[0], out[1]) if out else ([], [])
        else:
            cues, words = subs.parse_subtitle_text(text, "." + ext)
        if cues:
            break
    if not cues:
        got = _yt_download_subs(video_id, lang)
        if got:
            cues, words = got
            is_auto = True  # senza info sul tipo: il deroll e' comunque sicuro
    if not cues:
        return None
    if is_auto:
        cues = _deroll(cues)
        words = subs._estimate_words(cues)
        return cues, words, "caption YouTube automatiche"
    return cues, words, "caption YouTube"


def _yt_download_subs(video_id, lang):
    """Riserva: download dei sottotitoli via yt-dlp stesso (header/retry
    propri) in una cartella temporanea, poi lettura del file."""
    import shutil
    import tempfile
    import yt_dlp
    tmp = Path(tempfile.mkdtemp(prefix="bb_subs_"))
    try:
        try:
            opts = {"quiet": True, "no_warnings": True, "skip_download": True,
                    "writesubtitles": True, "writeautomaticsub": True,
                    "subtitleslangs": [lang], "subtitlesformat": "vtt/srv3/best",
                    "outtmpl": str(tmp / "%(id)s.%(ext)s"), "socket_timeout": 15, "retries": 3}
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
        except Exception:  # noqa: BLE001 - es. HTTP 429 di YouTube: si lascia perdere
            return None
        for f in sorted(tmp.glob(f"{video_id}.*")):
            if f.suffix.lower() in _SUB_EXTS and f.stat().st_size > 20:
                text = f.read_text(encoding="utf-8", errors="ignore")
                cues, words = subs.parse_subtitle_text(text, f.suffix.lower())
                if cues:
                    return cues, words
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _youtube(job):
    video_id = None
    for s in _iter_strings(job):
        m = YT_RE.search(s or "")
        if m:
            video_id = m.group(1)
            break
    if not video_id:
        return None
    return _yt_captions(video_id)


def _pick_candidate(entries, name, dur):
    """Sceglie il video di ricerca giusto: titolo con overlap di token
    >= 55% col nome del job e durata entro ±8% (o ±6 s) da quella del
    brano. Ritorna l'id o None."""
    jtoks = set(_tokens(name))
    if not jtoks:
        return None
    best = None
    for e in entries or []:
        vid = e.get("id")
        if not vid:
            continue
        ctoks = set(_tokens(e.get("title") or ""))
        if not ctoks:
            continue
        overlap = len(jtoks & ctoks) / len(jtoks)
        if overlap < 0.55:
            continue
        try:
            cdur = float(e.get("duration") or 0)
        except (TypeError, ValueError):
            cdur = 0.0
        if dur and cdur:
            if abs(cdur - dur) > max(6.0, 0.08 * dur):
                continue
            dpen = abs(cdur - dur) / dur
        elif dur or cdur:
            dpen = 0.5
        else:
            dpen = 0.0
        score = overlap - dpen
        if best is None or score > best[0]:
            best = (score, vid)
    return best[1] if best else None


def _youtube_search(job):
    name = _clean_query_name(job)
    if len(name) < 4:
        return None
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "extract_flat": True,
            "noplaylist": True, "socket_timeout": 10}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch5:{name}", download=False) or {}
    video_id = _pick_candidate(info.get("entries") or [], name, _job_duration(job))
    if not video_id:
        return None
    out = _yt_captions(video_id)
    if out:
        return out[0], out[1], "caption YouTube (ricerca titolo)"
    return None


def _parse_json3(text):
    try:
        data = json.loads(text)
    except Exception:  # noqa: BLE001
        return None
    cues, words = [], []
    for ev in data.get("events") or []:
        segs = ev.get("segs") or []
        if not segs:
            continue
        start = (ev.get("tStartMs") or 0) / 1000.0
        dur = (ev.get("dDurationMs") or 0) / 1000.0
        txt = subs._clean_text("".join(s.get("utf8") or "" for s in segs))
        if not txt:
            continue
        end = start + max(dur, 0.2)
        cues.append({"start": round(start, 3), "end": round(end, 3), "text": txt})
        for s in segs:
            w = subs._clean_text(s.get("utf8"))
            if not w:
                continue
            wt = start + ((s.get("tOffsetMs") or 0) / 1000.0)
            words.append({"start": round(wt, 3), "end": round(wt + 0.3, 3), "text": w})
    if not cues:
        return None
    words.sort(key=lambda w: w["start"])
    for i in range(len(words) - 1):
        if words[i + 1]["start"] > words[i]["start"]:
            words[i]["end"] = round(words[i + 1]["start"], 3)
    if not words:
        words = subs._estimate_words(cues)
    return cues, words, "caption YouTube"


def _opensubtitles_key():
    key = os.environ.get("BLACKBONE_OPENSUBTITLES_KEY", "").strip()
    if key:
        return key
    try:
        f = STORAGE_DIR / "opensubtitles_key.txt"
        if f.exists():
            return f.read_text(encoding="utf-8").strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _opensubtitles(job):
    key = _opensubtitles_key()
    if not key:
        return None
    name = str(job.get("name") or "").strip()
    name = re.split(r"\s*·\s*", name)[0].strip()
    if not name:
        return None
    headers = {"Api-Key": key, "User-Agent": "BlackBoneAI/1.0"}
    qs = urllib.parse.urlencode({"query": name})
    raw = _fetch(f"https://api.opensubtitles.org/api/v1/subtitles?{qs}", timeout=10, headers=headers)
    data = json.loads(raw.decode("utf-8", errors="ignore"))
    items = data.get("data") or []
    best = None
    for pref in ("it", "en"):
        best = next((i for i in items if (i.get("attributes") or {}).get("language") == pref), None)
        if best:
            break
    if best is None and items:
        best = items[0]
    if not best:
        return None
    files = (best.get("attributes") or {}).get("files") or []
    if not files:
        return None
    body = json.dumps({"file_id": files[0].get("file_id")}).encode("utf-8")
    raw = _fetch("https://api.opensubtitles.org/api/v1/download", timeout=12, headers={**headers, "Content-Type": "application/json"}, data=body, method="POST")
    link = (json.loads(raw.decode("utf-8", errors="ignore")) or {}).get("link")
    if not link:
        return None
    text = _fetch(link, timeout=15).decode("utf-8", errors="ignore")
    cues, words = subs.parse_subtitle_text(text, ".srt")
    return (cues, words, "OpenSubtitles online") if cues else None


def _plausible(cues, job):
    """Gate di qualita' per i sottotitoli online: per un brano lungo servono
    almeno qualche cue e copertura oltre il primo terzo; altrimenti meglio
    la trascrizione Whisper che un testo scarso/sbagliato."""
    if not cues or len(cues) < 2:
        return False
    dur = _job_duration(job)
    if dur and dur > 30:
        if len(cues) < 4:
            return False
        try:
            if float(cues[-1].get("end", 0)) < 0.3 * dur:
                return False
        except (TypeError, ValueError):
            pass
    return True


def find_online(job, timeout_note=None):
    """Prova le fonti online/locale in ordine; (cues, words, label) o None.
    Ogni risultato deve passare il gate di plausibilita' ed e' ripulito
    dalle cue ripetute consecutive."""
    if not isinstance(job, dict):
        return None
    for fn in (_sidecar, _youtube, _youtube_search, _opensubtitles):
        try:
            out = fn(job)
        except Exception:  # noqa: BLE001 - qualsiasi fonte puo' fallire: si passa alla prossima/Whisper
            continue
        if out and out[0] and _plausible(out[0], job):
            cues, words = subs._dedupe_cues(out[0], out[1] or [])
            if cues:
                return cues, words, out[2]
    return None
