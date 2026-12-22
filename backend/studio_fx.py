"""
Studio: effetti voce alla BlackBone Live, per i file (non in tempo reale).

Stessi effetti e stessi preset "look" di BB Live (EQ, compressore, filtro
telefono/radio/megafono, distorsione, robot, chorus, eco, riverbero), ma
applicati a un brano gia' pronto: una voce, una cover finita o una canzone
scaricata dalla scheda Music. Il risultato si esporta in mp3/wav/flac/m4a/opus
e, se ci sono titolo/artista/copertina, li porta dentro il file.

Elaborazione in thread con progresso; l'elenco dei lavori sopravvive ai
riavvii (storage/studio.json), i file stanno in storage/studio/<id>/.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from config import STORAGE_DIR

STUDIO_DIR = STORAGE_DIR / "studio"
INDEX_PATH = STORAGE_DIR / "studio.json"
FORMATS = ("mp3", "wav", "flac", "m4a", "opus")
STUDIO_DIR.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_sema = threading.BoundedSemaphore(2)


class StudioError(Exception):
    pass


class _Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- #
# specifica effetti (gli stessi di BB Live: nomi chiavi uguali)
# --------------------------------------------------------------------------- #
DEFAULT_FX = {
    "on": True,
    "eq": {"on": False, "lo": 0.0, "mid": 0.0, "hi": 0.0},
    "comp": {"on": False, "thr": -22.0, "ratio": 3.0, "gain": 3.0},
    "filt": {"on": False, "kind": "radio"},
    "dist": {"on": False, "drive": 0.3},
    "robot": {"on": False, "hz": 50.0, "mix": 0.7},
    "chorus": {"on": False, "depth": 0.3, "mix": 0.3},
    "echo": {"on": False, "ms": 220.0, "fb": 0.3, "mix": 0.18},
    "rev": {"on": False, "size": 0.35, "mix": 0.12, "tone": 0.7},
    "backing": {"on": False, "width": 0.4, "clarity": 0.4, "punch": 0.4},
}

LOOKS = {
    "Clean": {},
    "Studio vocal": {"eq": {"on": 1, "lo": -2, "mid": 2, "hi": 3},
                     "comp": {"on": 1, "thr": -22, "ratio": 3, "gain": 3},
                     "rev": {"on": 1, "size": 0.35, "mix": 0.12, "tone": 0.7}},
    "Stage": {"comp": {"on": 1, "thr": -20, "ratio": 3, "gain": 3},
              "rev": {"on": 1, "size": 0.75, "mix": 0.3, "tone": 0.6},
              "echo": {"on": 1, "ms": 220, "fb": 0.3, "mix": 0.18}},
    "Cathedral": {"rev": {"on": 1, "size": 0.95, "mix": 0.5, "tone": 0.4},
                  "echo": {"on": 1, "ms": 420, "fb": 0.45, "mix": 0.28}},
    "Radio": {"filt": {"on": 1, "kind": "radio"}, "comp": {"on": 1, "thr": -24, "ratio": 5, "gain": 6}},
    "Telephone": {"filt": {"on": 1, "kind": "telephone"}},
    "Megaphone": {"filt": {"on": 1, "kind": "megaphone"}, "dist": {"on": 1, "drive": 0.3}},
    "Robot": {"robot": {"on": 1, "hz": 50, "mix": 0.7}, "chorus": {"on": 1, "depth": 0.3, "mix": 0.3}},
    "Dreamy": {"chorus": {"on": 1, "depth": 0.8, "mix": 0.35},
               "rev": {"on": 1, "size": 0.7, "mix": 0.35, "tone": 0.5}},
    "Alien": {"robot": {"on": 1, "hz": 140, "mix": 0.8},
              "chorus": {"on": 1, "depth": 1, "mix": 0.6},
              "echo": {"on": 1, "ms": 90, "fb": 0.5, "mix": 0.3}},
    "Behind a wall": {"filt": {"on": 1, "kind": "muffled"}},
    "Backing polish": {"backing": {"on": 1, "width": 0.5, "clarity": 0.5, "punch": 0.5},
                       "comp": {"on": 1, "thr": -26, "ratio": 2.5, "gain": 2}},
}

_LIMITS = {
    "eq": {"lo": (-12, 12), "mid": (-12, 12), "hi": (-12, 12)},
    "comp": {"thr": (-50, 0), "ratio": (1, 10), "gain": (0, 12)},
    "dist": {"drive": (0, 1)},
    "robot": {"hz": (20, 300), "mix": (0, 1)},
    "chorus": {"depth": (0, 1), "mix": (0, 1)},
    "echo": {"ms": (50, 800), "fb": (0, 0.8), "mix": (0, 1)},
    "rev": {"size": (0, 1), "mix": (0, 1), "tone": (0, 1)},
    "backing": {"width": (0, 1), "clarity": (0, 1), "punch": (0, 1)},
}
_FILTER_KINDS = ("telephone", "radio", "megaphone", "muffled")


def validate_fx(fx: dict | None) -> dict:
    """Unisce le scelte della UI ai default e le tiene dentro i limiti fisici."""
    out = copy.deepcopy(DEFAULT_FX)
    if not isinstance(fx, dict):
        return out
    out["on"] = bool(fx.get("on", True))
    for sec, lims in _LIMITS.items():
        src = fx.get(sec) if isinstance(fx.get(sec), dict) else {}
        out[sec]["on"] = bool(src.get("on", out[sec]["on"]))
        for k, (a, b) in lims.items():
            try:
                out[sec][k] = float(min(b, max(a, float(src.get(k, out[sec][k])))))
            except (TypeError, ValueError):
                pass
    src = fx.get("filt") if isinstance(fx.get("filt"), dict) else {}
    out["filt"]["on"] = bool(src.get("on", False))
    if str(src.get("kind", "")) in _FILTER_KINDS:
        out["filt"]["kind"] = str(src["kind"])
    return out


# --------------------------------------------------------------------------- #
# DSP (mono (N,) o stereo (N, 2), float32)
# --------------------------------------------------------------------------- #
def _cols(x: np.ndarray):
    a = np.asarray(x, dtype=np.float32)
    return a if a.ndim == 2 else a[:, None]


def _join(x: np.ndarray, mono: bool) -> np.ndarray:
    return x[:, 0] if mono else x


def _butter(x, sr, kind, hz, order=4):
    from scipy.signal import butter, sosfiltfilt
    nyq = sr / 2.0
    hz = min(max(float(hz), 10.0), nyq * 0.95)
    sos = butter(order, hz / nyq, btype=kind, output="sos")
    if len(x) <= 64:
        return x
    try:
        return sosfiltfilt(sos, x, axis=0).astype(np.float32)
    except ValueError:
        return x


def _eq(x, sr, lo_db, mid_db, hi_db):
    a = _cols(x)
    low = _butter(a, sr, "low", 250)          # banda bassa
    high = _butter(a, sr, "high", 4000)       # banda alta
    mid = a - low - high                      # il resto (banda media)
    g = lambda db: 10 ** (float(db) / 20.0)   # noqa: E731
    return _join(low * g(lo_db) + mid * g(mid_db) + high * g(hi_db), np.asarray(x).ndim == 1)


def _backing(x, sr, width, clarity, punch):
    """Migliora la strumentale: corpi piu' pieni (bassi), aria in alto
    (chiarezza) e stereo piu' largo. Per basi e canzoni intere, non la voce."""
    a = _cols(x).astype(np.float32)
    mono = np.asarray(x).ndim == 1
    p = float(np.clip(punch, 0, 1))
    if p > 0:
        low = _butter(a, sr, "low", 150)
        a = a + low * (10 ** (p * 6.0 / 20.0) - 1.0)
    c = float(np.clip(clarity, 0, 1))
    if c > 0:
        high = _butter(a, sr, "high", 5000)
        a = (a + high * (10 ** (c * 5.0 / 20.0) - 1.0)).astype(np.float32)
    w = float(np.clip(width, 0, 1))
    if w > 0 and a.shape[1] >= 2:
        mid = (a[:, 0] + a[:, 1]) * 0.5
        side = (a[:, 0] - a[:, 1]) * 0.5 * (1.0 + w * 1.2)
        a = a.copy()
        a[:, 0] = mid + side
        a[:, 1] = mid - side
    return _join(a.astype(np.float32), mono)


def _compressor(x, sr, thr_db, ratio, gain_db):
    a = _cols(x).astype(np.float64)
    if a.shape[1] == 0:
        return x
    det = np.sqrt(np.maximum(np.max(a ** 2, axis=1), 0.0))
    win = max(9, int(sr * 0.02)) | 1
    if len(det) > win:
        ker = np.ones(win) / win
        rms = np.sqrt(np.convolve(det ** 2, ker, mode="same") + 1e-12)
    else:
        rms = det + 1e-9
    thr = 10 ** (float(thr_db) / 20.0)
    ratio = max(1.0, float(ratio))
    # guadagno: sopra la soglia il livello esce compresso, sotto resta com'e'
    over = rms > thr
    target = np.where(over, thr * (rms / thr) ** (1.0 / ratio), rms) / np.maximum(rms, 1e-12)
    sm = max(3, int(sr * 0.005)) | 1
    if len(target) > sm:
        target = np.convolve(target, np.ones(sm) / sm, mode="same")
    return _join((a * target[:, None] * (10 ** (float(gain_db) / 20.0))).astype(np.float32),
                 np.asarray(x).ndim == 1)


def _filter_kind(x, sr, kind):
    a = _cols(x)
    if kind == "telephone":
        y = _butter(_butter(a, sr, "high", 300), sr, "low", 3400)
    elif kind == "radio":
        y = _butter(_butter(a, sr, "high", 350), sr, "low", 4500)
    elif kind == "megaphone":
        y = _butter(_butter(a, sr, "high", 600), sr, "low", 2800)
        y = np.tanh(y * 2.2) * 0.8
    else:  # muffled
        y = _butter(a, sr, "low", 700)
    return _join(y.astype(np.float32), np.asarray(x).ndim == 1)


def _distort(x, drive):
    d = float(np.clip(drive, 0, 1))
    wet = np.tanh(np.asarray(x, dtype=np.float32) * (1 + d * 7)) / np.tanh(1 + d * 7)
    return ((1 - d) * x + d * wet).astype(np.float32)


def _robot(x, sr, hz, mix):
    a = _cols(x)
    t = np.arange(a.shape[0], dtype=np.float32) / sr
    ring = np.cos(2 * np.pi * float(hz) * t)[:, None]
    return _join((a * ((1 - float(mix)) + float(mix) * ring)).astype(np.float32), np.asarray(x).ndim == 1)


def _chorus(x, sr, depth, mix):
    a = _cols(x).astype(np.float64)
    n = a.shape[0]
    t = np.arange(n) / sr
    out = a.copy()
    for c in range(a.shape[1]):
        delay_ms = 18 + float(depth) * 14 * np.sin(2 * np.pi * 0.7 * t + c * 1.7)
        pos = np.arange(n) - delay_ms * sr / 1000.0
        wet = np.interp(pos, np.arange(n), a[:, c], left=0.0, right=0.0)
        out[:, c] = (1 - float(mix)) * a[:, c] + float(mix) * wet
    return _join(out.astype(np.float32), np.asarray(x).ndim == 1)


def apply_fx(audio: np.ndarray, sr: int, fx: dict, cancel_event=None, progress_cb=None) -> np.ndarray:
    """Catena completa, nello stesso ordine di BB Live: EQ, filtro, dist, robot,
    chorus, compressore, eco, riverbero. Se il master e' spento: audio intatto."""
    fx = validate_fx(fx)
    x = np.asarray(audio, dtype=np.float32)
    if not fx["on"] or len(x) == 0:
        return x
    stages = [
        ("eq", lambda v: _eq(v, sr, fx["eq"]["lo"], fx["eq"]["mid"], fx["eq"]["hi"]) if fx["eq"]["on"] else v),
        ("backing", lambda v: _backing(v, sr, fx["backing"]["width"], fx["backing"]["clarity"], fx["backing"]["punch"])
         if fx["backing"]["on"] else v),
        ("filt", lambda v: _filter_kind(v, sr, fx["filt"]["kind"]) if fx["filt"]["on"] else v),
        ("dist", lambda v: _distort(v, fx["dist"]["drive"]) if fx["dist"]["on"] else v),
        ("robot", lambda v: _robot(v, sr, fx["robot"]["hz"], fx["robot"]["mix"]) if fx["robot"]["on"] else v),
        ("chorus", lambda v: _chorus(v, sr, fx["chorus"]["depth"], fx["chorus"]["mix"]) if fx["chorus"]["on"] else v),
        ("comp", lambda v: _compressor(v, sr, fx["comp"]["thr"], fx["comp"]["ratio"], fx["comp"]["gain"])
         if fx["comp"]["on"] else v),
        ("echo", lambda v: _echo(v, sr, fx) if fx["echo"]["on"] else v),
        ("rev", lambda v: _reverb(v, sr, fx) if fx["rev"]["on"] else v),
    ]
    names = {"eq": "Equalizzatore", "backing": "Strumentale", "filt": "Filtro", "dist": "Distorsione", "robot": "Robot",
             "chorus": "Chorus", "comp": "Compressore", "echo": "Eco", "rev": "Riverbero"}
    for i, (key, fn) in enumerate(stages):
        if cancel_event is not None and cancel_event.is_set():
            raise _Cancelled()
        if progress_cb:
            progress_cb(i / len(stages) * 0.85, names[key])
        x = fn(x)
    if progress_cb:
        progress_cb(0.92, "Normalizzazione finale")
    from pipeline.dsp import soft_limit
    return soft_limit(np.asarray(x, dtype=np.float32), 0.99)


def _echo(x, sr, fx):
    from pipeline.dsp import echo as _dsp_echo
    e = fx["echo"]
    return np.asarray(_dsp_echo(x, sr, float(e["mix"]), delay_s=float(e["ms"]) / 1000.0,
                                 feedback=float(e["fb"])), dtype=np.float32)


def _reverb(x, sr, fx):
    from pipeline.dsp import simple_reverb
    r = fx["rev"]
    y = np.asarray(simple_reverb(x, sr, amount=float(r["mix"]) * 0.7, room=float(r["size"])), dtype=np.float32)
    tone = float(r["tone"])
    if tone < 0.95:  # tone basso = riverbero piu' scuro (passa-basso sul wet)
        dark = _butter(_cols(y), sr, "low", 800 + tone * 5000)
        y = _join(((1 - tone) * 0.6 * dark + (1 - (1 - tone) * 0.6) * _cols(y)).astype(np.float32),
                  np.asarray(x).ndim == 1)
    return y


# --------------------------------------------------------------------------- #
# lettura / esportazione file
# --------------------------------------------------------------------------- #
def decode_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)
    except Exception:  # noqa: BLE001 - formato che libsndfile non legge (m4a/aac...): passa ffmpeg
        from pipeline.mix import find_ffmpeg
        ff = find_ffmpeg()
        if not ff:
            raise StudioError("non riesco a leggere questo file audio (e ffmpeg manca)")
        tmp = path.with_suffix(".studio_tmp.wav")
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), str(tmp)],
                           capture_output=True, **kw)
        if r.returncode != 0 or not tmp.exists():
            raise StudioError("non riesco a leggere questo file audio")
        try:
            data, sr = sf.read(str(tmp), dtype="float32", always_2d=False)
        finally:
            tmp.unlink(missing_ok=True)
        return np.asarray(data, dtype=np.float32), int(sr)


def export_audio(audio: np.ndarray, sr: int, final_path: Path, fmt: str) -> Path:
    fmt = fmt.lower()
    if fmt in ("wav", "flac", "mp3"):
        from pipeline.mix import _write
        return _write(final_path.with_suffix(""), np.asarray(audio, dtype=np.float32), sr, fmt)
    from pipeline.mix import find_ffmpeg
    ff = find_ffmpeg()
    if not ff:
        raise StudioError("serve ffmpeg per questo formato (l'installer lo include)")
    import soundfile as sf
    tmp = final_path.with_suffix(".tmp.wav")
    sf.write(str(tmp), np.clip(audio, -1, 1), sr, subtype="PCM_16")
    codec = {"m4a": ["-codec:a", "aac", "-b:a", "192k"], "opus": ["-codec:a", "libopus", "-b:a", "192k"]}[fmt]
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), *codec, str(final_path)],
                       capture_output=True, **kw)
    tmp.unlink(missing_ok=True)
    if r.returncode != 0:
        raise StudioError("esportazione non riuscita: " + r.stderr.decode("utf-8", "replace")[-250:].strip())
    return final_path


# --------------------------------------------------------------------------- #
# lavori
# --------------------------------------------------------------------------- #
def _public(job: dict) -> dict:
    return {k: job.get(k) for k in ("id", "source_name", "source_type", "format", "status", "progress",
                                    "message", "file_name", "title", "artist", "cover_id", "look", "created")}


def _save_index() -> None:
    try:
        tmp = INDEX_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps([_public(j) for j in _jobs.values()], ensure_ascii=False, indent=1),
                       encoding="utf-8")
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
        job["file_path"] = str(STUDIO_DIR / job["id"] / (job.get("file_name") or ""))
        if job.get("status") in ("queued", "running"):
            job.update(status="error", progress=0.0, message="Elaborazione interrotta dalla chiusura dell'app.")
        elif job.get("status") == "done" and not Path(job["file_path"]).exists():
            job.update(status="error", message="Il file non c'e' piu' su questo disco.")
        _jobs[job["id"]] = job


_load_index()


def list_jobs() -> list[dict]:
    with _lock:
        return [_public(j) for j in sorted(_jobs.values(), key=lambda j: j.get("created", 0), reverse=True)]


def get_job(job_id: str) -> dict | None:
    job = _jobs.get(job_id)
    return _public(job) if job else None


def job_path(job_id: str) -> Path | None:
    job = _jobs.get(job_id)
    if not job or job.get("status") != "done":
        return None
    p = Path(job.get("file_path") or "")
    return p if p.exists() else None


def start(source_path: Path, source_name: str, fx: dict, fmt: str = "mp3",
          source_type: str = "file", title: str = "", artist: str = "", cover_id: str = "",
          look: str = "") -> dict:
    fmt = (fmt or "mp3").lower().strip()
    if fmt not in FORMATS:
        raise StudioError("formato non valido: scegli mp3, wav, flac, m4a o opus")
    if not Path(source_path).exists():
        raise StudioError("il file di partenza non esiste piu'")
    job = {
        "id": uuid.uuid4().hex[:12],
        "source_name": source_name or Path(source_path).name,
        "source_type": source_type,
        "format": fmt,
        "status": "queued",
        "progress": 0.0,
        "message": "In attesa…",
        "file_name": "",
        "file_path": "",
        "title": (title or "").strip()[:160],
        "artist": (artist or "").strip()[:160],
        "cover_id": cover_id or "",
        "look": look or "",
        "created": time.time(),
        "_cancel": threading.Event(),
        "_source": str(source_path),
        "_fx": validate_fx(fx),
    }
    with _lock:
        _jobs[job["id"]] = job
        _save_index()
    threading.Thread(target=_run, args=(job,), name=f"studio-{job['id']}", daemon=True).start()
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
        _save_index()
    if job is None:
        return False
    if job["status"] in ("queued", "running"):
        job["_cancel"].set()
    shutil.rmtree(STUDIO_DIR / job_id, ignore_errors=True)
    return True


def _set(job: dict, **kw) -> None:
    job.update(kw)
    with _lock:
        _save_index()


def _run(job: dict) -> None:
    cancel_ev: threading.Event = job["_cancel"]
    workdir = STUDIO_DIR / job["id"]
    workdir.mkdir(parents=True, exist_ok=True)
    if not _sema.acquire(timeout=0.01):
        _set(job, message="In attesa di un altro lavoro Studio…")
        _sema.acquire()
    try:
        if cancel_ev.is_set():
            raise _Cancelled()
        _set(job, status="running", progress=0.02, message="Lettura del file…")
        audio, sr = decode_audio(Path(job["_source"]))
        if len(audio) == 0:
            raise StudioError("il file audio e' vuoto")
        _set(job, progress=0.08, message="Applicazione effetti…")

        def cb(frac, label):
            if cancel_ev.is_set():
                raise _Cancelled()
            _set(job, progress=min(0.94, 0.08 + frac), message=f"{label}…")

        out_audio = apply_fx(audio, sr, job["_fx"], cancel_event=cancel_ev, progress_cb=cb)
        if cancel_ev.is_set():
            raise _Cancelled()
        _set(job, progress=0.95, message="Esportazione…")
        import musicdl  # solo per safe_name: un solo posto dove pulire i nomi file
        stem = musicdl.safe_name(job["title"] or Path(job["source_name"]).stem, job["artist"], "Studio")
        final = export_audio(out_audio, sr, workdir / f"{stem}.{job['format']}", job["format"])
        # titolo/artista/copertina dentro il file, come nelle cover della Coda
        if job.get("title") or job.get("artist") or job.get("cover_id"):
            try:
                import streaming
                import coverart
                png = None
                cp = streaming.cover_path(job["cover_id"]) if job.get("cover_id") else None
                if cp is not None:
                    png = cp.read_bytes()
                coverart.decorate(final, seed=job["id"], text=job["title"] or final.stem,
                                  title=job["title"] or final.stem,
                                  artist=job["artist"] or "BlackBone AI", png=png)
            except Exception:  # noqa: BLE001
                pass
        _set(job, status="done", progress=1.0, message="Pronto", file_name=final.name, file_path=str(final))
    except _Cancelled:
        _set(job, status="cancelled", progress=0.0, message="Annullato")
        shutil.rmtree(workdir, ignore_errors=True)
    except StudioError as exc:
        _set(job, status="error", progress=0.0, message=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001
        _set(job, status="error", progress=0.0, message=("Elaborazione non riuscita: " + str(exc))[:300])
    finally:
        # il file caricato per questa elaborazione (storage/studio/_incoming) non serve piu'
        if job.get("source_type") == "file" and "_incoming" in Path(job.get("_source", "")).parts:
            try:
                Path(job["_source"]).unlink(missing_ok=True)
            except OSError:
                pass
        _sema.release()
