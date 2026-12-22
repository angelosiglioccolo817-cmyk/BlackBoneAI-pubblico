"""
Separazione voce/strumentale con Demucs (htdemucs_ft, --two-stems vocals).

- two-stems: Demucs scrive direttamente vocals.wav + no_vocals.wav (niente mixaggio a mano).
- cache su disco: la stessa canzone con gli stessi parametri di separazione non viene
  separata due volte (provare 5 voci diverse sulla stessa canzone = 1 sola separazione).
- progress_cb(frazione 0..1) letto dalle barre tqdm di Demucs.
- cancel_event (threading.Event): se impostato, il processo Demucs viene terminato.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from config import DEMUCS_MODEL, SEPARATED_DIR, CACHE_DIR, DEVICE, STEM_CACHE_MAX

_PCT_RE = re.compile(r"(\d{1,3})%\|")
_DOWNLOAD_RE = re.compile(r"\d[kMG]i?B/s|\d[kMG]/\d")  # barre di download dei checkpoint: da ignorare


class Cancelled(Exception):
    pass


def _n_models(model_name: str) -> int:
    return 4 if model_name.endswith("_ft") else 1  # il "bag" ft mostra 4 barre di fila


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def cache_key(input_path: Path, shifts: int, overlap: float, model: str) -> str:
    # il tag di versione invalida gli stem in cache se l'implementazione del separatore cambia
    tag = "_v2" if model == "mdx23c" else ""
    return f"{file_hash(input_path)}_{model}{tag}_s{shifts}_o{overlap:.2f}"


def cache_size_mb() -> float:
    try:
        return round(sum(p.stat().st_size for p in CACHE_DIR.rglob("*") if p.is_file()) / 1e6, 1)
    except OSError:
        return 0.0


def _prune_cache():
    try:
        entries = [p for p in CACHE_DIR.iterdir() if p.is_dir()]
        if len(entries) <= STEM_CACHE_MAX:
            return
        entries.sort(key=lambda p: p.stat().st_mtime)
        for p in entries[: len(entries) - STEM_CACHE_MAX]:
            shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def separate_track(input_path: Path, job_id: str, progress_cb=None, shifts: int = 1,
                   overlap: float = 0.25, cancel_event=None, model: str | None = None,
                   use_cache: bool = True, device: str | None = None) -> dict:
    """Ritorna {"vocals": path, "instrumental": path, "cached": bool}."""
    input_path = Path(input_path)
    model = model or DEMUCS_MODEL
    key = cache_key(input_path, shifts, overlap, model)
    cached_dir = CACHE_DIR / key
    v, i = cached_dir / "vocals.wav", cached_dir / "instrumental.wav"
    if use_cache and v.exists() and i.exists():
        os.utime(cached_dir, None)  # lo marca come recente
        if progress_cb:
            progress_cb(1.0)
        return {"vocals": str(v), "instrumental": str(i), "cached": True}

    out_dir = SEPARATED_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # separatore MDX23C (ONNX): alternativa a Demucs, piu' lenta ma diversa
    if model == "mdx23c":
        from pipeline.separate_mdx import separate_mdx, available as mdx_available
        if not mdx_available():
            raise RuntimeError("Il modello MDX23C non e' installato (backend/models/mdx).")
        try:
            res = separate_mdx(input_path, job_id, out_dir, progress_cb=progress_cb,
                               cancel_event=cancel_event)
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        v, i = Path(res["vocals"]), Path(res["instrumental"])
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            progress_cb(1.0)
        return {"vocals": str(cached_dir / "vocals.wav"),
                "instrumental": str(cached_dir / "instrumental.wav"), "cached": False}

    venv_py = Path(__file__).resolve().parents[2] / "venv" / "Scripts" / "python.exe"
    python_exe = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [
        python_exe, "-m", "demucs.separate",  # lo stesso Python (venv) che sta girando
        "-n", model, "-d", device or DEVICE,
        "--two-stems", "vocals",
        "--shifts", str(int(shifts)),
        "--overlap", f"{float(overlap):.2f}",
        "--out", str(out_dir),
        str(input_path),
    ]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW: niente finestra console
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **kwargs)

    # con shifts=N Demucs ripete la barra N volte per ciascun modello del bag
    n_bars = _n_models(model) * max(1, int(shifts))
    model_idx, last_pct, buf, tail = 0, -1, "", ""
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled()
            chunk = proc.stdout.read1(4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="replace")
            tail = (tail + text)[-6000:]
            buf += text
            parts = re.split(r"[\r\n]", buf)
            buf = parts.pop()
            for seg in parts:
                m = _PCT_RE.search(seg)
                if not m or _DOWNLOAD_RE.search(seg):
                    continue
                pct = int(m.group(1))
                if pct < last_pct - 30 and model_idx < n_bars - 1:
                    model_idx += 1
                last_pct = pct
                if progress_cb:
                    progress_cb(min(1.0, (model_idx + pct / 100) / n_bars))
        proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        shutil.rmtree(out_dir, ignore_errors=True)
        raise

    if proc.returncode != 0:
        raise RuntimeError(f"Demucs fallito: {tail}")

    stem_dir = out_dir / model / input_path.stem
    vocals, rest = stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"
    if not vocals.exists() or not rest.exists():
        raise RuntimeError(f"Demucs non ha prodotto i file attesi in {stem_dir}")

    if cached_dir.exists():
        shutil.rmtree(cached_dir, ignore_errors=True)  # use_cache=False: rigenera
    cached_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(vocals), str(v))
    shutil.move(str(rest), str(i))
    shutil.rmtree(out_dir, ignore_errors=True)
    _prune_cache()
    if progress_cb:
        progress_cb(1.0)
    return {"vocals": str(v), "instrumental": str(i), "cached": False}
