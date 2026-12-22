"""
Separazione voce/strumentale con Demucs (htdemucs_ft, --two-stems vocals).

- two-stems: Demucs scrive direttamente vocals.wav + no_vocals.wav (niente mixaggio a mano).
- cache su disco: la stessa canzone con gli stessi parametri di separazione non viene
  separata due volte (provare 5 voci diverse sulla stessa canzone = 1 sola separazione).
- progress_cb(frazione 0..1) letto dalle barre tqdm di Demucs.
- cancel_event (threading.Event): se impostato, il processo Demucs viene terminato.
"""
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import time
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from config import DEMUCS_MODEL, SEPARATED_DIR, CACHE_DIR, DEVICE, STEM_CACHE_MAX
from pipeline.model_cache import audio_separator_model_dir, model_cache_lock

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_WORKER = Path(__file__).parent / "separate_worker.py"

# fine-tuning models (U-Net spectrogram) --------------------------------------
_FT_MODEL_CACHE: dict[str, tuple] = {}


def _load_ft_model(model_name: str):
    """Carica un modello di fine-tuning U-Net da models/separation/<nome>.pt."""
    if model_name in _FT_MODEL_CACHE:
        return _FT_MODEL_CACHE[model_name]
    from separation_trainer import SeparationUNet, TrainConfig
    ckpt_path = config.MODELS_DIR / "separation" / f"{model_name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Modello fine-tuning non trovato: {ckpt_path}")
    # leggi config salvata se presente
    cfg = TrainConfig()
    run_dir = None
    # cerca la run corrispondente
    import glob as _glob
    for rd in (config.STORAGE_DIR / "separation_training").glob("*"):
        if rd.is_dir() and (rd / "runs" / rd.name / "config.json").exists():
            try:
                import json as _json
                rcfg = _json.loads((rd / "runs" / rd.name / "config.json").read_text())
                if rcfg.get("run_name") == model_name:
                    cfg = TrainConfig(**rcfg)
                    run_dir = rd
                    break
            except Exception:
                pass
    model = SeparationUNet(in_ch=1, base_ch=cfg.channels, depth=cfg.depth, num_stems=cfg.num_stems)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    model.to(config.DEVICE)
    info = {"model": model, "cfg": cfg, "sr": cfg.sample_rate, "n_fft": cfg.n_fft, "hop": cfg.hop,
            "win": cfg.win, "segment_sec": cfg.segment_sec, "target_stem": cfg.target_stem,
            "device": config.DEVICE}
    _FT_MODEL_CACHE[model_name] = info
    return info


def _stft_mag_phase(audio: np.ndarray, n_fft: int, hop: int, win: int):
    """STFT restituisce magnitude e phase."""
    window = np.hanning(win)
    # padding per centro
    padded = np.pad(audio, n_fft // 2)
    n_frames = 1 + (len(padded) - n_fft) // hop
    mags = []
    phases = []
    for i in range(n_frames):
        frame = padded[i * hop: i * hop + n_fft] * window
        spec = np.fft.rfft(frame, n=n_fft)
        mags.append(np.abs(spec))
        phases.append(np.angle(spec))
    mag = np.stack(mags, axis=0).astype(np.float32)  # (T, F)
    phase = np.stack(phases, axis=0).astype(np.float32)
    return mag.T, phase.T  # (F, T)


def _istft(mag: np.ndarray, phase: np.ndarray, n_fft: int, hop: int, win: int, n_samples: int):
    """iSTFT con sovrapposizione-add."""
    window = np.hanning(win)
    F, T = mag.shape
    spec = mag * np.exp(1j * phase)
    out = np.zeros(n_samples + n_fft, dtype=np.float64)
    wsum = np.zeros(n_samples + n_fft, dtype=np.float64)
    for t in range(T):
        start = t * hop
        frame = np.fft.irfft(spec[:, t], n=n_fft) * window
        out[start:start + n_fft] += frame
        wsum[start:start + n_fft] += window ** 2
    wsum[wsum < 1e-8] = 1e-8
    out = out / wsum
    return out[n_fft // 2: n_fft // 2 + n_samples]


def _separate_ft(input_path: Path, out_dir: Path, model_name: str, progress_cb=None, cancel_event=None):
    """Separazione usando un modello U-Net di fine-tuning."""
    info = _load_ft_model(model_name)
    model = info["model"]
    cfg = info["cfg"]
    sr = info["sr"]
    n_fft = info["n_fft"]
    hop = info["hop"]
    win = info["win"]
    segment_sec = info["segment_sec"]
    target_stem = info["target_stem"]
    device = info["device"]

    import soundfile as sf
    import numpy as np

    audio, file_sr = sf.read(str(input_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    n_samples = len(audio)

    seg_samples = int(segment_sec * sr)
    seg_hop = max(1, int(seg_samples * 0.5))  # 50% overlap

    vocals_acc = np.zeros(n_samples, dtype=np.float64)
    inst_acc = np.zeros(n_samples, dtype=np.float64)
    wsum = np.zeros(n_samples, dtype=np.float64)

    n_seg = max(1, int(math.ceil((n_samples - seg_samples) / seg_hop)) + 1) if n_samples > seg_samples else 1
    if n_samples <= seg_samples:
        seg_starts = [0]
    else:
        seg_starts = list(range(0, max(1, n_samples - seg_samples + 1), seg_hop))
        if seg_starts[-1] + seg_samples < n_samples:
            seg_starts.append(max(0, n_samples - seg_samples))

    with torch.no_grad():
        for si, start in enumerate(seg_starts):
            if cancel_event and cancel_event.is_set():
                raise Cancelled()
            end = min(start + seg_samples, n_samples)
            seg = audio[start:end]
            if len(seg) < sr * 0.5:
                continue
            # pad se troppo corto
            if len(seg) < seg_samples:
                seg = np.pad(seg, (0, seg_samples - len(seg)))
            mag, phase = _stft_mag_phase(seg, n_fft, hop, win)
            mag_t = torch.from_numpy(mag[None, None, :, :]).to(device)  # (1,1,F,T)
            masks = model(mag_t)  # (1, num_stems, F, T)
            voc_mask = masks[0, target_stem].cpu().numpy()  # (F,T)
            # applica maschera
            voc_mag = mag * voc_mask
            inst_mag = mag * (1.0 - voc_mask)
            # ricostruisci con phase originale del mix
            voc_seg = _istft(voc_mag, phase, n_fft, hop, win, len(seg))
            inst_seg = _istft(inst_mag, phase, n_fft, hop, win, len(seg))
            # trim al segmento effettivo
            actual_len = end - start
            voc_seg = voc_seg[:actual_len]
            inst_seg = inst_seg[:actual_len]
            # finestra di Hann per overlap-add
            win_env = np.hanning(actual_len)
            vocals_acc[start:end] += voc_seg * win_env
            inst_acc[start:end] += inst_seg * win_env
            wsum[start:end] += win_env
            if progress_cb:
                try:
                    progress_cb(min(1.0, (si + 1) / max(1, len(seg_starts))), "Sto separando con il modello fine-tuning")
                except Exception:
                    pass

    wsum[wsum < 1e-8] = 1e-8
    vocals_acc = vocals_acc / wsum
    inst_acc = inst_acc / wsum

    v_out = out_dir / "vocals.wav"
    i_out = out_dir / "instrumental.wav"
    sf.write(str(v_out), vocals_acc.astype(np.float32), sr)
    sf.write(str(i_out), inst_acc.astype(np.float32), sr)
    return {"vocals": str(v_out), "instrumental": str(i_out)}


_PCT_RE = re.compile(r"(\d{1,3})%\|")
_DOWNLOAD_RE = re.compile(r"\d[kMG]i?B/s|\d[kMG]/\d")  # barre di download dei checkpoint: da ignorare
_LEAD_BACKING_LOCK = threading.Lock()
_LEAD_BACKING_MODEL = "UVR-BVE-4B_SN-44100-1.pth"
_LEAD_BACKING_MIN_BYTES = 200_000_000


class Cancelled(Exception):
    pass


def _clean_tail(tail: str, max_chars: int = 1800) -> str:
    """Toglie dall'output di Demucs le barre di avanzamento: restano gli errori veri (traceback, CUDA, memoria)."""
    lines = []
    for seg in re.split(r"[\r\n]", tail):
        seg = seg.strip()
        if seg and not _PCT_RE.search(seg):
            lines.append(seg)
    return "\n".join(lines)[-max_chars:]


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
    ignores_demucs_settings = model in ("uvr_mdx_net_voc_ft", "bs_roformer", "mel_band_roformer", "ensemble_bs_mel", "ensemble_mel_mdx")
    s_eff = 0 if ignores_demucs_settings else int(shifts)
    o_eff = 0.0 if ignores_demucs_settings else float(overlap)
    tag = "_v3" if model in ("bs_roformer", "mel_band_roformer", "ensemble_bs_mel", "ensemble_all", "ensemble_mel_mdx") else (
        "_v1" if model == "uvr_mdx_net_voc_ft" else
        "_v2" if model == "mdx23c" else ""
    )
    return f"{file_hash(input_path)}_{model}{tag}_s{s_eff}_o{o_eff:.2f}"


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


def _separate_audio_separator(input_path: Path, out_dir: Path, model_filename: str, progress_cb=None):
    try:
        from audio_separator.separator import Separator
    except Exception as e:
        raise RuntimeError(f"audio-separator non installato o non disponibile: {e}. Installa audio-separator per usare questo modello.")
    try:
        if progress_cb:
            try: progress_cb(0.01, "Sto isolando la voce - Caricamento modello")
            except Exception: progress_cb(0.01)
        sep = Separator(model_file_dir=str(audio_separator_model_dir()), output_dir=str(out_dir))
        with model_cache_lock():
            # Prova prima con il nome richiesto, se fallisce prova a cercare un modello roformer compatibile
            try:
                sep.load_model(model_filename=model_filename)
            except Exception:
                if "roform" not in model_filename.lower():
                    raise
                try:
                    models = sep.list_supported_model_files()
                    cand = None
                    for m in models:
                        name = m.get('filename') if isinstance(m, dict) else getattr(m, 'filename', '')
                        if not name:
                            continue
                        nlow = str(name).lower()
                        if 'bs_roformer' in model_filename.lower() and 'bs' in nlow and 'roform' in nlow:
                            cand = name
                            break
                        if 'mel' in model_filename.lower() and 'mel' in nlow and 'roform' in nlow:
                            cand = name
                            break
                        if 'roform' in nlow and cand is None:
                            cand = name
                    if cand:
                        sep.load_model(model_filename=cand)
                    else:
                        raise
                except Exception:
                    raise
        if progress_cb:
            try: progress_cb(0.05, "Sto isolando la voce - Separazione")
            except Exception: progress_cb(0.05)
        out_files = sep.separate(str(input_path))
        if progress_cb:
            try: progress_cb(0.9, "Sto isolando la voce - Finalizzazione")
            except Exception: progress_cb(0.9)

        found = []
        if out_files:
            for f in out_files:
                p = Path(f)
                if not p.is_absolute():
                    p = out_dir / p.name
                if p.exists():
                    found.append(p)
        if len(found) < 2:
            found = list(out_dir.glob("*.wav"))
            found = [p for p in found if p.is_file()]

        if not found:
            raise RuntimeError(f"Nessun file WAV prodotto da audio-separator in {out_dir}")

        vocals_p = None
        inst_p = None
        for fp in found:
            s = fp.stem.lower()
            if vocals_p is None and "voc" in s and "inst" not in s and "no_voc" not in s and "instrumental" not in s:
                vocals_p = fp
                continue
            if inst_p is None and ("inst" in s or "no_voc" in s or "instrumental" in s or "accomp" in s):
                inst_p = fp
                continue

        if len(found) == 2 and (vocals_p is None or inst_p is None):
            p1, p2 = found[0], found[1]
            s1, s2 = p1.stem.lower(), p2.stem.lower()
            if "voc" in s2 and "voc" not in s1:
                vocals_p, inst_p = p2, p1
            elif "voc" in s1 and "voc" not in s2:
                vocals_p, inst_p = p1, p2
            else:
                vocals_p, inst_p = p1, p2

        if vocals_p is None:
            for fp in found:
                if fp == inst_p:
                    continue
                vocals_p = fp
                break
        if inst_p is None:
            for fp in found:
                if fp == vocals_p:
                    continue
                inst_p = fp
                break

        if not vocals_p or not vocals_p.exists():
            raise RuntimeError(f"Impossibile individuare traccia vocale. File trovati: {[p.name for p in found]}")
        if not inst_p or not inst_p.exists():
            raise RuntimeError(f"Impossibile individuare traccia strumentale. File trovati: {[p.name for p in found]}")

        v_out = out_dir / "vocals.wav"
        i_out = out_dir / "instrumental.wav"
        if vocals_p.resolve() != v_out.resolve():
            if v_out.exists():
                v_out.unlink()
            shutil.move(str(vocals_p), str(v_out))
        if inst_p.resolve() != i_out.resolve():
            if i_out.exists():
                i_out.unlink()
            shutil.move(str(inst_p), str(i_out))
        if progress_cb:
            try: progress_cb(0.95, "Sto isolando la voce - Completamento")
            except Exception: progress_cb(0.95)
        return {"vocals": str(v_out), "instrumental": str(i_out)}
    except BaseException:
        raise


def split_lead_backing_vocals(input_path: Path, job_id: str, progress_cb=None, cancel_event=None) -> dict:
    """Divide uno stem vocale in voce principale e residuo/cori usando UVR BVE."""
    input_path = Path(input_path)
    model_dir = audio_separator_model_dir()
    model_path = model_dir / _LEAD_BACKING_MODEL
    if not model_path.is_file() or model_path.stat().st_size < _LEAD_BACKING_MIN_BYTES:
        raise RuntimeError(
            "Il modello UVR BVE non e' installato. Scarica 'UVR BVE (voce principale / cori)' "
            "e 'BS-Roformer (audio-separator)' dalla scheda Scarica."
        )

    cache_dir = CACHE_DIR / f"{file_hash(input_path)}_lead_backing_bve_v2"
    lead_cache, backing_cache = cache_dir / "lead.wav", cache_dir / "backing.wav"
    with _LEAD_BACKING_LOCK:
        if lead_cache.is_file() and backing_cache.is_file():
            os.utime(cache_dir, None)
            if progress_cb:
                progress_cb(1.0, "Separazione voce principale/cori recuperata dalla cache")
            return {"lead": str(lead_cache), "backing": str(backing_cache), "cached": True}

        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled()
        if progress_cb:
            progress_cb(0.05, "Caricamento UVR BVE (voce principale/cori)")
        try:
            from audio_separator.separator import Separator
        except ImportError as exc:
            raise RuntimeError(
                "Per separare voce principale e cori serve audio-separator. Installalo dalla scheda Scarica."
            ) from exc

        work_dir = SEPARATED_DIR / job_id / "lead_backing"
        work_dir.mkdir(parents=True, exist_ok=True)
        separator = Separator(model_file_dir=str(model_dir), output_dir=str(work_dir), use_autocast=True)
        with model_cache_lock():
            separator.load_model(model_filename=_LEAD_BACKING_MODEL)
        if progress_cb:
            progress_cb(0.2, "Analisi sperimentale di voce principale e cori")
        outputs = separator.separate(str(input_path))
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled()

        found = []
        for name in outputs or []:
            path = Path(name)
            if not path.is_absolute():
                path = work_dir / path.name
            if path.is_file():
                found.append(path)
        if len(found) < 2:
            found = [path for path in work_dir.glob("*.wav") if path.is_file()]
        if len(found) != 2:
            raise RuntimeError(
                f"UVR BVE doveva produrre due tracce, ma ne ha trovate {len(found)}: "
                f"{[path.name for path in found]}"
            )

        def stem_role(path: Path) -> str:
            name = path.stem.lower().replace("-", "_").replace(" ", "_")
            if "instrumental" in name or "no_voc" in name or "lead" in name or "primary" in name:
                return "lead"
            if "backing" in name or "vocal" in name or "secondary" in name:
                return "backing"
            return ""

        roles = {role: path for path in found if (role := stem_role(path))}
        if len(roles) != 2:
            raise RuntimeError(
                "Impossibile identificare con certezza la traccia lead e quella cori prodotte da UVR BVE: "
                f"{[path.name for path in found]}"
            )
        lead_path, backing_path = roles["lead"], roles["backing"]
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lead_path, lead_cache)
        shutil.copy2(backing_path, backing_cache)
        _prune_cache()
        if progress_cb:
            progress_cb(1.0, "Tracce voce principale/cori pronte")
        return {"lead": str(lead_cache), "backing": str(backing_cache), "cached": False}


def _as_model_ok(name: str) -> bool:
    """Verifica che il file del modello audio-separator sia valido."""
    import torch
    model_dir = audio_separator_model_dir()
    p = model_dir / name
    if not p.exists() or p.stat().st_size < 1_000_000:
        return False
    try:
        torch.load(str(p), map_location="cpu")
        return True
    except Exception:
        return False


def _ensemble_bs_mel(input_path: Path, out_dir: Path, progress_cb=None, job_id: str = None, cancel_event=None):
    """Ensemble BS-RoFormer + Demucs htdemucs_ft (50/50). Fallback a solo Demucs se BS corrotto."""
    try:
        import numpy as np
        import soundfile as sf
    except Exception as e:
        raise RuntimeError(f"numpy/soundfile necessari: {e}")

    use_bs = _as_model_ok("model_bs_roformer_ep_317_sdr_12.9755.ckpt")

    if use_bs:
        # BS-RoFormer (chunked)
        if progress_cb:
            try: progress_cb(0.02, "Sto isolando la voce - BS-RoFormer (chunked)")
            except Exception: progress_cb(0.02)
        from pipeline.separate_chunked import separate_chunked
        def _bs_cb(f, *a):
            if progress_cb:
                try: progress_cb(0.02 + f * 0.48, "Sto isolando la voce - BS-RoFormer chunked")
                except Exception: pass
        try:
            res_bs = separate_chunked(
                input_path, job_id or "ens", progress_cb=_bs_cb, model="bs_roformer",
                chunk_sec=15, overlap_sec=0, cancel_event=cancel_event,
            )
            v_bs = Path(res_bs["vocals"]); i_bs = Path(res_bs["instrumental"])
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled() from exc
            use_bs = False

    # Demucs htdemucs_ft
    tmp3 = out_dir / "_ens_demucs"
    tmp3.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        try: progress_cb(0.50, "Sto isolando la voce - Demucs htdemucs_ft")
        except Exception: progress_cb(0.50)
    import subprocess
    venv_py = Path(__file__).resolve().parents[2] / "venv" / "Scripts" / "python.exe"
    python_exe = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [
        python_exe, "-m", "demucs.separate",
        "-n", "htdemucs_ft", "-d", "cuda:0",
        "--two-stems", "vocals",
        "--shifts", "1",
        "--overlap", "0.25",
        "--out", str(tmp3),
        str(input_path),
    ]
    env_d = os.environ.copy()
    env_d["CUDA_VISIBLE_DEVICES"] = "0"
    env_d["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_d, **({"creationflags": 0x08000000} if os.name == "nt" else {}))
    try:
        out, _ = proc.communicate(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise RuntimeError("Demucs htdemucs_ft timeout")
    if proc.returncode != 0:
        detail = out.decode("utf-8", errors="replace")[-500:] if out else "nessun output"
        raise RuntimeError(f"Demucs htdemucs_ft fallito: {detail}")
    stem_dir = tmp3 / "htdemucs_ft" / Path(input_path).stem
    v_demucs = stem_dir / "vocals.wav"
    i_demucs = stem_dir / "no_vocals.wav"
    if not v_demucs.exists() or not i_demucs.exists():
        found_v = list(tmp3.rglob("vocals.wav"))
        found_i = list(tmp3.rglob("no_vocals.wav"))
        if found_v and found_i:
            v_demucs, i_demucs = found_v[0], found_i[0]
        else:
            raise RuntimeError(f"File Demucs mancanti in {tmp3}")

    if progress_cb:
        try: progress_cb(0.80, "Sto isolando la voce - Mix finale")
        except Exception: progress_cb(0.80)

    if use_bs:
        v_bs_a, sr = sf.read(str(v_bs))
        i_bs_a, _ = sf.read(str(i_bs))
        v_dem_a, _ = sf.read(str(v_demucs))
        i_dem_a, _ = sf.read(str(i_demucs))

        if v_bs_a.ndim > 1: v_bs_a = v_bs_a.mean(axis=1)
        if i_bs_a.ndim > 1: i_bs_a = i_bs_a.mean(axis=1)
        if v_dem_a.ndim > 1: v_dem_a = v_dem_a.mean(axis=1)
        if i_dem_a.ndim > 1: i_dem_a = i_dem_a.mean(axis=1)

        if sr != 44100:
            import librosa
            v_dem_a = librosa.resample(v_dem_a, orig_sr=44100, target_sr=sr)
            i_dem_a = librosa.resample(i_dem_a, orig_sr=44100, target_sr=sr)

        m = min(len(v_bs_a), len(v_dem_a), len(i_bs_a), len(i_dem_a))
        v_bs_a, v_dem_a = v_bs_a[:m], v_dem_a[:m]
        i_bs_a, i_dem_a = i_bs_a[:m], i_dem_a[:m]
        v_ens = (0.5*v_bs_a + 0.5*v_dem_a).astype(np.float32)
        i_ens = (0.5*i_bs_a + 0.5*i_dem_a).astype(np.float32)
    else:
        # Solo Demucs
        v_dem_a, sr = sf.read(str(v_demucs))
        i_dem_a, _ = sf.read(str(i_demucs))
        if v_dem_a.ndim > 1: v_dem_a = v_dem_a.mean(axis=1)
        if i_dem_a.ndim > 1: i_dem_a = i_dem_a.mean(axis=1)
        v_ens = v_dem_a.astype(np.float32)
        i_ens = i_dem_a.astype(np.float32)

    v_out = out_dir / "vocals.wav"
    i_out = out_dir / "instrumental.wav"
    sf.write(str(v_out), v_ens, sr)
    sf.write(str(i_out), i_ens, sr)
    shutil.rmtree(tmp3, ignore_errors=True)
    if progress_cb:
        try: progress_cb(0.95, "Sto isolando la voce - Completato")
        except Exception: progress_cb(0.95)
    return {"vocals": str(v_out), "instrumental": str(i_out)}


def _ensemble_mel_mdx(input_path: Path, out_dir: Path, progress_cb=None, job_id: str = None, cancel_event=None):
    """Ensemble BS-RoFormer + Demucs htdemucs_ft (50/50)."""
    try:
        import numpy as np
        import soundfile as sf
    except Exception as e:
        raise RuntimeError(f"numpy/soundfile necessari: {e}")

    # BS-RoFormer (chunked) - solo se il modello e' valido
    use_bs = _as_model_ok("model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    if use_bs:
        if progress_cb:
            try: progress_cb(0.02, "Sto isolando la voce - BS-RoFormer (chunked)")
            except Exception: progress_cb(0.02)
        from pipeline.separate_chunked import separate_chunked
        def _bs_cb(f, *a):
            if progress_cb:
                try: progress_cb(0.02 + f * 0.48, "Sto isolando la voce - BS-RoFormer chunked")
                except Exception: pass
        try:
            res_bs = separate_chunked(
                input_path, job_id or "ens", progress_cb=_bs_cb, model="bs_roformer",
                chunk_sec=15, overlap_sec=0, cancel_event=cancel_event,
            )
            v_bs = Path(res_bs["vocals"]); i_bs = Path(res_bs["instrumental"])
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled() from exc
            use_bs = False
            if progress_cb:
                try: progress_cb(0.50, "Sto isolando la voce - BS-RoFormer non disponibile, solo Demucs")
                except Exception: pass

    # Demucs htdemucs_ft
    tmp3 = out_dir / "_ens_demucs"
    tmp3.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        try: progress_cb(0.50, "Sto isolando la voce - Demucs htdemucs_ft")
        except Exception: progress_cb(0.50)
    import subprocess
    venv_py = Path(__file__).resolve().parents[2] / "venv" / "Scripts" / "python.exe"
    python_exe = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [
        python_exe, "-m", "demucs.separate",
        "-n", "htdemucs_ft", "-d", "cuda:0",
        "--two-stems", "vocals",
        "--shifts", "1",
        "--overlap", "0.25",
        "--out", str(tmp3),
        str(input_path),
    ]
    env_d = os.environ.copy()
    env_d["CUDA_VISIBLE_DEVICES"] = "0"
    env_d["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_d, **({"creationflags": 0x08000000} if os.name == "nt" else {}))
    try:
        out, _ = proc.communicate(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise RuntimeError("Demucs htdemucs_ft timeout")
    if proc.returncode != 0:
        detail = out.decode("utf-8", errors="replace")[-500:] if out else "nessun output"
        raise RuntimeError(f"Demucs htdemucs_ft fallito: {detail}")
    stem_dir = tmp3 / "htdemucs_ft" / Path(input_path).stem
    v_demucs = stem_dir / "vocals.wav"
    i_demucs = stem_dir / "no_vocals.wav"
    if not v_demucs.exists() or not i_demucs.exists():
        found_v = list(tmp3.rglob("vocals.wav"))
        found_i = list(tmp3.rglob("no_vocals.wav"))
        if found_v and found_i:
            v_demucs, i_demucs = found_v[0], found_i[0]
        else:
            raise RuntimeError(f"File Demucs mancanti in {tmp3}")

    if progress_cb:
        try: progress_cb(0.80, "Sto isolando la voce - Mix finale 50/50")
        except Exception: progress_cb(0.80)

    if use_bs:
        v_bs_a, sr = sf.read(str(v_bs))
        i_bs_a, _ = sf.read(str(i_bs))
        v_dem_a, _ = sf.read(str(v_demucs))
        i_dem_a, _ = sf.read(str(i_demucs))

        if v_bs_a.ndim > 1: v_bs_a = v_bs_a.mean(axis=1)
        if i_bs_a.ndim > 1: i_bs_a = i_bs_a.mean(axis=1)
        if v_dem_a.ndim > 1: v_dem_a = v_dem_a.mean(axis=1)
        if i_dem_a.ndim > 1: i_dem_a = i_dem_a.mean(axis=1)

        if sr != 44100:
            import librosa
            v_dem_a = librosa.resample(v_dem_a, orig_sr=44100, target_sr=sr)
            i_dem_a = librosa.resample(i_dem_a, orig_sr=44100, target_sr=sr)

        m = min(len(v_bs_a), len(v_dem_a), len(i_bs_a), len(i_dem_a))
        v_bs_a, v_dem_a = v_bs_a[:m], v_dem_a[:m]
        i_bs_a, i_dem_a = i_bs_a[:m], i_dem_a[:m]
        v_ens = (0.5*v_bs_a + 0.5*v_dem_a).astype(np.float32)
        i_ens = (0.5*i_bs_a + 0.5*i_dem_a).astype(np.float32)
    else:
        # Solo Demucs
        v_dem_a, sr = sf.read(str(v_demucs))
        i_dem_a, _ = sf.read(str(i_demucs))
        if v_dem_a.ndim > 1: v_dem_a = v_dem_a.mean(axis=1)
        if i_dem_a.ndim > 1: i_dem_a = i_dem_a.mean(axis=1)
        v_ens = v_dem_a.astype(np.float32)
        i_ens = i_dem_a.astype(np.float32)
    v_out = out_dir / "vocals.wav"
    i_out = out_dir / "instrumental.wav"
    sf.write(str(v_out), v_ens, sr)
    sf.write(str(i_out), i_ens, sr)
    shutil.rmtree(tmp3, ignore_errors=True)
    if progress_cb:
        try: progress_cb(0.95, "Sto isolando la voce - Completato")
        except Exception: progress_cb(0.95)
    return {"vocals": str(v_out), "instrumental": str(i_out)}


def _ensemble_all(
    input_path: Path,
    job_id: str,
    out_dir: Path,
    progress_cb=None,
    shifts: int = 1,
    overlap: float = 0.25,
    device: str | None = None,
    cancel_event=None,
):
    try:
        import numpy as np
        import soundfile as sf
    except Exception as e:
        raise RuntimeError(f"numpy/soundfile necessari per ensemble: {e}")

    if torch.cuda.device_count() >= 2:
        # BS-RoFormer chunked
        if progress_cb:
            try: progress_cb(0.02, "Sto isolando la voce - BS-RoFormer (chunked)")
            except Exception: progress_cb(0.02)
        from pipeline.separate_chunked import separate_chunked
        def _bs_cb(f, *a):
            if progress_cb:
                try:
                    message = next(
                        (value.strip() for value in a if isinstance(value, str) and value.strip()),
                        "Sto isolando la voce - BS-RoFormer chunked",
                    )
                    progress_cb(0.02 + f * 0.28, message)
                except Exception: pass
        res_bs = separate_chunked(
            input_path,
            job_id or "ens",
            progress_cb=_bs_cb,
            model="bs_roformer",
            chunk_sec=15,
            overlap_sec=2,
            cancel_event=cancel_event,
        )
        v1 = Path(res_bs["vocals"]); i1 = Path(res_bs["instrumental"])

        # Demucs htdemucs_ft
        tmp3 = out_dir / "_ens_demucs"
        tmp3.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            try: progress_cb(0.58, "Sto isolando la voce - Demucs htdemucs_ft")
            except Exception: progress_cb(0.58)
        venv_py = Path(__file__).resolve().parents[2] / "venv" / "Scripts" / "python.exe"
        python_exe = str(venv_py) if venv_py.exists() else sys.executable
        cmd = [
            python_exe, "-m", "demucs.separate",
            "-n", "htdemucs_ft", "-d", "cuda:0",
            "--two-stems", "vocals",
            "--shifts", str(max(1, int(shifts))),
            "--overlap", f"{float(overlap):.2f}",
            "--out", str(tmp3),
            str(input_path),
        ]
        env_d = os.environ.copy()
        env_d["CUDA_VISIBLE_DEVICES"] = "0"
        env_d["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_d, **({"creationflags": 0x08000000} if os.name == "nt" else {}))
        try:
            out, _ = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            raise RuntimeError("Demucs htdemucs_ft timeout nell'ensemble ALL")
        if proc.returncode != 0:
            detail = out.decode("utf-8", errors="replace")[-1000:] if out else "nessun output"
            raise RuntimeError(f"Demucs htdemucs_ft fallito (rc={proc.returncode}) nell'ensemble ALL: {detail}")
        stem_dir = tmp3 / "htdemucs_ft" / Path(input_path).stem
        v3, i3 = stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"
        if not v3.exists() or not i3.exists():
            raise RuntimeError("File Demucs mancanti nell'ensemble ALL")

        if progress_cb:
            try: progress_cb(0.78, "Sto isolando la voce - Mix finale 50/50")
            except Exception: progress_cb(0.78)

        v1a, sr1 = sf.read(str(v1)); i1a,_ = sf.read(str(i1))
        v3a, sr3 = sf.read(str(v3)); i3a,_ = sf.read(str(i3))
        if v1a.ndim > 1: v1a = v1a.mean(axis=1)
        if i1a.ndim > 1: i1a = i1a.mean(axis=1)
        if v3a.ndim > 1: v3a = v3a.mean(axis=1)
        if i3a.ndim > 1: i3a = i3a.mean(axis=1)
        sr = sr1
        minv = min(len(v1a), len(v3a))
        mini = min(len(i1a), len(i3a))
        v1a,v3a = v1a[:minv],v3a[:minv]
        i1a,i3a = i1a[:mini],i3a[:mini]
        w1,w3 = 0.5,0.5
        v_ens = (w1*v1a+w3*v3a).astype(np.float32)
        i_ens = (w1*i1a+w3*i3a).astype(np.float32)
        v_out = out_dir / "vocals.wav"; i_out = out_dir / "instrumental.wav"
        sf.write(str(v_out), v_ens, sr); sf.write(str(i_out), i_ens, sr)
        shutil.rmtree(tmp3, ignore_errors=True)
        if progress_cb:
            try: progress_cb(0.95, "Sto isolando la voce - Completato")
            except Exception: progress_cb(0.95)
        return {"vocals": str(v_out), "instrumental": str(i_out)}


def separate_track(input_path: Path, job_id: str, progress_cb=None, shifts: int = 1,
                   overlap: float = 0.25, cancel_event=None, model: str | None = None,
                   use_cache: bool = True, device: str | None = None) -> dict:
    """Ritorna {"vocals": path, "instrumental": path, "cached": bool}."""
    input_path = Path(input_path)
    model = model or DEMUCS_MODEL
    # Per audio-separator e ensemble i parametri shifts/overlap di Demucs non servono
    if model in ("uvr_mdx_net_voc_ft", "bs_roformer", "mel_band_roformer", "ensemble_bs_mel", "ensemble_mel_mdx"):
        shifts_eff = 0
        overlap_eff = 0.0
    else:
        shifts_eff = int(shifts)
        overlap_eff = float(overlap)

    # fine-tuning model (U-Net spectrogram) -> percorso dedicato
    if model.startswith("ft_"):
        out_dir = SEPARATED_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = _separate_ft(input_path, out_dir, model, progress_cb=progress_cb,
                               cancel_event=cancel_event)
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        return {"vocals": res["vocals"], "instrumental": res["instrumental"], "cached": False}

    key = cache_key(input_path, shifts_eff, overlap_eff, model)
    cached_dir = CACHE_DIR / key
    v, i = cached_dir / "vocals.wav", cached_dir / "instrumental.wav"
    if use_cache and v.exists() and i.exists():
        os.utime(cached_dir, None)
        if progress_cb:
            try: progress_cb(1.0, "Sto isolando la voce - Completato (cache)")
            except Exception: progress_cb(1.0)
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
            try: progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception: progress_cb(1.0)
        return {"vocals": str(cached_dir / "vocals.wav"),
                "instrumental": str(cached_dir / "instrumental.wav"), "cached": False}

    if model == "uvr_mdx_net_voc_ft":
        try:
            if progress_cb:
                try:
                    progress_cb(0.01, "Sto isolando la voce - Avvio UVR-MDX-NET Voc FT")
                except Exception:
                    pass
            res = _separate_audio_separator(
                input_path,
                out_dir,
                "UVR-MDX-NET-Voc_FT.onnx",
                progress_cb,
            )
            v, i = Path(res["vocals"]), Path(res["instrumental"])
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            try:
                progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception:
                pass
        return {
            "vocals": str(cached_dir / "vocals.wav"),
            "instrumental": str(cached_dir / "instrumental.wav"),
            "cached": False,
        }

    v, i = cached_dir / "vocals.wav", cached_dir / "instrumental.wav"
    if use_cache and v.exists() and i.exists():
        os.utime(cached_dir, None)
        if progress_cb:
            try: progress_cb(1.0, "Sto isolando la voce - Completato (cache)")
            except Exception: progress_cb(1.0)
        return {"vocals": str(v), "instrumental": str(i), "cached": True}

    out_dir = SEPARATED_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # BS-RoFormer via audio-separator (chunked work-stealing su 2 GPU)
    if model == "bs_roformer" and not _as_model_ok("model_bs_roformer_ep_317_sdr_12.9755.ckpt"):
        # Modello corrotto: fallback a Demucs
        model = "htdemucs_ft"

    if model == "bs_roformer":
        try:
            if progress_cb:
                try:
                    progress_cb(0.01, "Sto isolando la voce - Avvio BS-RoFormer")
                except Exception:
                    pass
            try:
                from pipeline.separate_chunked import separate_chunked
                if torch.cuda.device_count() >= 2:
                    res = separate_chunked(
                        input_path, job_id, progress_cb=progress_cb, model="bs_roformer",
                        chunk_sec=15, overlap_sec=2, cancel_event=cancel_event,
                    )
                    v, i = Path(res["vocals"]), Path(res["instrumental"])
                else:
                    res = _separate_audio_separator(input_path, out_dir, "model_bs_roformer_ep_317_sdr_12.9755.ckpt", progress_cb)
                    v, i = Path(res["vocals"]), Path(res["instrumental"])
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise Cancelled() from exc
                res = _separate_audio_separator(input_path, out_dir, "model_bs_roformer_ep_317_sdr_12.9755.ckpt", progress_cb)
                v, i = Path(res["vocals"]), Path(res["instrumental"])
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            try:
                progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception:
                pass
        return {"vocals": str(cached_dir / "vocals.wav"),
                "instrumental": str(cached_dir / "instrumental.wav"), "cached": False}

    # Mel-Band RoFormer via audio-separator (chunked work-stealing su 2 GPU)
    if model == "mel_band_roformer":
        try:
            if progress_cb:
                try:
                    progress_cb(0.01, "Sto isolando la voce - Avvio Mel-Band RoFormer")
                except Exception:
                    pass
            try:
                from pipeline.separate_chunked import separate_chunked
                if torch.cuda.device_count() >= 2:
                    res = separate_chunked(
                        input_path, job_id, progress_cb=progress_cb, model="mel_band_roformer",
                        chunk_sec=15, overlap_sec=2, cancel_event=cancel_event,
                    )
                    v, i = Path(res["vocals"]), Path(res["instrumental"])
                else:
                    res = _separate_audio_separator(input_path, out_dir, "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", progress_cb)
                    v, i = Path(res["vocals"]), Path(res["instrumental"])
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise Cancelled() from exc
                res = _separate_audio_separator(input_path, out_dir, "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", progress_cb)
                v, i = Path(res["vocals"]), Path(res["instrumental"])
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            try:
                progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception:
                pass
        return {"vocals": str(cached_dir / "vocals.wav"),
                "instrumental": str(cached_dir / "instrumental.wav"), "cached": False}

    # Ensemble BS-RoFormer + Mel-Band RoFormer (parallelo su 2 GPU)
    if model == "ensemble_bs_mel":
        try:
            if progress_cb:
                try: progress_cb(0.01, "Sto isolando la voce - Avvio ensemble BS+Mel")
                except Exception: progress_cb(0.01)
            res = _ensemble_bs_mel(input_path, out_dir, progress_cb, job_id, cancel_event)
            v, i = Path(res["vocals"]), Path(res["instrumental"])
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            try: progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception: progress_cb(1.0)
        return {"vocals": str(cached_dir / "vocals.wav"),
                "instrumental": str(cached_dir / "instrumental.wav"), "cached": False}

    # Ensemble ALL BS-RoFormer + Mel-Band RoFormer + htdemucs_ft
    if model == "ensemble_mel_mdx":
        try:
            if progress_cb:
                try: progress_cb(0.01, "Sto isolando la voce - Avvio ensemble Mel+MDX")
                except Exception: progress_cb(0.01)
            res = _ensemble_mel_mdx(input_path, out_dir, progress_cb, job_id, cancel_event)
            v, i = Path(res["vocals"]), Path(res["instrumental"])
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            try: progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception: pass
        return {"vocals": str(cached_dir / "vocals.wav"),
                "instrumental": str(cached_dir / "instrumental.wav"), "cached": False}

    if model == "ensemble_all":
        try:
            if progress_cb:
                try: progress_cb(0.01, "Sto isolando la voce - Avvio ensemble ALL")
                except Exception: progress_cb(0.01)
            res = _ensemble_all(
                input_path,
                job_id,
                out_dir,
                progress_cb,
                shifts_eff,
                overlap_eff,
                device,
                cancel_event,
            )
            v, i = Path(res["vocals"]), Path(res["instrumental"])
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        if cached_dir.exists():
            shutil.rmtree(cached_dir, ignore_errors=True)
        cached_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(v), str(cached_dir / "vocals.wav"))
        shutil.move(str(i), str(cached_dir / "instrumental.wav"))
        shutil.rmtree(out_dir, ignore_errors=True)
        _prune_cache()
        if progress_cb:
            try: progress_cb(1.0, "Sto isolando la voce - Completato")
            except Exception: progress_cb(1.0)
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
                    try: progress_cb(min(1.0, (model_idx + pct / 100) / n_bars), "Sto isolando la voce - Elaborazione")
                    except Exception: progress_cb(min(1.0, (model_idx + pct / 100) / n_bars))
        proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        shutil.rmtree(out_dir, ignore_errors=True)
        raise

    if proc.returncode != 0:
        detail = _clean_tail(tail) or ("nessun messaggio di errore: il processo si e' chiuso di colpo "
                                       "(di solito memoria della scheda video finita o driver)")
        where = f" sulla GPU '{device}'" if device else ""
        raise RuntimeError(f"Demucs fallito{where} (codice {proc.returncode}): {detail}")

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
        try: progress_cb(1.0, "Sto isolando la voce - Completato")
        except Exception: progress_cb(1.0)
    return {"vocals": str(v), "instrumental": str(i), "cached": False}
