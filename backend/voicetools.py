"""
Strumenti "pro" sulle voci: unione di due modelli e impronta vocale.

- merge: media i pesi di due modelli RVC -> una voce a meta' strada.
- impronta: analizza il dataset (o il materiale registrato) e descrive la voce
  (registro, luminosita', intervallo) e suggerisce il tono giusto per ogni canzone.
"""
import json
import math
import shutil
from pathlib import Path


# --------------------------------------------------------------------- merge
def _load_ckpt(path: Path) -> dict:
    import torch
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=True)


def merge_models(models_dir: Path, name_a: str, name_b: str, out_name: str, alpha: float = 0.5) -> dict:
    """Crea un nuovo modello mediando i pesi di due modelli. alpha=0 -> solo A, alpha=1 -> solo B."""
    import torch
    a_dir = models_dir / "rvc" / name_a
    b_dir = models_dir / "rvc" / name_b
    for d in (a_dir, b_dir):
        if not (d / "model.pth").exists():
            raise FileNotFoundError(f"Modello '{d.name}' non trovato")
    alpha = max(0.0, min(1.0, float(alpha)))
    ck_a = _load_ckpt(a_dir / "model.pth")
    ck_b = _load_ckpt(b_dir / "model.pth")
    wa = ck_a.get("weight") or {}
    wb = ck_b.get("weight") or {}
    if not wa or not wb:
        raise ValueError("I modelli non hanno pesi compatibili (checkpoint RVC v2 non riconosciuti).")
    merged, skipped = {}, []
    for k, v in wa.items():
        vb = wb.get(k)
        try:
            if vb is None or not hasattr(v, "shape") or tuple(v.shape) != tuple(vb.shape):
                skipped.append(k)
                merged[k] = v
            else:
                merged[k] = ((1.0 - alpha) * v.float() + alpha * vb.float()).to(v.dtype)
        except Exception:
            skipped.append(k)
            merged[k] = v
    out = dict(ck_a)
    out["weight"] = merged
    out_dir = models_dir / "rvc" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(out_dir / "model.pth"))
    # l'indice del modello A ha senso solo se le voci sono simili: lo copiamo come suggerimento
    for src, dst in ((a_dir / "index.index", out_dir / "index.index"),):
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    (out_dir / "meta.json").write_text(json.dumps({
        "favorite": False, "note": f"unione di '{name_a}' ({100 - round(alpha * 100)}%) e "
                                   f"'{name_b}' ({round(alpha * 100)}%)", "f0_up_key": 0, "color": "",
    }, ensure_ascii=False), encoding="utf-8")
    return {"name": out_name, "skipped_keys": len(skipped), "alpha": alpha}


# ------------------------------------------------------------------ impronta
def _audio_stats(path: Path) -> dict | None:
    """Statistiche vocali di un file: F0 mediana, intervallo, luminosita' spettrale."""
    try:
        import numpy as np
        import soundfile as sf
        import librosa
        y, sr = sf.read(str(path), dtype="float32")
        if y.ndim == 2:
            y = y.mean(axis=1)
        if len(y) < sr // 4:
            return None
        f0 = librosa.yin(y, fmin=65, fmax=1100, sr=sr)
        f0 = f0[np.isfinite(f0)]
        f0 = f0[(f0 > 65) & (f0 < 1100)]
        if len(f0) < 20:
            return None
        spec = np.abs(np.fft.rfft(y[: min(len(y), sr * 20)] * np.hanning(min(len(y), sr * 20))))
        freqs = np.fft.rfftfreq(min(len(y), sr * 20), 1 / sr)
        centroid = float((spec * freqs).sum() / max(spec.sum(), 1e-9))
        return {"f0_median": float(np.median(f0)), "f0_p10": float(np.percentile(f0, 10)),
                "f0_p90": float(np.percentile(f0, 90)), "brightness": centroid}
    except Exception:
        return None


def _describe_height(f0: float) -> str:
    if f0 < 115:
        return "molto bassa"
    if f0 < 165:
        return "bassa"
    if f0 < 235:
        return "media"
    if f0 < 310:
        return "alta"
    return "molto alta"


def _describe_brightness(hz: float) -> str:
    if hz < 1500:
        return "scura"
    if hz < 2400:
        return "media"
    if hz < 3400:
        return "chiara"
    return "molto chiara"


def fingerprint(models_dir: Path, train_dir: Path, name: str, ref_f0: float | None = None) -> dict:
    """Impronta vocale di un modello: registro, luminosita', intervallo e tono consigliato."""
    model_dir = models_dir / "rvc" / name
    if not (model_dir / "model.pth").exists():
        raise FileNotFoundError(f"Modello '{name}' non trovato")
    # 1. materiale del training (se la voce e' stata allenata qui)
    audio = []
    for exp in sorted(Path(train_dir).glob("*")) if Path(train_dir).exists() else []:
        if not exp.is_dir():
            continue
        state = exp / "state.json"
        installed = name
        if state.exists():
            try:
                installed = json.loads(state.read_text(encoding="utf-8")).get("installed_as") or exp.name
            except (OSError, ValueError):
                installed = exp.name
        if installed != name and exp.name != name:
            continue
        ds = exp / "dataset"
        if ds.exists():
            for f in sorted(ds.iterdir()):
                if f.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
                    audio.append(f)
        break
    stats = [s for s in (_audio_stats(f) for f in audio[:12]) if s]
    if not stats:
        # 2. fallback: nessun materiale -> descrizione generica con il modello come unica fonte
        meta = {}
        mfile = model_dir / "meta.json"
        if mfile.exists():
            try:
                meta = json.loads(mfile.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
        return {"name": name, "available": False,
                "note": meta.get("note") or "",
                "message": "Nessun materiale registrato per questa voce: l'impronta si calcola "
                           "dopo averla allenata qui (oppure analizzando un campione)."}
    import numpy as np
    f0_med = float(np.median([s["f0_median"] for s in stats]))
    f0_lo = float(np.percentile([s["f0_p10"] for s in stats], 25))
    f0_hi = float(np.percentile([s["f0_p90"] for s in stats], 75))
    bright = float(np.median([s["brightness"] for s in stats]))
    out = {
        "name": name, "available": True,
        "f0_median": round(f0_med, 1), "f0_low": round(f0_lo, 1), "f0_high": round(f0_hi, 1),
        "height": _describe_height(f0_med), "brightness": _describe_brightness(bright),
        "brightness_hz": round(bright),
        "samples": len(stats),
        "summary": f"voce {_describe_height(f0_med)} ({f0_med:.0f} Hz) e {_describe_brightness(bright)}",
    }
    if ref_f0 and ref_f0 > 0:
        shift = int(round(12 * math.log2(f0_med / float(ref_f0))))
        shift = max(-24, min(24, shift))
        out["ref_f0"] = round(float(ref_f0), 1)
        out["suggested_shift"] = shift
        out["advice"] = (f"per una canzone cantata a {ref_f0:.0f} Hz questa voce suona bene con "
                         f"uno spostamento di {shift:+d} semitoni")
    else:
        out["suggested_shift"] = 0
        out["advice"] = f"registro comodo tra {f0_lo:.0f} e {f0_hi:.0f} Hz"
    # la firma resta salvata: si ricalcola solo se l'utente lo chiede
    (model_dir / "fingerprint.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
