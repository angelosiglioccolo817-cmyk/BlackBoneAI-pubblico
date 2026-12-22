"""
Estrazione pitch (F0), audio mono a 16 kHz, 100 frame/s.
Metodi: rmvpe (default, il migliore con vibrato/falsetto), crepe (torchcrepe), harvest (pyworld).
RMVPE viene caricato UNA volta e condiviso fra tutti i modelli vocali.
"""
import sys
import threading
import numpy as np
from pathlib import Path

_PIPELINE_DIR = str(Path(__file__).resolve().parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)

from config import RMVPE_MODEL_PATH, DEVICE, IS_HALF
from pipeline.dsp import median_filter_f0, to_mono

_lock = threading.Lock()
_rmvpe = None
_fcpe_lock = threading.Lock()
_fcpe_model = None


def get_rmvpe():
    global _rmvpe
    with _lock:
        if _rmvpe is None:
            if not RMVPE_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Manca {RMVPE_MODEL_PATH}. Riesegui l'installer o scaricalo da "
                    f"huggingface.co/lj1995/VoiceConversionWebUI (rmvpe.pt) in backend/models/"
                )
            from rmvpe import RMVPE  # vendored come pipeline/rmvpe.py
            _rmvpe = RMVPE(str(RMVPE_MODEL_PATH), is_half=IS_HALF, device=DEVICE)
    return _rmvpe


def available_methods() -> list[str]:
    out = ["rmvpe"]
    for name, mod in (("crepe", "torchcrepe"), ("harvest", "pyworld"), ("mangio_crepe", "torchcrepe"), ("fcpe", "torchfcpe")):
        try:
            module = __import__(mod)
            if name == "fcpe" and not callable(getattr(module, "spawn_bundled_infer_model", None)):
                continue
            out.append(name)
        except Exception:
            pass
    # assicurati che mangio_crepe sia presente se torchcrepe disponibile
    if "mangio_crepe" not in out and "crepe" in out:
        out.append("mangio_crepe")
    return out


def _fcpe(audio: np.ndarray) -> np.ndarray:
    global _fcpe_model
    import torch
    import torchfcpe
    t = torch.from_numpy(audio).float()[None].to(DEVICE)
    with _fcpe_lock:
        if _fcpe_model is None:
            factory = getattr(torchfcpe, "spawn_bundled_infer_model", None)
            if not callable(factory):
                raise RuntimeError("torchfcpe non contiene il modello FCPE integrato; reinstallalo dalla scheda Scarica.")
            _fcpe_model = factory(device=DEVICE)
        model = _fcpe_model
    f0 = model.infer(t, sr=16000, decoder_mode="local_argmax", threshold=0.006)
    return f0[0].squeeze(-1).cpu().numpy().astype(np.float32)


def _crepe(audio: np.ndarray) -> np.ndarray:
    import torch
    import torchcrepe
    t = torch.from_numpy(audio).float()[None].to(DEVICE)
    f0, pd = torchcrepe.predict(t, 16000, 160, 50, 1100, "full", batch_size=512,
                                device=DEVICE, return_periodicity=True)
    pd = torchcrepe.filter.median(pd, 3)
    f0 = torchcrepe.filter.mean(f0, 3)
    f0[pd < 0.1] = 0
    return f0[0].cpu().numpy().astype(np.float32)


def _mangio_crepe(audio: np.ndarray) -> np.ndarray:
    # Usa lo stesso motore crepe ma con parametri più conservativi (SOTA-like)
    import torch
    import torchcrepe
    t = torch.from_numpy(audio).float()[None].to(DEVICE)
    f0, pd = torchcrepe.predict(t, 16000, 160, 50, 1100, "full", batch_size=256,
                                device=DEVICE, return_periodicity=True)
    pd = torchcrepe.filter.median(pd, 5)
    f0 = torchcrepe.filter.mean(f0, 3)
    f0[pd < 0.12] = 0
    return f0[0].cpu().numpy().astype(np.float32)


def _harvest(audio: np.ndarray) -> np.ndarray:
    import pyworld
    f0, t = pyworld.harvest(audio.astype(np.double), fs=16000, f0_ceil=1100, f0_floor=50, frame_period=10)
    return pyworld.stonemask(audio.astype(np.double), f0, t, 16000).astype(np.float32)


def extract_f0(audio: np.ndarray, method: str = "rmvpe", f0_up_key: int = 0,
               filter_radius: int = 3) -> np.ndarray:
    """audio: mono float32 a 16 kHz. Ritorna F0 in Hz traslato di f0_up_key semitoni."""
    audio = to_mono(audio)
    f0 = None
    if method == "mangio_crepe":
        try:
            f0 = _mangio_crepe(audio)
        except Exception as e:
            print(f"[pitch] mangio_crepe non disponibile ({e}); uso crepe.")
    if method == "crepe" or method == "mangio_crepe" and f0 is None:
        try:
            f0 = _crepe(audio)
        except Exception as e:
            print(f"[pitch] crepe non disponibile ({e}); uso rmvpe.")
    elif method == "fcpe":
        try:
            f0 = _fcpe(audio)
        except Exception as e:
            print(f"[pitch] fcpe non disponibile ({e}); uso rmvpe.")
    elif method == "harvest":
        try:
            f0 = _harvest(audio)
        except Exception as e:
            print(f"[pitch] harvest non disponibile ({e}); uso rmvpe.")
    if f0 is None:
        f0 = np.array(get_rmvpe().infer_from_audio(audio, thred=0.03), dtype=np.float32)
    f0 = median_filter_f0(f0, filter_radius)
    if f0_up_key:
        f0 = f0 * (2 ** (f0_up_key / 12))
    return f0.astype(np.float32)


# ------------------------------------------------------------------ tonalita' e auto-tune
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}
NOTE_NAMES = ("Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si")

# profili di Krumhansl-Schmuckler: quanto e' probabile che una classe di altezza sia la tonica
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _midi(f0: np.ndarray) -> np.ndarray:
    """F0 (Hz) -> numero MIDI (float). 0 = non vocalizzato."""
    out = np.zeros_like(f0, dtype=np.float64)
    pos = f0 > 0
    out[pos] = 69.0 + 12.0 * np.log2(f0[pos] / 440.0)
    return out


def detect_key(f0: np.ndarray) -> dict:
    """Rileva la tonalita' di un tracciato F0.

    Ritorna {"tonic": 0..11, "mode": "major"/"minor", "confidence": 0..1, "name": "Re min"}.
    Il metodo e' quello di Krumhansl-Schmuckler: profilo cromatico dal pitch -> correlazione
    con i profili maggiore/minore per ogni possibile tonica.
    """
    midi = _midi(np.asarray(f0, dtype=np.float64))
    voiced = midi[midi > 0]
    if voiced.size < 20:
        return {"tonic": 0, "mode": "major", "confidence": 0.0, "name": "sconosciuta"}
    # istogramma delle classi di altezza, pesato dalla durata di ogni nota
    classes = np.mod(np.round(voiced).astype(np.int64), 12)
    hist = np.bincount(classes, minlength=12).astype(np.float64)
    hist /= max(hist.sum(), 1.0)

    best = (0, "major", -1.0)
    for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
        p = (profile - profile.mean()) / (profile.std() + 1e-9)
        for tonic in range(12):
            rolled = np.roll(p, tonic)
            corr = float(np.dot(hist - hist.mean(), rolled) / (np.linalg.norm(hist - hist.mean()) * np.linalg.norm(rolled) + 1e-9))
            if corr > best[2]:
                best = (tonic, mode, corr)
    tonic, mode, corr = best
    conf = max(0.0, min(1.0, (corr + 1.0) / 2.0))
    return {"tonic": tonic, "mode": mode, "confidence": round(conf, 3),
            "name": f"{NOTE_NAMES[tonic]} {'maggiore' if mode == 'major' else 'minore'}"}


def auto_tune_f0(f0: np.ndarray, tonic: int, mode: str = "major", strength: float = 0.5) -> np.ndarray:
    """Porta il F0 sulle note della scala (intonazione corretta).

    strength 0 = nessuna correzione, 1 = snapping completo alla scala.
    Ogni nota vocale viene spostata al semitono piu' vicino della scala; la correzione e'
    pesata da 'strength' cosi' l'intonazione resta naturale e non "robotica".
    """
    if strength <= 0:
        return f0
    f0 = np.asarray(f0, dtype=np.float32)
    midi = _midi(f0.astype(np.float64))
    out = f0.copy()
    pos = midi > 0
    if not np.any(pos):
        return out
    intervals = SCALES.get(mode, SCALES["major"])
    notes = midi[pos]
    # per ogni nota: di quanti semitoni dista dalla nota piu' vicina della scala (segno incluso)
    semis = np.full(notes.shape, 99.0)
    for iv in intervals:
        diff = (iv - np.mod(notes - tonic, 12.0) + 6) % 12 - 6   # in [-6, 6]
        take = np.abs(diff) < np.abs(semis) + 1e-12
        semis = np.where(take, diff, semis)
    semis = semis * float(np.clip(strength, 0.0, 1.0))
    new_midi = notes + semis
    out[pos] = (440.0 * 2 ** ((new_midi - 69.0) / 12.0)).astype(np.float32)
    return out


def f0_to_semitones(f0_a: np.ndarray, f0_b: np.ndarray) -> float:
    """Differenza in semitoni fra la mediana di due tracciati F0 (b rispetto ad a)."""
    a = np.asarray(f0_a, dtype=np.float64)
    b = np.asarray(f0_b, dtype=np.float64)
    a = a[a > 0]
    b = b[b > 0]
    if a.size < 5 or b.size < 1:
        return 0.0
    ma, mb = np.median(a), np.median(b)
    if ma <= 0 or mb <= 0:
        return 0.0
    return float(12.0 * np.log2(mb / ma))



class RMVPEExtractor:
    """Compatibilita' con il vecchio codice."""
    def extract(self, audio, sr, f0_up_key=0):
        if sr != 16000:
            from pipeline.dsp import resample
            audio = resample(to_mono(audio), sr, 16000)
        return extract_f0(audio, "rmvpe", f0_up_key, 0)
