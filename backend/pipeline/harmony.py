"""
Armonie automatiche e voci in stile coro.

Le armoniche nascono dalla voce GIA' convertita: la seconda e la terza voce sono la stessa
voce trasposta a terza e a quinta (in minore o maggiore, a seconda del modo della canzone).
Le copie "stile coro" sono invece la stessa voce ripetuta 4-8 volte con piccole differenze
(intonazione, ritardo, posizione stereo): e' il coro dei ritornelli.

Entrambe lavorano sulla voce convertita e vengono sommate al mix come voci indipendenti.
"""
import numpy as np

from pipeline import dsp

# quanti semitoni sopra la voce principale
THIRD_MINOR = 3      # terza minore
THIRD_MAJOR = 4      # terza maggiore
FIFTH = 7            # quinta giusta


def third_semitones(key_mode: str | None) -> int:
    """La terza segue il modo della canzone: minore -> +3, maggiore -> +4."""
    return THIRD_MINOR if str(key_mode or "").lower() == "minor" else THIRD_MAJOR


def _delay(x: np.ndarray, sr: int, ms: float) -> np.ndarray:
    d = max(0, int(sr * ms / 1000.0))
    if d <= 0 or len(x) == 0:
        return x
    return np.concatenate([np.zeros(d, dtype=x.dtype), x[:-d]])


def _pan_gain(stereo: np.ndarray, pan: float, gain: float) -> np.ndarray:
    """ Applica pan (costante) e gain a un segnale mono, restituendo stereo."""
    out = dsp.pan_stereo(np.asarray(stereo, dtype=np.float64), pan) * float(gain)
    return out.astype(np.float32)


def harmony_voices(vocal: np.ndarray, sr: int, p, key_mode: str | None = None) -> list:
    """Costruisce le voci di armonia. Ritorna una lista di (voce_stereo, pan, gain)."""
    mode = getattr(p, "harmony_mode", "off")
    if not mode or mode == "off":
        return []
    vocal = np.asarray(vocal, dtype=np.float32)
    if len(vocal) == 0:
        return []
    gain = float(np.clip(getattr(p, "harmony_gain", 0.35), 0.0, 1.0))
    width = float(np.clip(getattr(p, "harmony_width", 0.7), 0.0, 1.0))
    if gain <= 0:
        return []
    steps = []
    if mode in ("terza", "terza_quinta"):
        steps.append(third_semitones(key_mode))
    if mode in ("quinta", "terza_quinta"):
        steps.append(FIFTH)
    out = []
    for i, st in enumerate(steps):
        shifted = dsp.pitch_shift(vocal, sr, st)
        if len(shifted) != len(vocal):
            shifted = dsp.fit_length(shifted, len(vocal))
        # la terza va a sinistra, la quinta a destra (piu' si allarga, piu' si separano)
        pan = -width if i == 0 else width
        # leggero ritardo: le voci non perfettamente allineate suonano "cantate"
        shifted = _delay(shifted, sr, 12.0 + 14.0 * i)
        out.append((_pan_gain(shifted, pan, gain), pan, gain))
    return out


def chorus_voices(vocal: np.ndarray, sr: int, p) -> list:
    """Copia 'stile coro': 4-8 voci quasi identiche ma non del tutto.

    Ogni copia e' un po' stonata (10-40 cent), un po' in ritardo e un po' spostata in stereo.
    """
    n_copies = int(getattr(p, "chorus_stack", 0) or 0)
    vocal = np.asarray(vocal, dtype=np.float32)
    if n_copies <= 0 or len(vocal) == 0:
        return []
    spread = float(np.clip(getattr(p, "chorus_spread", 0.6), 0.0, 1.0))
    # il volume totale non deve esplodere: ogni copia pesa 1/sqrt(N)
    gain = 1.0 / np.sqrt(n_copies + 1.0)
    out = []
    for i in range(n_copies):
        # centro delle copie: dalla sinistra alla destra,alternate
        pos = (i + 0.5) / n_copies            # 0..1
        pan = (pos * 2.0 - 1.0) * spread
        # intonazione: le copie esterne stonano di piu'
        cents = (pos * 2.0 - 1.0) * 40.0 * spread
        # ritardo: le copie laterali arrivano un filo dopo
        delay_ms = 6.0 + 18.0 * (1.0 - abs(pos * 2.0 - 1.0))
        v = dsp.detune(vocal, sr, cents)
        v = dsp.fit_length(v, len(vocal))
        v = _delay(v, sr, delay_ms)
        out.append((_pan_gain(v, pan, gain), pan, gain))
    return out
