"""
Effetto di esempio per la cartella plugin.

Copialo (o crea un file simile) in backend\plugins\ : l'app lo carica da solo e
lo applica alla voce convertita quando e' selezionato in "Opzioni avanzate".

La funzione apply() riceve l'audio come array numpy float32, mono (N,) o stereo (N, 2),
e la frequenza di campionamento. Deve restituire l'audio modificato.
"""
import numpy as np

NAME = "Voce calda (esempio)"
DESCRIPTION = "Saturazione morbida e una riverberazione breve: la voce risulta piu' piena."


def apply(audio, sr, params=None):
    a = np.asarray(audio, dtype=np.float32)
    mono = a.ndim == 1
    if mono:
        a = a[:, None]
    if a.size == 0:
        return audio
    # saturazione morbida: alza le parti deboli senza tagliare i picchi
    drive = 1.35
    out = np.tanh(a * drive) / np.tanh(drive)
    # riverberazione breve (45 ms) con decadimento
    d = max(1, int(0.045 * sr))
    wet = np.zeros_like(out)
    wet[d:] = out[:-d]
    out = out * 0.88 + wet * 0.18
    return out[:, 0] if mono else out
