"""
Versione leggera dei brani per il confronto Cover / Originale.

Il confronto A/B scaricava il file intero (anche 100 MB e oltre) e lo
decodificava nel browser per disegnare l'onda: l'originale partiva molto
dopo la cover. Qui si prepara una copia ridotta (mono, 22 kHz, mp3): qualche
megabyte, si carica subito e l'onda si disegna al volo.

La copia viene tenuta in cache: si prepara una volta sola per ogni brano.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from config import CACHE_DIR

PREVIEW_RATE = 22050        # 22 kHz: abbastanza per sentire la voce
PREVIEW_CHANNELS = 1
_TARGET_SR = 22050


def _key(src: Path, tag: str) -> str:
    try:
        st = src.stat()
        raw = f"{src}|{st.st_size}|{int(st.st_mtime)}|{tag}|{PREVIEW_RATE}".encode("utf-8")
    except OSError:
        raw = f"{src}|{tag}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def preview_path(src: Path, tag: str = "ab") -> Path:
    """Percorso del file leggero (lo prepara se non c'e')."""
    src = Path(src)
    out = CACHE_DIR / f"preview_{_key(src, tag)}.mp3"
    if out.exists() and out.stat().st_size > 512:
        return out
    try:
        _build(src, out)
    except Exception:  # noqa: BLE001
        return src          # se non si puo' preparare, si usa il file originale
    return out


def _build(src: Path, out: Path) -> None:
    import numpy as np
    import soundfile as sf

    tmp = out.with_suffix(".tmp.mp3")
    with sf.SoundFile(str(src)) as f:
        sr = f.samplerate or 44100
        ratio = max(1, int(round(sr / _TARGET_SR)))
        block = max(2048, ratio * 512)
        out_data = []
        carry = np.zeros(0, dtype=np.float32)
        while True:
            data = f.read(block, dtype="float32", always_2d=True)
            if len(data) == 0:
                break
            mono = data.mean(axis=1).astype(np.float32)
            if ratio > 1:
                buf = np.concatenate([carry, mono])
                n = (len(buf) // ratio) * ratio
                if n:
                    # media a blocchi: taglia le frequenze troppo alte (anti-aliasing)
                    out_data.append(buf[:n].reshape(-1, ratio).mean(axis=1).astype(np.float32))
                    carry = buf[n:]
                else:
                    carry = buf
            else:
                out_data.append(mono)
        if len(carry):
            out_data.append(carry)
        if not out_data:
            raise RuntimeError("file vuoto")
        mono_all = np.concatenate(out_data)
    peak = float(np.abs(mono_all).max()) if len(mono_all) else 0.0
    if peak > 0.0:
        mono_all = mono_all / peak * 0.92
    sf.write(str(tmp), mono_all, _TARGET_SR, format="MP3", subtype="MPEG_LAYER_III")
    if out.exists():
        out.unlink(missing_ok=True)
    tmp.replace(out)


def make(src: Path, tag: str = "ab") -> Path:
    """Versione leggera pronta da servire."""
    return preview_path(Path(src), tag)
