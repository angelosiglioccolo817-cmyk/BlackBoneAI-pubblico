"""
Ricombina voce convertita e strumentale: gain, riverbero, loudness, limiter, export wav/flac/mp3.
Salva anche la sola voce convertita (a cappella) per chi vuole rimixare altrove.
"""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from config import TARGET_LUFS, OUTPUT_DIR
from pipeline import dsp


def find_ffmpeg() -> str | None:
    env = os.environ.get("BLACKBONE_FFMPEG")
    if env and Path(env).exists():
        return env
    # ffmpeg installato dall'installer dentro la cartella dell'app (tools\ffmpeg\bin)
    bundled = Path(__file__).resolve().parent.parent.parent / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    return shutil.which("ffmpeg")


def _integrated_lufs(audio: np.ndarray, sr: int, chunk_s: float = 12.0) -> float:
    """LUFS integrato (BS.1770-4) misurato a blocchi: memoria costante anche su brani lunghi.
    pyloudnorm copia tutto il segnale in float64 e lo filtra due volte: su una canzone da 5 minuti
    sono oltre 500 MB temporanei e il mix puo' finire con un MemoryError."""
    import pyloudnorm as pyln
    from scipy import signal as _sig
    meter = pyln.Meter(sr)
    stages = list(getattr(meter, "_filters", {}).values())
    x = np.asarray(audio)
    if x.ndim == 1:
        x = x[:, None]
    nch = x.shape[1]
    n = x.shape[0]
    T_g = float(meter.block_size)          # 400 ms
    step = 0.25                            # blocchi al 75% sovrapposti
    if not stages or n < int(T_g * sr) * 2:
        return float(meter.integrated_loudness(np.asarray(audio, dtype=np.float64)))
    nblocks = int(np.round(((n / sr) - T_g) / (T_g * step)) + 1)
    if nblocks <= 0:
        return float(meter.integrated_loudness(np.asarray(audio, dtype=np.float64)))
    block = int(T_g * sr)
    stride = max(1, int(T_g * step * sr))
    G = [1.0, 1.0, 1.0, 1.41, 1.41]
    # Ogni filtro e canale deve mantenere il proprio stato tra blocchi.
    zi = [[np.zeros(max(len(st.a), len(st.b)) - 1) for _ in range(nch)] for st in stages]
    z = np.zeros((nch, nblocks), dtype=np.float64)
    chunk = max(stride, int(chunk_s * sr))
    buf = np.zeros((0, nch), dtype=np.float64)
    base = 0          # indice assoluto del primo campione in buf
    j = 0             # prossimo blocco da calcolare
    pos = 0
    while pos < n:
        seg = x[pos:min(n, pos + chunk)].astype(np.float64, copy=True)
        for stage_idx, st in enumerate(stages):
            for ch in range(nch):
                y, z_i = _sig.lfilter(st.b, st.a, seg[:, ch], zi=zi[stage_idx][ch])
                zi[stage_idx][ch] = z_i
                seg[:, ch] = y
        buf = np.concatenate([buf, seg]) if buf.size else seg
        base_end = pos + len(seg)
        while j < nblocks:
            s0 = j * stride
            e0 = s0 + block
            if e0 > base_end:
                break
            piece = buf[s0 - base: e0 - base]
            z[:, j] = (np.square(piece).sum(axis=0)) / block
            j += 1
        # butta via i campioni gia' elaborati (ne serve solo la coda per i blocchi a cavallo)
        keep_from = max(0, (j - 1) * stride)
        if keep_from > base:
            buf = buf[keep_from - base:]
            base = keep_from
        pos += len(seg)
    with np.errstate(divide="ignore", invalid="ignore"):
        l = [-0.691 + 10.0 * np.log10(np.sum([G[i] * z[i, jj] for i in range(nch)])) for jj in range(nblocks)]
    l = np.array(l, dtype=np.float64)
    j_g = np.where(l >= -70.0)[0]           # soglia assoluta
    if j_g.size == 0:
        return float("-inf")
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma_r = -0.691 + 10.0 * np.log10(np.sum([G[i] * z[i, j_g].mean() for i in range(nch)])) - 10.0
    keep = np.where((l > gamma_r) & (l > -70.0))[0]
    if keep.size == 0:
        return float("-inf")
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(-0.691 + 10.0 * np.log10(np.sum([G[i] * z[i, keep].mean() for i in range(nch)])))


def _loudness_normalize(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    """Porta il segnale al loudness richiesto: misura a blocchi e applica il gain (niente copie enormi)."""
    try:
        loudness = _integrated_lufs(audio, sr)
    except ValueError:  # audio piu' corto di 0.4 s
        return audio
    except MemoryError:
        print("[mix] memoria insufficiente per misurare il loudness: il gain viene lasciato com'e'")
        return audio
    if not np.isfinite(loudness):  # silenzio
        return audio
    gain = 10.0 ** ((target_lufs - loudness) / 20.0)
    out = audio * gain
    return out


def _write(path_noext: Path, audio: np.ndarray, sr: int, fmt: str) -> Path:
    audio = np.clip(audio, -1.0, 1.0)
    if fmt == "mp3":
        ff = find_ffmpeg()
        if ff:
            tmp = path_noext.with_suffix(".tmp.wav")
            sf.write(str(tmp), audio, sr, subtype="PCM_16")
            out = path_noext.with_suffix(".mp3")
            kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-codec:a", "libmp3lame",
                                "-q:a", "0", str(out)], capture_output=True, **kw)
            tmp.unlink(missing_ok=True)
            if r.returncode == 0:
                return out
            print("[mix] ffmpeg mp3 fallito:", r.stderr.decode(errors="replace")[:300])
        fmt = "wav"  # fallback
    if fmt == "flac":
        out = path_noext.with_suffix(".flac")
        sf.write(str(out), audio, sr, subtype="PCM_24")
        return out
    out = path_noext.with_suffix(".wav")
    sf.write(str(out), audio, sr, subtype="PCM_24")
    return out


def _vocal_chain(v: np.ndarray, sr: int, p) -> np.ndarray:
    """Passa-alto, compressore, eco, riverbero (nell'ordine del mix) su una voce mono."""
    if p.highpass_hz:
        v = dsp.highpass(v, sr, p.highpass_hz)
    if getattr(p, "phone_band", False):
        # effetto telefono / radio: la voce resta solo nella banda 300-3400 Hz
        v = dsp.band_limit(np.asarray(v, dtype=np.float32), sr, 300.0, 3400.0).astype(np.float64)
    if getattr(p, "de_ess", 0) and getattr(p, "de_ess", 0) > 0:
        v = dsp.de_esser(v, sr, p.de_ess).astype(np.float64)
    if getattr(p, "breath", 0) and getattr(p, "breath", 0) > 0:
        v = dsp.reduce_breath(v, sr, p.breath).astype(np.float64)
    if p.vocal_comp > 0:
        v = dsp.compress(v, sr, p.vocal_comp).astype(np.float64)
    if p.echo > 0:
        v = dsp.echo(v, sr, p.echo).astype(np.float64)
    if p.reverb > 0:
        v = dsp.simple_reverb(v.astype(np.float32), sr, p.reverb, p.reverb_room).astype(np.float64)
    return v


def _stretch_ffmpeg(audio: np.ndarray, sr: int, rate: float) -> np.ndarray | None:
    """Cambia la velocita' con ffmpeg (atempo): mantiene i transienti molto meglio di un vocoder.

    Ritorna None se ffmpeg non e' disponibile: in quel caso si usa il vocoder di librosa.
    """
    ff = find_ffmpeg()
    if not ff or len(audio) == 0:
        return None
    import tempfile
    tempo = float(np.clip(rate, 0.5, 2.0))
    nch = 1 if np.ndim(audio) == 1 else int(np.shape(audio)[1])
    try:
        with tempfile.TemporaryDirectory(dir=str(OUTPUT_DIR)) as td:
            src = Path(td) / "in.wav"
            dst = Path(td) / "out.wav"
            sf.write(str(src), np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0), sr, subtype="PCM_16")
            kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src),
                                "-filter:a", f"atempo={tempo:.6f}", "-ar", str(sr), "-ac", str(nch),
                                str(dst)], capture_output=True, **kw)
            if r.returncode != 0 or not dst.exists():
                print("[mix] atempo non riuscito:", r.stderr.decode(errors="replace")[:200])
                return None
            y, _ = sf.read(str(dst), dtype="float32")
            return y
    except Exception as e:  # noqa: BLE001
        print(f"[mix] stiro con ffmpeg non riuscito ({e})")
        return None


def _extra_voices(vocal: np.ndarray, sr: int, p) -> np.ndarray:
    """Armonie (terza/quinta) e copie stile coro, nate dalla voce convertita.

    Le voci extra ricevono solo il riverbero della stanza (per non staccare dalla voce
    principale) ma non compressione ed eco: altrimenti il compressore le porterebbe
    allo stesso livello della voce principale e l'armonia si sentirebbe come una seconda voce.
    """
    from pipeline import harmony
    voices = harmony.harmony_voices(vocal, sr, p, getattr(p, "key_mode", None))
    voices += harmony.chorus_voices(vocal, sr, p)
    if not voices:
        return np.zeros((0, 2), dtype=np.float32)
    out = None
    for voice, _pan, _gain in voices:
        v = np.asarray(voice, dtype=np.float32)
        if p.reverb > 0:
            v = dsp.simple_reverb(v, sr, p.reverb * 0.7, p.reverb_room).astype(np.float32)
        out = v if out is None else out + v
    return out


def split_lead_backing(vocal: np.ndarray, amount: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Separa la voce principale dai cori di accompagnamento (approssimazione mid/side).

    Nei mix registrati bene la voce principale e' al centro (canale "mid") mentre i cori
    sono spostati ai lati (canale "side"). Dividendo i due canali si ottiene una voce
    principale "ripulita" e i cori separati, che si possono lasciare originali.

    amount 1 = solo mid (separazione massima), 0 = non separa niente.
    Ritorna (voce principale, cori).
    """
    v = np.asarray(vocal)
    if v.ndim == 1:
        v = v[:, None]
    if v.shape[1] < 2:
        return v, np.zeros_like(v)          # mono: niente da separare
    amount = float(np.clip(amount, 0.0, 1.0))
    left, right = v[:, 0], v[:, 1]
    mid = (left + right) * 0.5
    side = (left - right) * 0.5
    # la voce principale tiene il centro (+ un po' di side se amount < 1),
    # i cori restano nei canali laterali con la loro posizione originale
    lead = np.stack([mid + (1.0 - amount) * side, mid - (1.0 - amount) * side], axis=1)
    backing = np.stack([amount * side, -amount * side], axis=1)
    return lead, backing


def mix_final(vocal_audio: np.ndarray, instrumental_path: Path, sr: int, job_id: str,
              params=None, vocal2=None, backing=None) -> dict:
    """Ritorna {"final": Path, "vocals": Path}."""
    from pipeline.params import ConvertParams
    p = params or ConvertParams()

    instrumental, inst_sr = sf.read(str(instrumental_path), dtype="float32")
    if inst_sr != sr:
        instrumental = dsp.resample(instrumental, inst_sr, sr)

    vocal = dsp.to_mono(vocal_audio).astype(np.float64)

    # velocita' del brano: voce, cori e strumentale vengono stirati dello stesso fattore
    tempo = float(getattr(p, "tempo", 1.0) or 1.0)
    if abs(tempo - 1.0) > 0.005:
        stretched = _stretch_ffmpeg(instrumental, sr, tempo)
        instrumental = stretched if stretched is not None else dsp.time_stretch(instrumental, sr, tempo)
        vocal = dsp.time_stretch(np.asarray(vocal, dtype=np.float32), sr, tempo).astype(np.float64)
        if vocal2 is not None:
            vocal2 = dsp.time_stretch(dsp.to_mono(vocal2).astype(np.float32), sr, tempo)
        if backing is not None:
            backing = dsp.time_stretch(np.asarray(backing, dtype=np.float32), sr, tempo)

    vocal = dsp.fit_length(vocal, len(instrumental))

    # cori di accompagnamento lasciati originali (separazione mid/side)
    backing_wet = None
    if backing is not None:
        b = np.asarray(backing, dtype=np.float64)
        if b.ndim == 1:
            b = b[:, None]
        backing_wet = dsp.fit_length(b, len(instrumental))

    # a cappella convertita: salvata prima del mix (con gli stessi effetti del mix)
    vocal_wet = _vocal_chain(vocal, sr, p)
    # armonie (terza/quinta) e copie stile coro: nate dalla voce convertita
    extras = _extra_voices(vocal, sr, p)
    if len(extras):
        if vocal_wet.ndim == 1:
            vocal_wet = np.stack([vocal_wet, vocal_wet], axis=1)
        vocal_wet = vocal_wet + extras[:, : vocal_wet.shape[1]]
    duet = vocal2 is not None
    if duet:
        # duetto: seconda voce con gli stessi effetti, poi le due voci vengono bilanciate e aperte in stereo
        v2 = dsp.fit_length(dsp.to_mono(vocal2).astype(np.float64), len(instrumental))
        v1 = vocal_wet.mean(axis=1) if vocal_wet.ndim == 2 else vocal_wet
        source_split = getattr(p, "voice_source_split", False)
        delay = 0.0 if source_split else p.duet_delay_ms
        vocal_wet = dsp.duet_mix(
            v1,
            _vocal_chain(v2, sr, p),
            p.duet_balance,
            0.0,
            delay,
            sr,
            match_rms=not source_split,
            secondary_gain=0.75 if source_split else 1.0,
        ).astype(np.float64)
    if backing_wet is not None:
        # i cori restano originali: si aggiungono alla voce convertita
        b_mono = backing_wet.mean(axis=1) if backing_wet.ndim == 2 else backing_wet
        vocal_wet = vocal_wet + (b_mono if vocal_wet.ndim == 1 else b_mono[:, None])
    if p.lofi_color:
        # carattere "nastri vintage" sulla voce
        vocal_wet = dsp.lofi(np.asarray(vocal_wet, dtype=np.float32), sr, 1.0)
    vocals_out = _write(OUTPUT_DIR / f"{job_id}_vocals", np.asarray(vocal_wet, dtype=np.float32), sr, "wav")

    if duet:
        if instrumental.ndim == 1:
            vocal_wet = vocal_wet.mean(axis=1)
        elif vocal_wet.shape[1] != instrumental.shape[1]:
            vocal_wet = np.repeat(vocal_wet[:, :1], instrumental.shape[1], axis=1)
    elif instrumental.ndim == 2:
        nch = instrumental.shape[1]
        if p.double_voice > 0:
            # voce doppiata: si parte dalla versione mono (le armoniche si sommano dopo)
            mono_v = vocal_wet.mean(axis=1) if vocal_wet.ndim == 2 else vocal_wet
            v2 = dsp.double_voice(mono_v, sr, p.double_voice).astype(np.float64)
            vocal_wet = v2.mean(axis=1) if nch == 1 else v2[:, :nch]
        else:
            if vocal_wet.ndim == 1:
                vocal_wet = np.repeat(vocal_wet[:, None], nch, axis=1)
            elif vocal_wet.shape[1] != nch:
                vocal_wet = vocal_wet[:, :nch]

    target = p.target_lufs
    vocal_n = _loudness_normalize(vocal_wet, sr, target) * dsp.db_to_gain(p.vocal_gain_db)
    if p.output_mode == "vocals":
        mixed = _loudness_normalize(vocal_n, sr, target)
    else:
        inst_n = _loudness_normalize(instrumental.astype(np.float64), sr, target - 1.0) * dsp.db_to_gain(p.inst_gain_db)
        mixed = vocal_n + inst_n
        if backing_wet is not None:
            # i cori originali rientrano nel mix finale, alla loro posizione stereo
            b = backing_wet[:, 0] if mixed.ndim == 1 else backing_wet
            mixed = mixed + b
        mixed = _loudness_normalize(mixed, sr, target)
    if p.lofi_color:
        mixed = dsp.lofi(np.asarray(mixed, dtype=np.float32), sr, 1.0)
    mixed = dsp.apply_fades(mixed, sr, p.fade_in_s, p.fade_out_s)
    mixed = dsp.soft_limit(mixed, 0.99)
    final = _write(OUTPUT_DIR / f"{job_id}_final", mixed.astype(np.float32), sr, p.output_format)
    return {"final": final, "vocals": vocals_out}


def remix_enhanced_vocal(vocal_audio: np.ndarray, instrumental_path: Path, sr: int,
                         job_id: str, params=None) -> dict:
    """Mix an already-processed vocal stem without applying its vocal effects a second time."""
    from pipeline.params import ConvertParams

    p = params or ConvertParams()
    instrumental, instrumental_sr = sf.read(str(instrumental_path), dtype="float32")
    if instrumental_sr != sr:
        instrumental = dsp.resample(instrumental, instrumental_sr, sr)

    tempo = float(getattr(p, "tempo", 1.0) or 1.0)
    if abs(tempo - 1.0) > 0.005:
        stretched = _stretch_ffmpeg(instrumental, sr, tempo)
        instrumental = stretched if stretched is not None else dsp.time_stretch(instrumental, sr, tempo)

    vocal = np.asarray(vocal_audio, dtype=np.float32)
    if vocal.ndim == 1:
        vocal = vocal[:, None]
    vocal = dsp.fit_length(vocal, len(instrumental))
    if instrumental.ndim == 2:
        channels = instrumental.shape[1]
        if p.double_voice > 0:
            doubled = dsp.double_voice(dsp.to_mono(vocal), sr, p.double_voice)
            vocal = doubled.mean(axis=1, keepdims=True) if channels == 1 else doubled[:, :channels]
        elif vocal.shape[1] == 1:
            vocal = np.repeat(vocal, channels, axis=1)
        elif vocal.shape[1] != channels:
            vocal = vocal[:, :channels]

    vocals_out = _write(
        OUTPUT_DIR / f"{job_id}_vocals", vocal, sr, "wav"
    )
    vocal_n = _loudness_normalize(vocal.astype(np.float64), sr, p.target_lufs)
    vocal_n *= dsp.db_to_gain(p.vocal_gain_db)

    if p.output_mode == "vocals":
        mixed = _loudness_normalize(vocal_n, sr, p.target_lufs)
    else:
        instrumental_n = _loudness_normalize(
            instrumental.astype(np.float64), sr, p.target_lufs - 1.0
        ) * dsp.db_to_gain(p.inst_gain_db)
        mixed = _loudness_normalize(vocal_n + instrumental_n, sr, p.target_lufs)

    if p.lofi_color:
        mixed = dsp.lofi(np.asarray(mixed, dtype=np.float32), sr, 1.0)
    mixed = dsp.apply_fades(mixed, sr, p.fade_in_s, p.fade_out_s)
    mixed = dsp.soft_limit(mixed, 0.99)
    final = _write(
        OUTPUT_DIR / f"{job_id}_final", mixed.astype(np.float32), sr, p.output_format
    )
    return {"final": final, "vocals": vocals_out}
