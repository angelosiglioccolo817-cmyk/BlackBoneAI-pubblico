"""
Esegue UN job completo: separazione -> conversione -> mix. Chiamato dal worker della coda (jobs.py).
Gli import pesanti sono dentro la funzione, cosi' l'avvio dell'app resta immediato.
"""
from pathlib import Path

from config import OUTPUT_DIR


def _source_split_conversion_params(params):
    from dataclasses import replace

    return replace(
        params,
        pitch_method="rmvpe",
        index_rate=min(params.index_rate, 0.5),
        protect=min(params.protect, 0.35),
        filter_radius=max(params.filter_radius, 5),
    )


def _artifact_reduction_params(params):
    from dataclasses import replace

    return replace(
        params,
        pitch_method="rmvpe",
        index_rate=min(params.index_rate, 0.1),
        protect=min(params.protect, 0.05),
        filter_radius=max(params.filter_radius, 5),
        auto_tune=min(params.auto_tune, 0.1),
        vibrato=1.0,
        octave_guard=True,
        orig_mix=max(params.orig_mix, 0.04),
    )


def _remix_backing_params(params, remix=None):
    """Parametri del job Remix: la voce convertita resta quella della cover
    (stesso modello e pitch), cambia la base: separazione accurata, preset di
    mix e velocita' scelta nella sezione Remix."""
    from dataclasses import replace

    remix = remix if isinstance(remix, dict) else {}
    tempo = params.tempo
    try:
        tempo = max(0.8, min(1.25, float(remix.get("tempo", tempo))))
    except (TypeError, ValueError):
        pass
    mix_preset = str(remix.get("mix_preset") or "pop")
    if mix_preset not in ("none", "pop", "rock", "lofi", "live"):
        mix_preset = "pop"
    return replace(
        params,
        sep_model="htdemucs_ft",
        demucs_shifts=2,
        demucs_overlap=0.35,
        mix_preset=mix_preset,
        tempo=tempo,
        preview=False,
    )


def _remix_instrumental(instrumental_path, job_id, remix, report=None, check=None):
    """Riprocessa SOLO la base strumentale del Remix: filtri a scaffale
    (bassi/presenza/aria), larghezza stereo, saturazione e compressione.
    La voce convertita non viene toccata: resta quella della cover, e la
    melodia della base e' la stessa (cambiano timbro e carattere)."""
    import numpy as np
    import soundfile as sf
    from pipeline import dsp
    from scipy.signal import lfilter

    remix = remix if isinstance(remix, dict) else {}

    def _num(key, default, lo, hi):
        try:
            return max(lo, min(hi, float(remix.get(key, default))))
        except (TypeError, ValueError):
            return default

    def _lp(x, sr, fc):
        a = 1.0 - np.exp(-2.0 * np.pi * float(fc) / max(int(sr), 1))
        return lfilter([a], [1.0, -(1.0 - a)], x, axis=0)

    def _tick():
        if check is not None:
            check()

    audio, sr = sf.read(str(instrumental_path), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    x = np.asarray(audio, dtype=np.float64)
    _tick()
    bass_db = _num("bass_db", 0.0, -9.0, 9.0)
    if bass_db:
        x = x + (10 ** (bass_db / 20.0) - 1.0) * _lp(x, sr, 180.0)
    _tick()
    mid_db = _num("mid_db", 0.0, -9.0, 9.0)
    if mid_db:
        x = x + (10 ** (mid_db / 20.0) - 1.0) * (_lp(x, sr, 4000.0) - _lp(x, sr, 1000.0))
    _tick()
    air_db = _num("air_db", 0.0, -9.0, 9.0)
    if air_db:
        x = x + (10 ** (air_db / 20.0) - 1.0) * (x - _lp(x, sr, 8000.0))
    _tick()
    soften = _num("soften", 0.0, 0.0, 1.0)
    if soften > 0.01:
        # dolcezza: sfumatura verso un passa-basso a 2,5 kHz (base "soave")
        x = (1.0 - soften) * x + soften * _lp(x, sr, 2500.0)
    _tick()
    # strati nuovi ricavati dalla base stessa: pad celestiale (ottava sopra,
    # filtrato dolce) e sub (ottava sotto) seguono la stessa melodia/armonia
    pad_db = _num("pad_db", 0.0, -60.0, 0.0)
    if -59.0 < pad_db < -0.01:
        pad = _lp(np.asarray(dsp.pitch_shift(x, sr, 12.0), dtype=np.float64), sr, 4000.0)
        if pad.shape == x.shape:
            x = x + (10 ** (pad_db / 20.0)) * pad
        _tick()
    sub_db = _num("sub_db", 0.0, -60.0, 0.0)
    if -59.0 < sub_db < -0.01:
        sub = _lp(np.asarray(dsp.pitch_shift(x, sr, -12.0), dtype=np.float64), sr, 200.0)
        if sub.shape == x.shape:
            x = x + (10 ** (sub_db / 20.0)) * sub
        _tick()
    width = _num("width", 1.0, 0.4, 2.2)
    if x.ndim == 2 and x.shape[1] >= 2 and abs(width - 1.0) > 0.01:
        mid = (x[:, 0] + x[:, 1]) / 2.0
        side = (x[:, 0] - x[:, 1]) / 2.0
        x = np.stack([mid + side * width, mid - side * width], axis=1)
    _tick()
    drive = _num("drive", 0.0, 0.0, 1.0)
    if drive > 0.01:
        k = 1.0 + 3.0 * drive
        x = np.tanh(k * x) / np.tanh(k)
    _tick()
    comp = _num("comp", 0.0, 0.0, 1.0)
    if comp > 0.02:
        x = np.asarray(dsp.compress(x.astype(np.float32), sr, comp), dtype=np.float64)
    _tick()
    wash = _num("wash", 0.0, 0.0, 1.0)
    if wash > 0.01:
        # lavaggio: riverbero ampio sulla base (effetto "heavenly"/soave)
        x = np.asarray(dsp.simple_reverb(x, sr, wash, room=0.85), dtype=np.float64)
    _tick()
    gain_db = _num("gain_db", 0.0, -9.0, 9.0)
    if gain_db:
        x = x * (10 ** (gain_db / 20.0))
    x = np.asarray(dsp.soft_limit(x, 0.98), dtype=np.float64)
    _tick()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"{job_id}_remixinst.wav"
    sf.write(str(out), np.clip(x, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    return out


def _track_f0(x, sr):
    """Traccia F0 (100 frame/s, come si aspetta find_octave_errors) o None."""
    import numpy as np
    from pipeline import dsp

    mono = dsp.to_mono(np.asarray(x, dtype=np.float32))
    if len(mono) < int(sr):
        return None
    try:
        import librosa
        y = librosa.resample(mono, orig_sr=int(sr), target_sr=24000)
        f0 = librosa.yin(y, fmin=50, fmax=900, frame_length=2048, hop_length=240, sr=24000)
        return np.asarray(f0, dtype=np.float32)
    except Exception:
        return None


def _realism_blend(converted, original, sr, amount=0.28, crossover=4500.0):
    """Sotto la voce convertita mette gli alti veri dell'originale (consonanti,
    respiro, aria): e' la parte che RVC sintetizza peggio e che da' il senso
    di voce reale. I bassi/mid restano quelli convertiti (identita' del modello)."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import lfilter

    def _lp(a, fc):
        c = 1.0 - np.exp(-2.0 * np.pi * float(fc) / max(int(sr), 1))
        return lfilter([c], [1.0, -(1.0 - c)], a, axis=0)

    conv = np.asarray(converted, dtype=np.float64)
    if len(conv) < 4096:
        return converted
    orig = dsp.fit_length(
        dsp.to_mono(np.asarray(original, dtype=np.float32)).astype(np.float64), len(conv)
    )
    if conv.ndim == 2:
        orig = np.repeat(orig[:, None], conv.shape[1], axis=1)
    lp_conv = _lp(conv, crossover)
    hp_conv = conv - lp_conv
    hp_orig = orig - _lp(orig, crossover)
    rms_c = float(np.sqrt(np.mean(hp_conv ** 2) + 1e-12))
    rms_o = float(np.sqrt(np.mean(hp_orig ** 2) + 1e-12))
    scale = float(np.clip(rms_c / max(rms_o, 1e-9), 0.5, 2.0))
    # dosaggio adattivo per trama (512 campioni): dove l'originale ha un
    # burst di alte frequenze (consonante, respiro) e la convertita e' liscia,
    # gli alti veri entrano quasi per intero; sulle vocali ferme restano
    # contenuti, cosi' l'identita' del modello non viene "diluita"
    blk = 512
    nfr = int(np.ceil(len(conv) / blk))
    def _fr_rms(sig):
        mono = sig.mean(axis=1) if sig.ndim == 2 else sig
        pad = np.pad(mono, (0, nfr * blk - len(mono)))[: nfr * blk]
        return np.sqrt(np.mean(pad.reshape(nfr, blk) ** 2, axis=1) + 1e-12)
    gate = np.clip(np.sqrt(_fr_rms(hp_orig) / np.maximum(_fr_rms(hp_conv), 1e-9)), 0.5, 1.8)
    amt_fr = np.clip(float(amount) * gate, 0.04, 0.42)
    if nfr > 8:  # smussamento temporale del dosaggio (niente pompage)
        ker = np.ones(9) / 9.0
        amt_fr = np.convolve(np.pad(amt_fr, (4, 4), mode="edge"), ker, mode="valid")
    amt = np.repeat(amt_fr, blk)[: len(conv)]
    c_amt = 1.0 - np.exp(-2.0 * np.pi * 20.0 / max(int(sr), 1))
    amt = lfilter([c_amt], [1.0, -(1.0 - c_amt)], amt)
    amt = amt.reshape((-1,) + (1,) * (conv.ndim - 1))
    out = lp_conv + (1.0 - amt) * hp_conv + amt * scale * hp_orig
    return out.astype(np.float32)


def _prosody_transplant(x, original, sr, ref_f0=None, out_f0=None, strength=0.6, max_cents=35.0):
    """Trapianto di prosodia: la voce convertita adotta micro-variazioni di
    intonazione (vibrato, salite/discese espressive) della voce originale,
    senza cambiare ne' tonalita' media ne' durata. Confronta le tracce F0
    frame per frame (100 fps), rimuove lo scarto mediano (che include
    l'eventuale f0_up_key voluto), limita la correzione a +-max_cents e
    'ripiega' l'audio con un warp a velocita' variabile il cui drift viene
    limitato in alto (passa-alto sul drift): il sincronismo con la base
    resta entro pochi millisecondi. Solo segmenti cantati entrambi."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import medfilt

    a = np.asarray(x, dtype=np.float64)
    if len(a) < int(sr) * 2:
        return x
    try:
        ref = np.asarray(ref_f0, dtype=np.float64) if ref_f0 is not None else _track_f0(original, sr)
        out = np.asarray(out_f0, dtype=np.float64) if out_f0 is not None else _track_f0(a.astype(np.float32), sr)
    except Exception:  # noqa: BLE001
        return x
    if ref is None or out is None:
        return x
    n = int(min(len(ref), len(out)))
    if n < 200:
        return x
    ref, out = ref[:n], out[:n]
    voiced = (ref > 55.0) & (out > 55.0) & (ref < 1000.0) & (out < 1000.0)
    if int(voiced.sum()) < 100:
        return x
    ratio = np.where(voiced, ref / np.maximum(out, 1e-6), np.nan)
    ratio = np.where((ratio > 0.5) & (ratio < 2.0), ratio, np.nan)
    ok = np.isfinite(ratio)
    if int(ok.sum()) < 100:
        return x
    dev = np.log2(ratio)
    med = float(np.nanmedian(dev[ok]))
    dev = dev - med
    # interpola i buchi (consonanti/silenzi) e poi smussa: mediana + media mobile
    idx = np.arange(n)
    dev = np.interp(idx, idx[ok], dev[ok])
    if n >= 5:
        dev = medfilt(dev, kernel_size=5)
    if n >= 5:
        # finestra corta (5 frame = 50 ms): una media da ~200 ms cadrebbe
        # proprio sul periodo del vibrato (4-7 Hz) e lo cancellerebbe
        ker = np.ones(5) / 5.0
        dev = np.convolve(np.pad(dev, (2, 2), mode="edge"), ker, mode="valid")
    max_oct = float(max_cents) / 1200.0
    dev = np.clip(dev * float(strength), -max_oct, max_oct)
    fps = 100.0
    spf = float(sr) / fps
    drift = np.cumsum(2.0 ** dev - 1.0) * spf  # campioni di anticipo/ritardo
    # passa-alto sul drift (finestra 1 s): toglie la deriva lenta, tiene il
    # vibrato (~4-7 Hz); poi tetto rigido a +-60 ms: mai fuori sincrono
    win = int(fps) | 1
    if n > win:
        ker = np.ones(win) / float(win)
        slow = np.convolve(np.pad(drift, (win // 2, win // 2), mode="edge"), ker, mode="valid")[:n]
        drift = drift - slow
    drift = np.clip(drift, -0.06 * sr, 0.06 * sr)
    t_samp = np.arange(len(a), dtype=np.float64)
    pos = t_samp + np.interp(t_samp * fps / float(sr), idx, drift)
    pos = np.clip(pos, 0.0, len(a) - 1.0)
    if a.ndim == 2:
        cols = [np.interp(pos, t_samp, a[:, c]) for c in range(a.shape[1])]
        y = np.stack(cols, axis=1)
    else:
        y = np.interp(pos, t_samp, a)
    return y.astype(np.float32)


def _spectral_transplant(x, original, sr, alpha=0.18):
    """Trapianto di inviluppo spettrale: adotta in parte le risonanze
    (formanti/luminosita') della voce originale sulla fase della convertita.
    Gli inviluppi sono le magnitudini STFT smussate in frequenza (31 bin) e
    nel tempo: il guadagno e' limitato (0.5-2.0) ed e' attivo solo dove
    l'originale ha davvero segnale. Toglie l'effetto 'metallo' e 'sorda'
    tipico di RVC senza cambiare identita' ne' parole."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import istft, stft

    a = np.asarray(x, dtype=np.float32)
    if len(a) < 16384:
        return x
    orig_mono = dsp.fit_length(
        dsp.to_mono(np.asarray(original, dtype=np.float32)), len(a)).astype(np.float32)
    conv_mono = dsp.to_mono(a)

    def _smooth(m):
        if m.shape[0] >= 31:
            ker = np.ones(31) / 31.0
            pad = np.pad(m, ((15, 15), (0, 0)), mode="edge")
            m = np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(m.shape[1])], axis=1) \
                if m.shape[1] < 4000 else m
        if m.shape[1] >= 5:
            ker = np.ones(5) / 5.0
            mp = np.pad(m, ((0, 0), (2, 2)), mode="edge")
            m = (mp[:, :-4] + mp[:, 1:-3] + mp[:, 2:-2] + mp[:, 3:-1] + mp[:, 4:]) / 5.0
        return m

    _f, _t, zc = stft(conv_mono, fs=sr, window="hann", nperseg=2048, noverlap=1536)
    _f, _t, zo = stft(orig_mono, fs=sr, window="hann", nperseg=2048, noverlap=1536)
    if zc.shape != zo.shape:
        return x
    ec = _smooth(np.abs(zc)) + 1e-9
    eo = _smooth(np.abs(zo)) + 1e-9
    presence = np.clip(2.0 * eo / (eo + ec), 0.0, 1.0)
    gain = np.clip(eo / ec, 0.5, 2.0) ** (float(alpha) * presence)

    stereo = a.ndim == 2
    cols = []
    for c in range(a.shape[1] if stereo else 1):
        sig = a[:, c] if stereo else a
        _f, _t, z = stft(sig, fs=sr, window="hann", nperseg=2048, noverlap=1536)
        _tt, y = istft(z * gain, fs=sr, window="hann", nperseg=2048, noverlap=1536)
        cols.append(dsp.fit_length(np.asarray(y, dtype=np.float32), len(sig)))
    if stereo:
        return np.stack(cols, axis=1).astype(np.float32)
    return cols[0]


def _onset_realism(x, sr):
    """Realismo v3 — solo segnale convertito, nessun originale mescolato:
    (1) maschera di flusso spettrale che restituisce gli attacchi e le
    consonanti che RVC tende a 'spalmare' nel tempo; (2) micro-dinamica per
    banda (inviluppi veloci contro lenti a 250 Hz / 4 kHz): le sillabe
    tornano a 'respirare' come una voce vera, senza pompage."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import istft, lfilter, stft

    a = np.asarray(x, dtype=np.float32)
    if len(a) < 16384:
        return x
    stereo = a.ndim == 2
    xf = a.astype(np.float64)

    def _lp1(sig, fc):
        c = 1.0 - np.exp(-2.0 * np.pi * float(fc) / max(int(sr), 1))
        return lfilter([c], [1.0, -(1.0 - c)], sig, axis=0)

    def _block_env_gain(mono):
        blk = max(48, int(sr * 0.0015))
        n = int(np.ceil(len(mono) / blk))
        pad = np.pad(mono, (0, n * blk - len(mono)))[: n * blk]
        rms = np.sqrt(np.mean(pad.reshape(n, blk) ** 2, axis=1) + 1e-12)
        rate = sr / blk

        def _lpb(v, fc):
            c = 1.0 - np.exp(-2.0 * np.pi * float(fc) / max(rate, 1.0))
            return lfilter([c], [1.0, -(1.0 - c)], v)
        fast = _lpb(rms, 50.0)
        slow = _lpb(rms, 1.5)
        gain = np.where(slow > 1e-4, np.clip((fast / np.maximum(slow, 1e-9)) ** 0.45, 0.80, 1.38), 1.0)
        per = np.repeat(gain, blk)[: len(mono)]
        return _lp1(per.reshape(-1, 1), 100.0).ravel()

    low = _lp1(xf, 250.0)
    mid = _lp1(xf, 4000.0) - low
    high = xf - _lp1(xf, 4000.0)
    out = np.zeros_like(xf)
    for band in (low, mid, high):
        mono = band.mean(axis=1) if band.ndim == 2 else band
        g = _block_env_gain(mono).reshape((-1,) + (1,) * (band.ndim - 1))
        out = out + band * g
    # affilatura d'attacco nel dominio del tempo: guadagno concentrato sui
    # primi millisecondi dei transienti (inviluppo veloce contro lento)
    _env = np.mean(np.abs(out), axis=1) if stereo else np.abs(out)
    _fast = _lp1(_env, 400.0)
    _slow = _lp1(_env, 20.0)
    _g = _lp1(np.clip((_fast / np.maximum(_slow, 1e-6)) ** 0.30, 0.78, 1.4), 250.0)
    out = out * (_g.reshape((-1, 1)) if stereo else _g)
    # maschera di flusso spettrale (guadagno comune ai canali: stereo intatto)
    mono_x = dsp.to_mono(out.astype(np.float32))
    _f, _t, z = stft(mono_x, fs=sr, window="hann", nperseg=2048, noverlap=1536)
    mag = np.abs(z)
    flux = np.zeros_like(mag)
    flux[:, 1:] = np.maximum(mag[:, 1:] - mag[:, :-1], 0.0)
    rel = np.clip(flux / (mag + 1e-9), 0.0, 1.0)
    gain = np.clip(1.0 + 0.8 * rel, 1.0, 1.6)
    gp = np.pad(gain, ((1, 1), (1, 1)), mode="edge")
    gain = (gp[:-2, 1:-1] + gp[2:, 1:-1] + gp[1:-1, :-2] + gp[1:-1, 2:] + 3.0 * gp[1:-1, 1:-1]) / 7.0
    cols = []
    for c in range(out.shape[1] if stereo else 1):
        sig = out[:, c] if stereo else out
        _f, _t, zc = stft(sig.astype(np.float32), fs=sr, window="hann", nperseg=2048, noverlap=1536)
        _tt, y = istft(zc * gain, fs=sr, window="hann", nperseg=2048, noverlap=1536)
        cols.append(dsp.fit_length(np.asarray(y, dtype=np.float32), len(sig)))
    y = np.stack(cols, axis=1) if stereo else cols[0]
    return np.asarray(dsp.soft_limit(y, 0.98), dtype=np.float32)


def _declick(x, sr):
    """Riparazione chirurgica dei crackle: dove la curvatura del segnale
    (seconda differenza) e' un outlier rispetto alla mediana locale, il
    campione viene ricostruito dai vicini. Il resto del segnale non si tocca."""
    import numpy as np

    a = np.asarray(x, dtype=np.float64).copy()
    if len(a) < 1024:
        return np.asarray(x, dtype=np.float32)
    stereo = a.ndim == 2
    for c in range(a.shape[1] if stereo else 1):
        sig = a[:, c] if stereo else a
        blk = max(1, int(sr * 0.05))
        for _pass in range(2):
            d = np.zeros_like(sig)
            d[1:-1] = sig[1:-1] - 0.5 * (sig[:-2] + sig[2:])
            nb = int(np.ceil(len(d) / blk))
            padded = np.pad(np.abs(d), (0, nb * blk - len(d)))[: nb * blk]
            mad = np.median(padded.reshape(nb, blk), axis=1)
            thr = np.repeat(np.maximum(6.0 * 1.4826 * mad, 0.03), blk)[: len(d)]
            bad = np.abs(d) > thr
            bad[0] = bad[-1] = False
            if not bad.any():
                break
            # ricostruzione per interpolazione dai soli campioni sani:
            # gli spike (e i loro vicini falsamente marcati) spariscono del tutto
            good = np.flatnonzero(~bad)
            bad_idx = np.flatnonzero(bad)
            sig[bad_idx] = np.interp(bad_idx, good, sig[good])
        if stereo:
            a[:, c] = sig
        else:
            a = sig
    return a.astype(np.float32)


def _spectral_cleanup(x, sr):
    """Pulizia spettrale dolce: attenua cio' che sta sotto ~2x il pavimento di
    rumore per frequenza (fruscio/artefatti metallici nei silenzi), con guadagno
    smussato nel tempo per evitare il 'warbling' da musical noise."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import istft, stft

    a = np.asarray(x, dtype=np.float32)
    if len(a) < 8192:
        return x
    stereo = a.ndim == 2
    cols = []
    for c in range(a.shape[1] if stereo else 1):
        sig = a[:, c] if stereo else a
        _f, _t, z = stft(sig, fs=sr, window="hann", nperseg=2048, noverlap=1536)
        mag = np.abs(z)
        floor = np.percentile(mag, 10, axis=1, keepdims=True)
        gain = np.clip(mag / (floor * 1.6 + 1e-9), 0.5, 1.0)
        padded = np.pad(gain, ((0, 0), (1, 1)), mode="edge")
        gain = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3.0
        _tt, y = istft(z * gain, fs=sr, window="hann", nperseg=2048, noverlap=1536)
        cols.append(dsp.fit_length(np.asarray(y, dtype=np.float32), len(sig)))
    if stereo:
        return np.stack(cols, axis=1).astype(np.float32)
    return cols[0]


def _expressive_voice(x, sr):
    """Voce espressiva (realismo): respiro dinamico che segue le frasi entro
    ±2 dB, compressione parallela, aria dolce e saturazione valvolare leggera.
    Restituisce la dinamica e il 'corpo' che la conversione tende ad appiattire."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import lfilter

    def _lp(a, fc, rate=None):
        r = float(rate or sr)
        c = 1.0 - np.exp(-2.0 * np.pi * float(fc) / max(r, 1.0))
        return lfilter([c], [1.0, -(1.0 - c)], a, axis=0)

    a = np.asarray(x, dtype=np.float64)
    if len(a) < 1024:
        return np.asarray(x, dtype=np.float32)
    # riparazione dei click: prima il declicker chirurgico, poi la mediana locale
    try:
        declicked = _declick(a, sr)
        if np.asarray(declicked).shape == a.shape:
            a = np.asarray(declicked, dtype=np.float64)
    except Exception:
        pass
    try:
        from scipy.signal import medfilt
        med = medfilt(a, kernel_size=(3, 1) if a.ndim == 2 else 3)
        a = np.where(np.abs(a - med) > 0.3 * np.abs(med) + 0.08, 0.5 * a + 0.5 * med, a)
    except Exception:
        pass
    # pulizia spettrale dolce contro fruscii e risonanze metalliche
    try:
        cleaned = _spectral_cleanup(a.astype(np.float32), sr)
        if np.asarray(cleaned).shape == a.shape:
            a = np.asarray(cleaned, dtype=np.float64)
    except Exception:
        pass
    mono = dsp.to_mono(np.asarray(a, dtype=np.float32)).astype(np.float64)
    blk = max(1, int(sr * 0.05))
    n = int(np.ceil(len(mono) / blk))
    padded = np.pad(mono, (0, n * blk - len(mono)))[: n * blk]
    rms = np.sqrt(np.mean(padded.reshape(n, blk) ** 2, axis=1) + 1e-12)
    smooth = _lp(rms.reshape(-1, 1), 2.0, rate=sr / blk).ravel()
    loud = smooth[smooth > 1e-4]
    if len(loud):
        med = float(np.median(loud))
        gain = np.clip(med / np.maximum(smooth, 1e-6), 10 ** (-2.0 / 20), 10 ** (2.0 / 20))
        per_sample = np.repeat(gain, blk)[: len(a)]
        per_sample = _lp(per_sample.reshape(-1, 1), 20.0).ravel()
        a = a * per_sample.reshape((-1,) + (1,) * (a.ndim - 1))
    comp = np.asarray(dsp.compress(a.astype(np.float32), sr, 0.45), dtype=np.float64)
    if comp.shape == a.shape:
        a = 0.6 * a + 0.4 * comp
    a = a + 0.08 * (a - _lp(a, 2500.0))
    # saturazione appena percettibile: scalda senza aggiungere distorsione
    a = 0.93 * a + 0.07 * np.tanh(1.4 * a)
    a = np.asarray(dsp.soft_limit(a, 0.98))
    return a.astype(np.float32)


def _duck_backing_vocal(lead, backing, sr, amount=0.65):
    """Abbassa lo stem dei cori quando canta la voce principale: toglie la
    'sbavatura' della principale rimasta nei cori dalla separazione."""
    import numpy as np
    from pipeline import dsp
    from scipy.signal import lfilter

    lead = np.asarray(lead)
    backing = np.asarray(backing)
    n = min(len(lead), len(backing))
    if n < 1024:
        return backing
    mono = dsp.to_mono(np.asarray(lead[:n], dtype=np.float32)).astype(np.float64)
    blk = max(1, int(sr * 0.01))
    nb = int(np.ceil(n / blk))
    padded = np.pad(mono, (0, nb * blk - n))[: nb * blk]
    rms = np.sqrt(np.mean(padded.reshape(nb, blk) ** 2, axis=1) + 1e-12)
    c = 1.0 - np.exp(-2.0 * np.pi * 8.0 / (sr / blk))
    env = lfilter([c], [1.0, -(1.0 - c)], rms)
    ref = float(np.percentile(env, 90)) if len(env) else 0.0
    if ref <= 1e-6:
        return backing
    gain = 1.0 - float(amount) * np.clip(env / ref, 0.0, 1.0)
    per_sample = np.repeat(gain, blk)[:n]
    c2 = 1.0 - np.exp(-2.0 * np.pi * 20.0 / float(sr))
    per_sample = lfilter([c2], [1.0, -(1.0 - c2)], per_sample)
    out = np.asarray(backing, dtype=np.float64).copy()
    shaped = (out[:n] * per_sample.reshape((-1,) + (1,) * (out.ndim - 1))).astype(np.float32)
    out[:n] = shaped
    return out.astype(np.float32)


def _activate_detected_second_singer(params, spec):
    if not spec.get("model2"):
        return params
    from dataclasses import replace

    return _source_split_conversion_params(replace(params, voice_source_split=True))


def _should_offer_singer_confirmation(mode, model2, request_confirmation):
    return mode == "rvc" and not model2 and request_confirmation is not None


def _backing_conversion_params(params):
    from dataclasses import replace

    return replace(
        params,
        pitch_method="rmvpe",
        index_rate=min(params.index_rate, 0.35),
        protect=min(params.protect, 0.25),
        filter_radius=max(params.filter_radius, 5),
        vibrato=min(params.vibrato, 0.5),
        f0_up_key=max(-24, min(24, params.f0_up_key + params.duet_pitch2)),
        vocal_clean=max(params.vocal_clean, 0.2),
    )


def _can_reuse_conversion_cache(params):
    return params.use_cache and not params.voice_source_split


def _export_original_vocals(vocals_path, job_id, report, check, preview=False):
    import shutil

    from config import OUTPUT_DIR

    source = Path(vocals_path)
    final = OUTPUT_DIR / f"{job_id}_final.wav"
    vocals = OUTPUT_DIR / f"{job_id}_vocals.wav"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        check()
        report(2, 0.1, "Esporto la voce originale senza modificarla")
        shutil.copy2(source, final)
        check()
        shutil.copy2(source, vocals)
        check()
        report(2, 1.0, "Voce originale estratta")
    except BaseException:
        _remove_cancelled_outputs({"final": final, "vocals": vocals})
        raise
    return {
        "download_url": f"/download/{job_id}",
        "vocals_url": f"/download/{job_id}?kind=vocals",
        "output_ext": "wav",
        "preview": bool(preview),
    }


_STUDIO_SECTIONS = (("eq", "Equalizzatore"), ("comp", "Compressore"), ("filt", "Filtro"),
                    ("dist", "Distorsione"), ("robot", "Robot"), ("chorus", "Chorus"),
                    ("echo", "Eco"), ("rev", "Riverbero"))


def _apply_studio_fx(spec, audio, sr, cancel_event, report):
    """Effetti della scheda Studio sulla voce convertita (prima del mix).

    La catena arriva nello spec del job (impostata una volta nella scheda
    Studio, si applica da sola a ogni cover). Se qualcosa va storto si
    prosegue con la voce asciutta: un effetto mancante non deve buttare via
    una conversione gia' riuscita. Ritorna (audio, nomi effetti applicati).
    """
    fx_raw = (spec or {}).get("studio_fx")
    if not isinstance(fx_raw, dict) or not fx_raw.get("on"):
        return audio, []
    try:
        import studio_fx as studio_mod
        fx = studio_mod.validate_fx(fx_raw)
    except Exception:  # noqa: BLE001
        return audio, []
    if not fx["on"]:
        return audio, []
    applied = [label for key, label in _STUDIO_SECTIONS if fx[key]["on"]]
    if not applied:
        return audio, []
    look = str((spec or {}).get("studio_look") or "").strip()
    try:
        report(1, 1.0, "Effetti Studio" + (f" ({look})" if look else "") + ": " + ", ".join(applied))

        def _cb(frac, label):
            if cancel_event is not None and cancel_event.is_set():
                raise studio_mod._Cancelled()
            try:
                report(1, 1.0, f"Studio: {label}")
            except Exception:  # noqa: BLE001
                pass

        out = studio_mod.apply_fx(audio, sr, fx, cancel_event=cancel_event, progress_cb=_cb)
        report(1, 1.0, "Effetti Studio applicati")
        return out, applied
    except Exception:  # noqa: BLE001
        if cancel_event is not None and cancel_event.is_set():
            from pipeline.separate import Cancelled
            raise Cancelled()
        try:
            report(1, 1.0, "Effetti Studio non applicati: proseguo con la voce originale")
        except Exception:  # noqa: BLE001
            pass
        return audio, []


def _backing_activity_stats(lead_audio, backing_audio, sr, window_seconds=0.5, min_ratio=0.035):
    import numpy as np

    lead = np.asarray(lead_audio, dtype=np.float64)
    backing = np.asarray(backing_audio, dtype=np.float64)
    length = min(len(lead), len(backing))
    if length == 0 or sr <= 0:
        return 0.0, 0, 0

    lead = lead[:length]
    backing = backing[:length]
    lead_rms = float(np.sqrt(np.mean(np.square(lead)) + 1e-12))
    backing_rms = float(np.sqrt(np.mean(np.square(backing)) + 1e-12))
    frame_length = max(1, int(sr * window_seconds))
    active_windows = 0
    total_windows = 0

    for start in range(0, length, frame_length):
        end = min(start + frame_length, length)
        if end - start < frame_length // 2:
            continue
        lead_window = lead[start:end]
        backing_window = backing[start:end]
        local_lead_rms = float(np.sqrt(np.mean(np.square(lead_window)) + 1e-12))
        local_backing_rms = float(np.sqrt(np.mean(np.square(backing_window)) + 1e-12))
        threshold = max(local_lead_rms, lead_rms) * min_ratio
        total_windows += 1
        if local_backing_rms >= threshold and local_backing_rms > 1e-6:
            active_windows += 1

    return backing_rms / max(lead_rms, 1e-6), active_windows, total_windows


def run_pipeline(job: dict, report, cancel_event, request_confirmation=None) -> dict:
    """Esegue il job e, a fine lavoro, rimette la GPU di default del thread."""
    from gpu_routes import use_gpu
    try:
        return _run_pipeline(job, report, cancel_event, request_confirmation)
    finally:
        use_gpu(None)


def _run_pipeline(job: dict, report, cancel_event, request_confirmation=None) -> dict:
    from gpu_routes import use_gpu, gpu_device
    import numpy as np
    import soundfile as sf
    from pipeline import dsp
    from pipeline.separate import separate_track, split_lead_backing_vocals, Cancelled
    from pipeline.convert import hub
    from pipeline.mix import mix_final
    from pipeline.params import parse_params

    spec = job["_spec"]
    job_id = job["id"]
    # Remix dalla cover finita: la "canzone" e' la cover stessa, la voce AI
    # dentro viene separata e tenuta tale e quale (niente riconversione)
    keep_voice = bool(spec.get("_remix_from_final"))
    song_path = Path(spec.get("_remix_from_final") or spec["_song_path"])
    params = parse_params(spec.get("params"))
    mode = spec["mode"]
    if mode == "rvc" and spec.get("model2") and params.voice_source_split:
        params = _source_split_conversion_params(params)
    if getattr(params, "expressive", False):
        # impostazioni anti-artefatto: pitch RMVPE (il FCPE segue male vibrato e
        # falsetto), indice soft (niente voce metallica), consonanti protette e
        # un filo di voce originale sotto per respiro e naturalezza
        from dataclasses import replace as _rep_expressive
        params = _rep_expressive(
            params,
            auto_tune=min(params.auto_tune, 0.15),
            pitch_method="rmvpe",
            filter_radius=max(params.filter_radius, 5),
            index_rate=min(params.index_rate, 0.55),
            protect=max(params.protect, 0.33),
            orig_mix=max(params.orig_mix, 0.04),
            vibrato=max(params.vibrato, 0.85),
            rms_mix_rate=min(params.rms_mix_rate, 0.2),
            reverb=max(params.reverb, 0.12),
        )
    if mode == "karaoke":
        # solo strumentale: la base intera, senza voce e senza separare i cori
        from dataclasses import replace
        params = replace(params, output_mode="cover", chorus_mode="off")

    # anteprima: lavora solo su un estratto (cosi' provi le impostazioni in pochi secondi)
    if params.preview:
        report(0, 0.0, "Preparo l'anteprima")
        song_path = make_clip(song_path, job_id, params.preview_start, params.preview_len)
        job["_orig_path"] = str(song_path)  # il confronto A/B usa lo stesso estratto

    def check():
        if cancel_event.is_set():
            raise Cancelled()

    # 1. separazione (con cache: la stessa canzone non viene separata due volte)
    report(0, 0.01, "Sto isolando la voce - Avvio")
    def _sep_cb(f, *args):
        msg = None
        try:
            for a in args or []:
                if isinstance(a, str) and a.strip():
                    msg = a.strip()
                    break
        except Exception:
            pass
        try:
            if msg:
                report(0, float(f), msg)
                return
        except Exception:
            pass
        try:
            report(0, float(f), "Sto isolando la voce - Elaborazione")
        except Exception:
            pass
    stems = separate_track(
        song_path, job_id,
        progress_cb=_sep_cb,
        shifts=params.demucs_shifts, overlap=params.demucs_overlap, cancel_event=cancel_event,
        model=params.sep_model, use_cache=params.use_cache,
        device=gpu_device("separate"),
    )
    job["cached"] = stems["cached"]  # dict condiviso col manager: assegnazione atomica
    check()
    if params.output_mode == "original_vocals":
        return _export_original_vocals(
            stems["vocals"], job_id, report, check, preview=params.preview
        )

    vocal_audio, sr = sf.read(stems["vocals"], dtype="float32")

    # pulizia cori e sottofondo vocale dalla voce separata (UVR BVE, voce principale)
    if params.remove_backing_vocals and not keep_voice and mode == "rvc":
        report(0, 0.0, "Rimuovo cori e sottofondo dalla voce (UVR BVE)")
        try:
            split = split_lead_backing_vocals(
                Path(stems["vocals"]), job_id,
                progress_cb=lambda f, message="Rimuovo cori e sottofondo dalla voce (UVR BVE)": report(0, f, message),
                cancel_event=cancel_event,
            )
            if split is not None and Path(split.get("lead", "")).exists():
                vocal_audio, sr = sf.read(split["lead"], dtype="float32")
                report(0, 1.0, "Cori e sottofondo rimossi dalla voce")
        except Exception as exc:
            report(0, 1.0, f"Rimozione cori non riuscita ({exc}); uso la voce separata com'è")

    use_gpu("convert")  # "Più GPU": da qui analisi e conversione girano sulla GPU di conversione

    backing_vocal_audio = None
    secondary_singer_mask = None
    if not keep_voice and mode == "rvc" and spec.get("model2") and params.voice_source_split:
        vocal_path = Path(stems["vocals"])
        report(0, 0.0, "Separo i cori e riconosco i cambi di cantante")
        try:
            split = split_lead_backing_vocals(
                vocal_path, job_id,
                progress_cb=lambda f, message="Separazione voce principale/cori": report(0, f, message),
                cancel_event=cancel_event,
            )
        except Exception as exc:
            # niente paura: se lo split fallisce si converte tutta la voce col modello 1
            from dataclasses import replace as _rep_split
            report(0, 1.0, f"Separazione cori non riuscita ({exc}); converto tutta la voce col modello 1")
            params = _rep_split(params, voice_source_split=False)
            spec = dict(spec)
            spec["model2"] = None
            split = None
        if split is not None:
            lead_audio, lead_sr = sf.read(split["lead"], dtype="float32")
            backing_vocal_audio, backing_sr = sf.read(split["backing"], dtype="float32")
            if lead_sr != sr:
                lead_audio = dsp.resample(lead_audio, lead_sr, sr)
            if backing_sr != sr:
                backing_vocal_audio = dsp.resample(backing_vocal_audio, backing_sr, sr)
        else:
            lead_audio = vocal_audio
            backing_vocal_audio = np.zeros_like(vocal_audio)
        backing_ratio, active_windows, total_windows = _backing_activity_stats(
            lead_audio, backing_vocal_audio, sr
        )
        from pipeline.speaker_diarization import detect_secondary_singer, route_converted_audio
        diarization = detect_secondary_singer(
            lead_audio,
            sr,
            cancel_check=check,
            progress_cb=lambda f: report(
                0, 1.0, f"Riconoscimento delle voci: {int(f * 100)}%"
            ),
        )
        if diarization is not None:
            secondary_singer_mask = diarization["mask"]
            report(
                0, 1.0,
                f"Due identita' vocali distinguibili in {diarization['windows']} finestre: "
                "la prima usa il modello 1, la seconda il modello 2",
            )
        else:
            report(
                0, 1.0,
                "Non distinguo con sufficiente sicurezza due identita' nella voce principale; "
                "mantengo il modello 1 e uso il modello 2 solo sui cori separati",
            )
        if total_windows == 0 or active_windows == 0:
            report(
                0, 1.0,
                f"Non rilevo cori distinti: {active_windows}/{total_windows} finestre attive "
                f"(livello medio {backing_ratio:.1%}); converto solo la voce principale",
            )
            backing_vocal_audio = None
        else:
            report(
                0, 1.0,
                f"Possibili cori rilevati: {active_windows}/{total_windows} finestre attive "
                f"(livello medio {backing_ratio:.1%}); applico il secondo modello",
            )
        if backing_vocal_audio is not None:
            # i cori vengono abbassati mentre canta la principale: niente doppia voce "sbavata"
            backing_vocal_audio = _duck_backing_vocal(lead_audio, backing_vocal_audio, sr)
            report(0, 1.0, "Cori ripuliti dalla voce principale (ducking)")
        vocal_audio = lead_audio
    elif not keep_voice and _should_offer_singer_confirmation(mode, spec.get("model2"), request_confirmation):
        from pipeline.speaker_diarization import detect_secondary_singer
        try:
            diarization = detect_secondary_singer(
                vocal_audio,
                sr,
                cancel_check=check,
                progress_cb=lambda f: report(
                    0, f, f"Riconoscimento delle voci: {int(f * 100)}%"
                ),
            )
        except ImportError as exc:
            report(0, 1.0, f"Rilevamento voci non disponibile: {exc}")
            diarization = None

        if diarization is not None:
            secondary_singer_mask = diarization["mask"]
            accepted = request_confirmation(
                job_id,
                {
                    "type": "multiple_singers",
                    "title": "Ho rilevato più voci",
                    "message": (
                        f"In “{job.get('name', 'questa canzone')}” ho rilevato "
                        "due cantanti distinti. Vuoi modificare la conversione "
                        "e scegliere un secondo modello prima di continuare?"
                    ),
                    "primary_model": spec["model"],
                    "secondary_model": None,
                },
                cancel_event,
            )
            check()
            if accepted and spec.get("model2"):
                params = _activate_detected_second_singer(params, spec)
            else:
                secondary_singer_mask = None

    # 1b. separazione dei cori: la voce principale viene convertita, i cori restano originali
    backing = None
    if not keep_voice and backing_vocal_audio is None and params.chorus_mode == "split" and np.ndim(vocal_audio) == 2 and np.shape(vocal_audio)[1] >= 2:
        from pipeline.mix import split_lead_backing
        lead, backing = split_lead_backing(vocal_audio, params.chorus_amount)
        if np.abs(backing).max() > 1e-4:
            report(1, 0.0, "Cori separati dalla voce principale")
        else:
            backing = None  # niente corali ai lati: meglio non toccare niente
    if backing is not None:
        vocal_audio = lead

    # 1c. analisi della voce: tonalita' (per l'auto-tune) e tono ideale per il modello
    if not keep_voice and (params.auto_tune > 0 or params.auto_tone):
        from dataclasses import replace
        from pipeline.convert import analyze_voice
        converter = None
        if mode == "rvc":
            from pipeline.convert import hub
            converter = hub.get(spec["model"])
            check()
        key, shift = analyze_voice(vocal_audio, sr, params, converter)
        msg = f"Tonalita': {key['name']}"
        if "shift" in key:
            msg += f" | tono ideale per la voce: {shift:+d} semitoni"
        report(1, 0.0, msg)
        params = replace(params, key_tonic=key["tonic"], key_mode=key["mode"], f0_up_key=shift)

    # 1d. cambio di tonalita' della canzone: voce e strumentale insieme
    instrumental_path = Path(stems["instrumental"])
    if params.key_shift:
        from pipeline import dsp
        report(1, 0.0, f"Cambio tonalita' della canzone: {params.key_shift:+d} semitoni")
        vocal_audio = np.asarray(dsp.pitch_shift(vocal_audio, sr, params.key_shift), dtype=np.float32)
        instrumental_path = _shifted_instrumental(instrumental_path, sr, params.key_shift, job_id)
        check()

    # 1d-bis. Remix: la voce viene convertita come nella cover, ma la base viene
    # riprocessata (filtri, stereo, saturazione) prima del mix finale.
    if isinstance(spec.get("_remix"), dict) and spec.get("_remix"):
        report(1, 0.0, "Remixo la base strumentale")
        instrumental_path = _remix_instrumental(instrumental_path, job_id, spec["_remix"], report, check)
        check()

    # 2. conversione
    converted2 = None
    cache_path = _converted_cache_path(job_id, spec, params)
    cached_conv = None
    if cache_path.exists() and _can_reuse_conversion_cache(params):
        try:
            cached_conv = np.load(cache_path)
            report(1, 0.0, "Conversione recuperata dalla cache (lavoro ripreso)")
        except Exception:
            cached_conv = None
    if keep_voice:
        # la voce separata dalla cover finita e' gia' la voce AI: si tiene com'e'
        report(1, 0.0, "Voce AI recuperata dalla cover finita")
        converted = np.asarray(vocal_audio, dtype=np.float32)
    elif cached_conv is not None:
        converted = cached_conv
    elif mode == "karaoke":
        # solo strumentale: la base senza voce (karaoke). Nessuna conversione.
        report(1, 0.0, "Strumentale pronto")
        converted = np.zeros(len(vocal_audio), dtype=np.float32)
    elif params.sections and mode == "rvc":
        # cantanti multipli: ogni sezione della canzone viene cantata da una voce diversa
        report(1, 0.0, "Conversione per sezioni")
        converted = _convert_sections(vocal_audio, sr, params, spec, report, check, cancel_event)
    elif mode == "rvc" and spec.get("model2") and params.voice_source_split:
        report(1, 0.0, "Caricamento modelli per i cantanti")
        m1 = hub.get(spec["model"])
        check()
        converted = m1.convert(
            vocal_audio, sr, params,
            progress_cb=lambda f: report(1, f * 0.5, "Conversione voce principale"), cancel_event=cancel_event,
        )
        m2 = None
        if secondary_singer_mask is not None:
            m2 = hub.get(spec["model2"])
            check()
            converted_secondary = m2.convert(
                vocal_audio, sr, _backing_conversion_params(params),
                progress_cb=lambda f: report(1, 0.5 + f * 0.25, "Conversione seconda voce"),
                cancel_event=cancel_event,
            )
            converted, converted2 = route_converted_audio(
                converted, converted_secondary, secondary_singer_mask
            )
        if backing_vocal_audio is not None:
            if m2 is None:
                m2 = hub.get(spec["model2"])
            check()
            p2 = _backing_conversion_params(params)
            converted_backing = m2.convert(
                backing_vocal_audio, sr, p2,
                progress_cb=lambda f: report(
                    1,
                    (0.75 if secondary_singer_mask is not None else 0.5)
                    + f * (0.25 if secondary_singer_mask is not None else 0.5),
                    "Conversione cori",
                ),
                cancel_event=cancel_event,
            )
            if converted2 is None:
                converted2 = converted_backing
            else:
                converted_backing = np.asarray(
                    dsp.fit_length(converted_backing, len(converted2)), dtype=np.float32
                )
                converted2 = converted2 + converted_backing
    elif mode == "rvc" and spec.get("model2"):
        # duetto: la stessa voce separata viene cantata da due modelli diversi
        from dataclasses import replace
        report(1, 0.0, "Caricamento modelli")
        m1 = hub.get(spec["model"])
        m2 = hub.get(spec["model2"])
        check()
        converted = m1.convert(
            vocal_audio, sr, params,
            progress_cb=lambda f: report(1, f * 0.5, "Conversione voce 1"), cancel_event=cancel_event,
        )
        check()
        p2 = replace(params, f0_up_key=max(-24, min(24, params.f0_up_key + params.duet_pitch2)))
        converted2 = m2.convert(
            vocal_audio, sr, p2,
            progress_cb=lambda f: report(1, 0.5 + f * 0.5, "Conversione voce 2"), cancel_event=cancel_event,
        )
    elif mode == "rvc":
        report(1, 0.0, "Caricamento modello")
        model = hub.get(spec["model"])
        check()
        report(1, 0.0, "Conversione vocale")
        def _conv_cb(f):
            try:
                report(1, f, "Conversione vocale")
            except Exception:
                pass
        converted = model.convert(
            vocal_audio, sr, params,
            progress_cb=_conv_cb,
            cancel_event=cancel_event,
        )
    else:
        report(1, 0.0, "Conversione vocale (Seed-VC)")
        engine = _seedvc()
        ref_audio, _ = sf.read(spec["_ref_path"], dtype="float32")
        converted = engine.convert(vocal_audio, ref_audio, sr)
    check()

    # 1e. plugin: script dell'utente che aggiungono un effetto alla voce convertita
    if params.plugins:
        from pipeline import plugins as plugin_mod
        converted, applied = plugin_mod.apply_all(converted, sr, params, only=params.plugins)
        if applied:
            report(1, 1.0, f"Plugin applicati: {', '.join(applied)}")

    # la voce convertita resta in cache: se il PC si spegne, la ripresa non rifa la conversione
    if cache_path is not None and converted is not None and len(converted) and _can_reuse_conversion_cache(params):
        try:
            np.save(cache_path, np.asarray(converted, dtype=np.float32))
        except OSError:
            pass

    # 1g. protezione voce: attenua gli artefatti tipici RVC (clipping, picchi,
    # silenzi, salti d'ottava, sibilanti) prima di Studio/mix. Si applica
    # solo alla voce convertita (non alla base strumentale).
    _prosody_ref = None
    _prosody_out = None
    if mode != "karaoke" and converted is not None and len(converted):
        from pipeline import dsp
        try:
            converted = dsp.highpass(converted, sr, 40.0)
            de_ess_amt = float(getattr(params, "de_ess", 0.0) or 0.0)
            breath_amt = float(getattr(params, "breath", 0.0) or 0.0)
            if getattr(params, "expressive", False):
                de_ess_amt = max(de_ess_amt, 0.4)
                breath_amt = max(breath_amt, 0.15)
            if de_ess_amt > 0:
                converted = dsp.de_esser(converted, sr, de_ess_amt)
            if breath_amt > 0:
                converted = dsp.reduce_breath(converted, sr, breath_amt)
            if getattr(params, "octave_guard", True):
                ref_f0 = spec.get("_ref_f0")
                out_f0 = spec.get("_out_f0")
                if ref_f0 is None or out_f0 is None:
                    # le tracce F0 non vengono salvate nel job: calcolale ora
                    # (voce originale contro voce convertita, stessi istanti)
                    try:
                        ref_f0 = _track_f0(vocal_audio, sr)
                        out_f0 = _track_f0(converted, sr)
                    except Exception:
                        ref_f0 = out_f0 = None
                if ref_f0 is not None and out_f0 is not None:
                    _prosody_ref, _prosody_out = ref_f0, out_f0
                    regions = dsp.find_octave_errors(out_f0, ref_f0, expected_shift=params.f0_up_key)
                    if regions:
                        converted = dsp.fix_pitch_regions(converted, sr, regions)
            converted = _declick(converted, sr)
            converted = dsp.soft_limit(converted, 0.98)
        except Exception:
            pass

    # 1g-bis. Voce espressiva v2: trapianto di prosodia (micro-intonazione
    # originale, sync intatto), trapianto di inviluppo spettrale (via il
    # metallo RVC), consonanti/respiro veri adattivi sotto la voce, poi la
    # catena realismo (dinamica delle frasi, compressione parallela dolce)
    if getattr(params, "expressive", False) and mode != "karaoke" and not keep_voice \
            and converted is not None and len(converted):
        try:
            converted = _prosody_transplant(converted, vocal_audio, sr,
                                            ref_f0=_prosody_ref, out_f0=_prosody_out)
        except Exception:
            pass
        try:
            converted = _spectral_transplant(converted, vocal_audio, sr)
        except Exception:
            pass
        try:
            converted = _realism_blend(converted, vocal_audio, sr)
        except Exception:
            pass
        try:
            converted = _expressive_voice(converted, sr)
        except Exception:
            pass
        try:
            converted = _onset_realism(converted, sr)
            report(1, 1.0, "Voce espressiva applicata (realismo v3: prosodia, timbro, attacchi)")
        except Exception:
            pass

    # 1f. effetti Studio: la catena impostata nella scheda Studio si applica
    # da sola alla voce convertita (dopo la cache, cosi' resta "asciutta" e
    # si puo' rifare il mix con effetti diversi senza riconvertire)
    studio_applied = []
    if mode != "karaoke" and converted is not None and len(converted):
        converted, studio_applied = _apply_studio_fx(spec, converted, sr, cancel_event, report)
    if studio_applied and converted2 is not None and len(converted2):
        converted2, _ = _apply_studio_fx(spec, converted2, sr, cancel_event, report)

    # 3. mix finale
    report(2, 0.0, "Mix finale")
    out = mix_final(converted, instrumental_path, sr, job_id, params, vocal2=converted2,
                    backing=backing)
    report(2, 1.0, "Mix finale")

    # 4. copertina: la stessa immagine che si vede nella lista finisce dentro il file
    try:
        check()
        _add_cover_art(job, song_path, out, cancel_event=cancel_event)
        check()
    except Cancelled:
        _remove_cancelled_outputs(out)
        raise
    # 4b. per TUTTI i lavori nati da un video creo anche l'MP4 finale (video
    # originale + audio appena mixato, logo BlackBone incluso): cosi' in Coda
    # il risultato si puo' guardare, non solo ascoltare — anche quando il
    # formato audio scelto e' mp3/wav/flac (stesso file *_withvoice.mp4
    # dell'endpoint /queue/{id}/make-video: se esiste gia', viene riusato)
    video_file = False
    if spec.get("_video_src") and not params.preview:
        video_file = _mux_final_video(spec, job_id, out["final"], report)
    return {
        "download_url": f"/download/{job_id}",
        "vocals_url": f"/download/{job_id}?kind=vocals",
        "output_ext": out["final"].suffix.lstrip("."),
        "preview": bool(params.preview),
        "studio_applied": studio_applied,
        "video_file": video_file,
    }


def _mux_final_video(spec: dict, job_id: str, audio_final, report) -> bool:
    """MP4 finale: immagini del video sorgente + audio appena mixato, in
    OUTPUT_DIR/<job>_withvoice.mp4 (lo stesso file che serve /queue/{id}/video-file).
    Copia il video se e' gia' H.264, altrimenti ricodifica: deve aprirsi ovunque.
    Alla fine ci brucia sopra il logo BlackBone in basso a destra (in automatico):
    se la marchiatura fallisce resta il video senza logo, ma il job e' salvo."""
    import os
    import shutil
    import subprocess

    video_path = Path(spec.get("_video_src") or "")
    if not video_path.exists() or not Path(audio_final).exists():
        return False
    out_path = OUTPUT_DIR / f"{job_id}_withvoice.mp4"
    marker = OUTPUT_DIR / f".{job_id}_withvoice.branded"
    from pipeline.mix import find_ffmpeg
    ff = find_ffmpeg()
    if not ff:
        return False

    def brand(path: Path) -> None:
        """Logo in basso a destra su `path` (sostituito se la codifica riesce)."""
        try:
            import logoburn
            tmp = OUTPUT_DIR / f"{job_id}_withvoice_logo.mp4"
            if logoburn.burn_logo(path, tmp, ff=ff):
                tmp.replace(path)
        except Exception:  # noqa: BLE001
            pass
        try:
            marker.write_text("1", encoding="ascii")
        except Exception:  # noqa: BLE001
            pass

    if out_path.exists() and out_path.stat().st_size > 4096:
        if not marker.exists():
            brand(out_path)
        return True
    report(2, 1.0, "Video finale con la voce")
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

    def run(args, timeout=1800):
        try:
            return subprocess.run(args, capture_output=True, timeout=timeout, **kw).returncode == 0
        except Exception:  # noqa: BLE001
            return False

    def is_h264(p: Path) -> bool:
        probe = str(Path(ff).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
        if not Path(probe).exists():
            probe = shutil.which("ffprobe") or ""
        if not probe:
            return False
        try:
            r = subprocess.run([probe, "-hide_banner", "-loglevel", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(p)],
                               capture_output=True, timeout=60, **kw)
            return r.stdout.decode("utf-8", "replace").strip().lower() == "h264"
        except Exception:  # noqa: BLE001
            return False

    base = [ff, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_path), "-i", str(audio_final),
            "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    ok = run([*base, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
              "-movflags", "+faststart", str(out_path)])
    if not (ok and out_path.exists() and out_path.stat().st_size > 4096 and is_h264(out_path)):
        out_path.unlink(missing_ok=True)
        ok = run([*base, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                  "-pix_fmt", "yuv420p", "-vf", "scale=min(1920\\,iw):-2",
                  "-c:a", "aac", "-b:a", "192k",
                  "-movflags", "+faststart", str(out_path)])
    if not (ok and out_path.exists() and out_path.stat().st_size > 4096):
        out_path.unlink(missing_ok=True)
        return False
    brand(out_path)
    return True


def _add_cover_art(job: dict, song_path, out: dict, cancel_event=None) -> None:
    """Incasta la copertina nel brano esportato. Se non si puo', la salva a fianco."""
    try:
        import coverart
    except Exception as e:  # noqa: BLE001
        if cancel_event is not None and cancel_event.is_set():
            from pipeline.separate import Cancelled
            raise Cancelled() from e
        print("[runner] copertina non riuscita:", e)
        return

    try:
        if cancel_event is not None and cancel_event.is_set():
            from pipeline.separate import Cancelled
            raise Cancelled()
        name = str(job.get("name") or "").strip() or Path(song_path).stem
        title = Path(name).stem or name
        seed = f"{job.get('id', '')}|{name}" or title
        # copertina vera scelta dall'utente (Spotify, YouTube...): nome, artista e immagine
        art = job.get("art") if isinstance(job.get("art"), dict) else {}
        art_png = None
        art_artist = "BlackBone AI"
        if art:
            title = str(art.get("title") or "").strip() or title
            art_artist = str(art.get("artist") or "").strip() or art_artist
            try:
                import streaming
                cp = streaming.cover_path(str(art.get("cover_id") or ""))
                if cp is not None:
                    art_png = cp.read_bytes()
            except Exception as e:  # noqa: BLE001
                print("[runner] copertina scelta non letta:", e)
        for key in ("final", "vocals"):
            if cancel_event is not None and cancel_event.is_set():
                from pipeline.separate import Cancelled
                raise Cancelled()
            p = out.get(key)
            if not p:
                continue
            coverart.decorate(p, seed=seed, text=title, title=title, artist=art_artist,
                              cancel_event=cancel_event, png=art_png)
    except coverart.CoverCancelled:
        from pipeline.separate import Cancelled
        raise Cancelled()
    except Exception as e:  # noqa: BLE001
        if cancel_event is not None and cancel_event.is_set():
            from pipeline.separate import Cancelled
            raise Cancelled() from e
        print("[runner] copertina non riuscita:", e)


def _remove_cancelled_outputs(out: dict) -> None:
    for path in out.values():
        if not path:
            continue
        target = Path(path)
        for candidate in (target, target.with_suffix(".jpg")):
            try:
                candidate.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[runner] output annullato non eliminato ({candidate}): {exc}")


# ----------------------------------------------------------------- helper
def _converted_cache_path(job_id: str, spec: dict, params) -> "Path | None":
    """Percorso della cache della voce convertita: se il lavoro si interrompe, la ripresa la riusa."""
    import hashlib
    import json
    from config import CACHE_DIR
    try:
        key = json.dumps({"m": spec.get("model"), "m2": spec.get("model2"),
                          "p": params.to_dict()}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return CACHE_DIR / f"conv_{job_id}_{h}.npy"


def _fade_edges(x, sr: int, ms: float = 3.0) -> "np.ndarray":
    """Sfuma i bordi di un pezzo (3 ms): evita lo 'scatto' dove una sezione finisce e l'altra inizia."""
    import numpy as np
    y = np.asarray(x, dtype=np.float32)
    n = len(y)
    f = min(max(1, int(sr * ms / 1000.0)), n // 2)
    if f <= 1 or n < 8:
        return y
    env = np.ones(n, dtype=np.float32)
    env[:f] = np.linspace(0.0, 1.0, f, dtype=np.float32)
    env[-f:] = np.linspace(1.0, 0.0, f, dtype=np.float32)
    if y.ndim == 2:
        return (y * env[:, None]).astype(np.float32)
    return (y * env).astype(np.float32)


def _shifted_instrumental(path: Path, sr: int, semitones: int, job_id: str) -> Path:
    """Traspone lo strumentale della canzone (cambio di tonalita') e lo salva in cache."""
    import numpy as np
    import soundfile as sf
    from config import CACHE_DIR
    from pipeline import dsp
    data, file_sr = sf.read(str(path), dtype="float32")
    if file_sr != sr:
        data = dsp.resample(data, file_sr, sr)
    shifted = dsp.pitch_shift(data, sr, semitones)
    out = CACHE_DIR / f"{job_id}_base_{semitones:+d}st.wav"
    sf.write(str(out), np.asarray(shifted, dtype=np.float32), sr, subtype="PCM_16")
    return out


def _convert_sections(vocal_audio, sr: int, params, spec: dict, report, check, cancel_event):
    """Converte la voce sezione per sezione: ogni intervallo marcato puo' avere una voce diversa.

    I tratti non coperti dalle sezioni usano la voce principale del lavoro.
    """
    import numpy as np
    from pipeline.convert import hub
    n = len(vocal_audio)
    default_model = spec.get("model")
    pieces = []           # (inizio, fine, modello)
    pos = 0
    for sec in params.sections:
        s0 = int(max(0.0, float(sec.get("start", 0.0))) * sr)
        s1 = int(float(sec.get("end", 0.0)) * sr)
        s0 = max(0, min(n, s0))
        s1 = max(0, min(n, s1))
        if s1 <= s0:
            continue
        if s0 > pos:
            pieces.append((pos, s0, default_model))
        pieces.append((s0, s1, sec.get("model") or default_model))
        pos = s1
    if pos < n:
        pieces.append((pos, n, default_model))
    if not pieces:
        return None
    # unisce i tratti consecutivi con la stessa voce (meno conversioni = meno artefatti)
    merged = []
    for piece in pieces:
        if merged and merged[-1][2] == piece[2] and merged[-1][1] == piece[0]:
            merged[-1] = (merged[-1][0], piece[1], piece[2])
        else:
            merged.append(piece)
    out = np.zeros_like(np.asarray(vocal_audio, dtype=np.float32))
    total = sum(e - s for s, e, _m in merged) or 1
    done = 0
    for (s0, s1, model_name) in merged:
        check()
        model = hub.get(model_name) if model_name else None
        if model is None:
            raise ValueError(f"Modello '{model_name}' non trovato")
        seg = np.asarray(vocal_audio[s0:s1], dtype=np.float32)
        conv = model.convert(
            seg, sr, params,
            progress_cb=lambda f, a=s0, b=s1: report(1, (done + (b - a) * f) / total,
                                                     f"Conversione sezione {a / sr:.0f}s-{b / sr:.0f}s"),
            cancel_event=cancel_event,
        )
        piece = np.asarray(conv, dtype=np.float32)
        if out.ndim == 2:
            # il modello lavora in mono: la sezione stereo prende la stessa voce su entrambi i canali
            if piece.ndim == 1:
                piece = np.repeat(piece[:, None], out.shape[1], axis=1)
            elif piece.shape[1] != out.shape[1]:
                piece = np.repeat(piece[:, :1], out.shape[1], axis=1)
        elif piece.ndim == 2:
            piece = piece.mean(axis=1)
        piece = _fade_edges(piece, sr)
        if len(piece) != s1 - s0:
            piece = np.resize(piece, (s1 - s0,) + piece.shape[1:])
        out[s0:s1] = piece
        done += s1 - s0
        report(1, done / total, f"Conversione sezioni ({done / total:.0%})")
    return out


def make_clip(song_path: Path, job_id: str, start: float, length: float) -> Path:
    """Ritaglia [start, start+length] s della canzone in un wav stereo 44.1 kHz."""
    import subprocess
    import os
    from config import UPLOADS_DIR
    from pipeline.mix import find_ffmpeg
    out = UPLOADS_DIR / f"{job_id}_anteprima.wav"
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("Per l'anteprima serve ffmpeg (l'installer lo include).")
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{length:.2f}",
                        "-i", str(song_path), "-vn", "-ac", "2", "-ar", "44100", str(out)],
                       capture_output=True, **kw)
    if r.returncode != 0 or not out.exists() or out.stat().st_size < 20_000:
        raise ValueError("Anteprima non possibile: il punto di inizio e' oltre la fine della canzone.")
    return out


_seedvc_engine = None


def _seedvc():
    global _seedvc_engine
    if _seedvc_engine is None:
        from pipeline.convert import SeedVCConverter
        _seedvc_engine = SeedVCConverter()
    return _seedvc_engine


def find_output(job_id: str, kind: str = "final") -> Path | None:
    for ext in ("mp3", "flac", "wav"):
        p = OUTPUT_DIR / f"{job_id}_{kind}.{ext}"
        if p.exists():
            return p
    return None
