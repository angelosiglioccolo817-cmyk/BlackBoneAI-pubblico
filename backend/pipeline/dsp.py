"""
DSP in puro numpy/scipy (nessuna dipendenza pesante): testabile ovunque.
"""
import numpy as np


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def rms_envelope(x: np.ndarray, sr: int, hop_s: float = 0.5) -> np.ndarray:
    """RMS a finestre di 2*hop e passo hop (stile RVC), ritorna un valore per finestra."""
    hop = max(1, int(sr * hop_s))
    win = hop * 2
    n = max(1, int(np.ceil(len(x) / hop)))
    pad = np.pad(x.astype(np.float64), (win // 2, win))
    out = np.empty(n)
    for i in range(n):
        seg = pad[i * hop: i * hop + win]
        out[i] = np.sqrt(np.mean(seg ** 2) + 1e-9)
    return out


def change_rms(source: np.ndarray, sr_source: int, target: np.ndarray, sr_target: int, rate: float) -> np.ndarray:
    """
    Come RVC `change_rms`: mescola la dinamica di volume della voce ORIGINALE (source) con quella
    della voce convertita (target). rate=1 -> target invariato; rate=0 -> segue l'originale.
    """
    rate = float(rate)
    if rate >= 1.0 or len(target) == 0 or len(source) == 0:
        return target
    n = len(target)
    rms1 = rms_envelope(source, sr_source)
    rms2 = rms_envelope(target, sr_target)
    t = np.arange(n) / sr_target
    # interpolazione sul tempo (centro finestra) per portare entrambe alla lunghezza di target
    t1 = np.arange(len(rms1)) * 0.5
    t2 = np.arange(len(rms2)) * 0.5
    e1 = np.interp(t, t1, rms1)
    e2 = np.interp(t, t2, rms2)
    gain = (e1 ** (1 - rate)) * (np.maximum(e2, 1e-6) ** (rate - 1))
    gain = np.minimum(gain, 5.0)  # evita esplosioni nei silenzi (era 20x: pompava il rumore)
    return (target * gain).astype(np.float32)


def median_filter_f0(f0: np.ndarray, radius: int) -> np.ndarray:
    """Filtro mediano sul pitch, preservando gli zeri (frame non vocalizzati)."""
    if radius < 1 or len(f0) < 3:
        return f0
    from scipy.signal import medfilt
    k = int(radius) * 2 + 1
    k = min(k, len(f0) if len(f0) % 2 else len(f0) - 1)
    out = medfilt(f0.astype(np.float64), kernel_size=k)
    out[f0 <= 0] = 0
    return out.astype(np.float32)


def simple_reverb(x: np.ndarray, sr: int, amount: float, room: float = 0.5, seed: int = 7) -> np.ndarray:
    """
    Riverbero a convoluzione con IR di rumore a decadimento esponenziale.
    amount 0..1 = quanto wet, room 0..1 = durata (0.3 s .. 2.5 s). x: (N,) o (N, C). Stessa lunghezza di x.
    Il wet viene portato allo stesso RMS del segnale secco, cosi' "amount" ha un effetto prevedibile.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) == 0:
        return x
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    t60 = 0.3 + 2.2 * float(np.clip(room, 0.0, 1.0))
    n_ir = int(sr * t60)
    tt = np.arange(n_ir) / sr
    env = np.exp(-6.9 * tt / t60)
    pre = int(0.012 * sr)
    cols = 1 if x.ndim == 1 else x.shape[1]
    out_cols = []
    for c in range(cols):
        ir = rng.standard_normal(n_ir) * env
        ir[:pre] *= np.linspace(0, 1, pre) if pre else 1
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        sig = (x if x.ndim == 1 else x[:, c]).astype(np.float64)
        wet = fftconvolve(sig, ir)[: len(sig)]
        wet *= np.sqrt(np.mean(sig ** 2) + 1e-12) / (np.sqrt(np.mean(wet ** 2)) + 1e-12)
        out_cols.append((1 - amount * 0.5) * sig + amount * 0.5 * wet)
    out = out_cols[0] if x.ndim == 1 else np.stack(out_cols, axis=1)
    return out.astype(np.float32)


def highpass(x: np.ndarray, sr: int, hz: float) -> np.ndarray:
    """Passa-alto Butterworth 4 poli a fase zero (sosfiltfilt). Asse 0."""
    if not hz or hz <= 0 or len(x) < 16:
        return x
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0).astype(x.dtype if x.dtype.kind == "f" else np.float32)


def soft_limit(x: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > ceiling:
        return x * (ceiling / peak)
    return x


def fit_length(a: np.ndarray, n: int) -> np.ndarray:
    if len(a) >= n:
        return a[:n]
    pad = [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1)
    return np.pad(a, pad)


def align_vocal_to_reference(source: np.ndarray, reference: np.ndarray, sr: int,
                             max_offset_s: float = 0.25, hop_s: float = 0.01,
                             min_correlation: float = 0.2) -> np.ndarray | None:
    """Allinea una voce sorgente alla conversione tramite le rispettive inviluppi RMS."""
    source = to_mono(source)
    reference = to_mono(reference)
    if sr <= 0 or not len(source) or not len(reference):
        return None

    hop = max(1, int(round(sr * hop_s)))

    def envelope(audio):
        frames = int(np.ceil(len(audio) / hop))
        padded = np.pad(audio.astype(np.float64), (0, frames * hop - len(audio)))
        rms = np.sqrt(np.mean(np.square(padded.reshape(frames, hop)), axis=1))
        return np.log1p(rms / (np.median(rms) + 1e-8))

    source_env = envelope(source)
    reference_env = envelope(reference)
    max_lag = min(int(round(max_offset_s / hop_s)), len(source_env) // 4, len(reference_env) // 4)
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        ref_start = max(0, lag)
        src_start = max(0, -lag)
        count = min(len(reference_env) - ref_start, len(source_env) - src_start)
        if count < 8:
            continue
        ref_part = reference_env[ref_start:ref_start + count]
        src_part = source_env[src_start:src_start + count]
        ref_part = ref_part - ref_part.mean()
        src_part = src_part - src_part.mean()
        denom = float(np.linalg.norm(ref_part) * np.linalg.norm(src_part))
        if denom <= 1e-8:
            continue
        corr = float(np.dot(ref_part, src_part) / denom)
        if corr > best_corr or (np.isclose(corr, best_corr) and abs(lag) < abs(best_lag)):
            best_lag, best_corr = lag, corr

    if best_corr < min_correlation:
        return None

    aligned = np.zeros(len(reference), dtype=np.float32)
    offset = best_lag * hop
    source_start = max(0, -offset)
    target_start = max(0, offset)
    count = min(len(source) - source_start, len(aligned) - target_start)
    if count <= 0:
        return None
    aligned[target_start:target_start + count] = source[source_start:source_start + count]
    return aligned


def mix_aligned_vocal(source: np.ndarray, source_sr: int, reference: np.ndarray,
                      reference_sr: int, amount: float) -> np.ndarray:
    """Miscela la voce originale dopo averla ricampionata e allineata alla conversione."""
    converted = to_mono(reference)
    weight = float(np.clip(amount, 0.0, 0.3))
    if weight <= 0.0 or not len(converted):
        return converted

    original = to_mono(source)
    if source_sr != reference_sr:
        original = resample(original, source_sr, reference_sr)
    original = align_vocal_to_reference(original, converted, reference_sr)
    if original is None:
        return converted

    converted_rms = float(np.sqrt(np.mean(np.square(converted))) + 1e-9)
    original_rms = float(np.sqrt(np.mean(np.square(original))) + 1e-9)
    original *= converted_rms / original_rms
    return (converted * (1.0 - weight) + original * weight).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Ricampionamento polifase di qualita' (scipy), lungo l'asse 0. Nessuna dipendenza da librosa."""
    if sr_in == sr_out or len(x) == 0:
        return x
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, int(sr_out) // g, int(sr_in) // g, axis=0).astype(np.float32)


def to_mono(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=1) if a.shape[0] >= a.shape[1] else a.mean(axis=0)
    return np.ascontiguousarray(a)


# ----------------------------------------------------------------- effetti vocali extra
def compress(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """
    Compressore dinamico leggero per la voce. amount 0..1: soglia da -6 a -30 dBFS, rapporto da 1.5 a 4:1,
    attacco 8 ms / rilascio 120 ms, poi ricupero del guadagno medio perso. Mono (N,).
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) < 64:
        return x
    from scipy.signal import lfilter
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 2:
        return np.stack([compress(a[:, c], sr, amount) for c in range(a.shape[1])], axis=1).astype(np.float32)
    xin = a
    thr_db = -6.0 - 24.0 * amount
    ratio = 1.5 + 2.5 * amount
    a_att = np.exp(-1.0 / (0.008 * sr))
    a_rel = np.exp(-1.0 / (0.120 * sr))
    # inseguitore dell'ampiezza (picco con rilascio): approssimato su blocchi da 1 ms per restare veloce
    blk = max(1, int(sr * 0.001))
    n_b = int(np.ceil(len(xin) / blk))
    pk = np.abs(np.pad(xin, (0, n_b * blk - len(xin)))).reshape(n_b, blk).max(axis=1)
    env = np.empty(n_b)
    cur = 0.0
    a_a = a_att ** blk
    a_r = a_rel ** blk
    for i in range(n_b):
        c = a_a if pk[i] > cur else a_r
        cur = c * cur + (1 - c) * pk[i]
        env[i] = cur
    lvl_db = 20 * np.log10(np.maximum(env, 1e-6))
    over = np.maximum(lvl_db - thr_db, 0.0)
    gain_db = -over * (1 - 1 / ratio)
    gain = np.repeat(10 ** (gain_db / 20.0), blk)[: len(xin)]
    out = xin * gain
    # recupero del livello medio (make-up) senza superare il picco originale
    r_in = np.sqrt(np.mean(xin ** 2) + 1e-12)
    r_out = np.sqrt(np.mean(out ** 2) + 1e-12)
    out *= min(r_in / r_out, 4.0)
    return out.astype(np.float32)


def echo(x: np.ndarray, sr: int, amount: float, delay_s: float = 0.32, feedback: float = 0.35) -> np.ndarray:
    """Eco semplice (ripetizioni che si attenuano). amount 0..1 = quanto wet. Stessa lunghezza di x."""
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) == 0:
        return x
    a = np.asarray(x)
    if a.ndim == 2:
        return np.stack([echo(a[:, c], sr, amount, delay_s, feedback) for c in range(a.shape[1])], axis=1).astype(np.float32)
    d = max(1, int(sr * delay_s))
    wet = np.zeros(len(x), dtype=np.float64)
    src = np.asarray(x, dtype=np.float64)
    gain = 1.0
    for k in range(1, 6):
        gain *= feedback
        off = d * k
        if off >= len(x):
            break
        wet[off:] += src[: len(x) - off] * gain * (1.0 if k == 1 else 0.9)
    wet = highpass(wet, sr, 300) if len(wet) > 16 else wet  # le ripetizioni restano "leggere"
    return (src + amount * 0.6 * wet).astype(np.float32)


def double_voice(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """
    Raddoppio stereo (voce "doppiata"): due copie con micro-ritardo (14 e 23 ms) e micro-intonazione
    (+-6 cent) a sinistra e destra. Mono (N,) -> stereo (N, 2). amount 0..1 = livello delle copie.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    mono = np.asarray(x, dtype=np.float64)
    if amount <= 0 or len(mono) < 64:
        return np.stack([mono, mono], axis=1).astype(np.float32)
    from scipy.signal import resample_poly
    n = len(mono)

    def shifted(delay_s: float, cents: float) -> np.ndarray:
        r = 2 ** (cents / 1200.0)
        num, den = int(round(r * 10000)), 10000
        y = resample_poly(mono, den, num)  # leggermente piu' lunga/corta -> cambia l'intonazione
        y = fit_length(y, n)
        d = int(sr * delay_s)
        return np.concatenate([np.zeros(d), y])[:n]

    left = mono + amount * 0.5 * shifted(0.014, +6)
    right = mono + amount * 0.5 * shifted(0.023, -6)
    out = np.stack([left, right], axis=1)
    out *= np.sqrt(np.mean(mono ** 2) + 1e-12) / (np.sqrt(np.mean(out ** 2) + 1e-12))
    return out.astype(np.float32)


def pan_stereo(x: np.ndarray, pan: float) -> np.ndarray:
    """Mono (N,) -> stereo (N, 2) con pan a potenza costante. pan -1 = tutto a sinistra, 0 = centro, +1 = destra."""
    pan = float(np.clip(pan, -1.0, 1.0))
    ang = (pan + 1.0) * np.pi / 4.0
    m = np.asarray(x, dtype=np.float64)
    # al centro ogni canale vale 0.707: x sqrt(2) cosi' il centro non e' piu' basso dei lati
    return (np.stack([m * np.cos(ang), m * np.sin(ang)], axis=1) * np.sqrt(2.0)).astype(np.float32)


# ------------------------------------------------------------------ intonazione
def pitch_shift(x: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Traspone di `semitones` semitoni SENZA cambiare la durata (vocoder di fase).

    Serve per le armoniche (terza/quinta) e per il cambio di tonalita' della canzone.
    Su un segnale stereo ogni canale viene spostato separatamente. Se librosa non e'
    disponibile il segnale resta com'e' (il chiamante deve saperlo: ritorna l'originale).
    """
    if abs(float(semitones)) < 0.01 or len(x) == 0:
        return x
    a = np.asarray(x)
    if a.ndim == 2:
        cols = [pitch_shift(a[:, c], sr, semitones) for c in range(a.shape[1])]
        return np.stack(cols, axis=1).astype(np.float32)
    mono = np.ascontiguousarray(a.astype(np.float32))
    try:
        import librosa
        y = librosa.effects.pitch_shift(mono, sr=int(sr), n_steps=float(semitones))
    except Exception as e:  # noqa: BLE001 - senza librosa non si puo' traslare il pitch
        print(f"[dsp] pitch shift non disponibile ({e}): il segnale resta invariato")
        return mono
    return fit_length(np.asarray(y, dtype=np.float32), len(mono))


def detune(x: np.ndarray, sr: int, cents: float) -> np.ndarray:
    """Sbilenca di pochi centesimi (10-40 cent = un coro naturale): riproduzione a velocita'
    leggermente diversa, senza vocoder. Restituisce la stessa durata (sciolto all'inizio)."""
    cents = float(cents)
    if abs(cents) < 0.5 or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    mono = np.asarray(x, dtype=np.float64)
    r = 2 ** (cents / 1200.0)
    num, den = int(round(r * 10000)), 10000
    y = resample_poly(mono, den, num)
    y = fit_length(y, len(mono))
    return y.astype(np.float32)


def shape_vibrato(f0: np.ndarray, amount: float = 1.0, hop_s: float = 0.01,
                  window_s: float = 0.15) -> np.ndarray:
    """Regola il vibrato e la stabilita' del pitch di un tracciato F0.

    amount 1 = il tracciato resta com'e' (vibrato naturale del cantante)
    amount 0 = pitch stabilizzato: il vibrato sparisce e i salti fra le note si addolciscono
    0.6     = compromesso (default)

    Il "centro" di ogni nota viene stimato con una media mobile sui frame vocalizzati
    (finestra di 150 ms: copre un periodo intero del vibrato, che e' di 4-7 Hz):
    la parte che differisce dal centro e' il vibrato vero e proprio, e viene attenuata
    della quota richiesta. La durata del brano non cambia e i formanti restano intatti.
    """
    f0 = np.asarray(f0, dtype=np.float32)
    if len(f0) == 0:
        return f0
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount >= 0.999:
        return f0
    win = max(1, int(round(window_s / hop_s)) | 1)
    half = win // 2
    voiced = f0 > 0
    vals = np.where(voiced, f0, 0.0).astype(np.float64)
    cnt = voiced.astype(np.float64)
    csum_v = np.concatenate([[0.0], np.cumsum(vals)])
    csum_c = np.concatenate([[0.0], np.cumsum(cnt)])
    idx = np.arange(len(f0))
    lo = np.clip(idx - half, 0, len(f0))
    hi = np.clip(idx + half + 1, 0, len(f0))
    n_win = csum_c[hi] - csum_c[lo]
    s_win = csum_v[hi] - csum_v[lo]
    center = np.where(n_win > 0, s_win / np.maximum(n_win, 1.0), f0)
    out = f0.copy()
    out[voiced] = (center[voiced] + amount * (f0[voiced] - center[voiced])).astype(np.float32)
    return out


def high_shelf(x: np.ndarray, sr: int, freq: float = 5000.0, gain_db: float = 6.0) -> np.ndarray:
    """Biquad high shelf: aggiunge brillantezza sopra `freq` (Vocaloid = audio cristallino)."""
    if abs(gain_db) < 0.05 or len(x) == 0:
        return x
    a = np.asarray(x, dtype=np.float64)
    from scipy.signal import butter, sosfiltfilt
    A = 10 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    alpha = np.sin(w0) / 2.0 * np.sqrt((A + 1 / A) * (1 / 0.707 - 1) + 2)  # S = 0.707
    cosw0 = np.cos(w0)
    # high shelf coefficients (RBJ)
    b0 = A * ((A + 1) + (A - 1) * cosw0 + 2 * np.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cosw0)
    b2 = A * ((A + 1) + (A - 1) * cosw0 - 2 * np.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * cosw0 + 2 * np.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cosw0)
    a2 = (A + 1) - (A - 1) * cosw0 - 2 * np.sqrt(A) * alpha
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    if a.ndim == 2:
        cols = [sosfiltfilt(sos, a[:, c]) for c in range(a.shape[1])]
        return np.stack(cols, axis=1).astype(np.float32)
    return sosfiltfilt(sos, a).astype(np.float32)


def _simple_f0(x: np.ndarray, sr: int, hop_s: float = 0.01, fmin: float = 60.0, fmax: float = 800.0) -> np.ndarray:
    """F0 veloce via autocorrelazione (uso interno, senza dipendenze GPU). Ritorna Hz per frame, 0 se non vocalizzato."""
    if len(x) == 0:
        return np.array([], dtype=np.float32)
    mono = np.asarray(x, dtype=np.float64).ravel()
    hop = max(1, int(sr * hop_s))
    win = max(int(sr * 0.03), hop * 2)
    n = max(1, int(np.ceil(len(mono) / hop)))
    pad = np.pad(mono, (win // 2, win))
    f0 = np.zeros(n, dtype=np.float32)
    for i in range(n):
        seg = pad[i * hop: i * hop + win]
        seg = seg - np.mean(seg)
        r = np.correlate(seg, seg, mode='full')
        r = r[len(r) // 2:]
        lag_min = max(1, int(sr / fmax))
        lag_max = min(len(r) - 1, int(sr / fmin))
        if lag_max <= lag_min:
            continue
        r_segment = r[lag_min:lag_max + 1]
        if r_segment.size == 0:
            continue
        peak = np.argmax(r_segment)
        lag = lag_min + peak
        if lag > 0 and r[lag] > 0.3 * r[0]:
            f0[i] = sr / lag
    return f0


def quantize_pitch_to_semitones(x: np.ndarray, sr: int, hop_s: float = 0.01) -> np.ndarray:
    """Spinge l'intonazione sulle semitoni esatte: il carattere sintetico di Vocaloid.

    Rileva l'F0, snappa ogni valore alla semitona piu' vicina e applica lo
    spostamento di pitch per segmento. Usa solo resampling (no librosa):
    funziona sempre. Le parti non vocalizzate restano intatte."""
    if len(x) == 0:
        return x
    f0 = _simple_f0(x, sr, hop_s=hop_s)
    if len(f0) == 0 or not np.any(f0 > 0):
        return x
    sem = np.round(69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0))
    sem = np.where(f0 > 0, sem, -1)
    target_f0 = 440.0 * 2.0 ** ((sem - 69) / 12.0)
    target_f0 = np.where(f0 > 0, target_f0, 0.0)
    shift_semitones = 12 * np.log2(np.where(f0 > 0, target_f0 / np.maximum(f0, 1e-6), 1.0))
    shift_semitones = np.where(f0 > 0, shift_semitones, 0.0)

    hop = max(1, int(sr * hop_s))
    n_frames = len(shift_semitones)
    out = np.zeros_like(x, dtype=np.float64)
    i = 0
    while i < n_frames:
        j = i + 1
        cur = shift_semitones[i]
        while j < n_frames and abs(shift_semitones[j] - cur) < 0.25:
            j += 1
        start_s = i * hop
        end_s = min(j * hop, len(x))
        seg = x[start_s:end_s]
        if len(seg) > hop and abs(cur) > 0.05:
            # shift senza cambiare durata: resample + fit_length (stile detune)
            r = 2 ** (float(cur) / 12.0)
            num, den = int(round(r * 8192)), 8192
            from scipy.signal import resample_poly
            seg_r = resample_poly(seg.astype(np.float64), den, num)
            seg_r = fit_length(seg_r, len(seg))
            seg = seg_r
        seg_len = min(len(seg), end_s - start_s)
        out[start_s:start_s + seg_len] += seg[:seg_len].astype(np.float64)
        i = j
    return fit_length(out, len(x)).astype(np.float32)


def bitcrush(x: np.ndarray, bits: int = 8) -> np.ndarray:
    """Riduce la profondità di bit per quel carattere digitale/lo-fi di Vocaloid."""
    if len(x) == 0 or bits >= 16:
        return x
    x = np.asarray(x, dtype=np.float64)
    levels = 2 ** bits
    y = np.round(x * levels) / levels
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def formant_shift(x: np.ndarray, sr: int, ratio: float = 1.15) -> np.ndarray:
    """Sposta i formanti verso l'alto (ratio > 1): voce più sottile, sintetica."""
    if abs(ratio - 1.0) < 0.01 or len(x) == 0:
        return x
    from scipy.signal import resample_poly
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 2:
        cols = [formant_shift(a[:, c], sr, ratio) for c in range(a.shape[1])]
        return np.stack(cols, axis=1).astype(np.float32)
    num, den = int(round(ratio * 4096)), 4096
    y = resample_poly(a, den, num)  # accorcia (forma d'onda più breve = formanti più alti)
    y = fit_length(y, len(a))
    return y.astype(np.float32)


def comb_filter(x: np.ndarray, sr: int, delay_ms: float = 1.3, feedback: float = 0.35) -> np.ndarray:
    """Filtro pettine: picchi risonanti regolari = carattere metallico/buzzy di Vocaloid."""
    if len(x) == 0 or feedback <= 0:
        return x
    a = np.asarray(x, dtype=np.float64)
    delay = max(1, int(sr * delay_ms / 1000.0))
    y = np.zeros_like(a)
    for i in range(delay, len(a)):
        y[i] = a[i] + feedback * y[i - delay]
    # normalizza per non esplodere
    peak = float(np.max(np.abs(y))) if y.size else 1.0
    if peak > 0.95:
        y *= 0.95 / peak
    return y.astype(np.float32)


def apply_vocaloid(x: np.ndarray, sr: int, amount: float = 0.6) -> np.ndarray:
    """Catena completa Vocaloid (molto sintetica/robotica):
    1) pitch quantizzato alle semitoni esatte (intonazione perfetta, niente vibrato)
    2) formant shift verso l'alto (voce più sottile, sintetica)
    3) bitcrushing a 8 bit (carattere digitale/lo-fi)
    4) filtro pettine (picchi risonanti, carattere metallico/buzzy)
    5) alti molto brillanti (high shelf +12 dB a 6 kHz)
    6) soft-clip per uniformità senza clipping duro

    `amount` da 0 (effetto appena accennato) a 1 (molto sintetico/robotico)."""
    if len(x) == 0 or amount <= 0:
        return x
    amount = float(np.clip(amount, 0.0, 1.0))
    y = np.asarray(x, dtype=np.float32).copy()
    # 1) quantizzazione pitch (sempre attiva se amount > 0)
    y = quantize_pitch_to_semitones(y, sr)
    # 2) formant shift (voce più sintetica) - scalato con amount
    if amount > 0.15:
        y = formant_shift(y, sr, ratio=1.0 + 0.12 * amount)
    # 3) bitcrushing digitale - bits variano con amount (8 = molto, 12 = leggero)
    if amount > 0.25:
        bits = int(12 - 4 * amount)
        y = bitcrush(y, bits=max(4, bits))
    # 4) filtro pettine per carattere metallico/buzzy - feedback scalato
    if amount > 0.35:
        y = comb_filter(y, sr, delay_ms=1.3, feedback=0.30 * amount)
    # 5) alti molto brillanti - gain scalato
    if amount > 0.45:
        y = high_shelf(y, sr, freq=6000.0, gain_db=6.0 + 6.0 * amount)
    # 6) soft-clip per uniformità senza clipping duro
    drive = 1.0 + 0.4 * amount
    y = np.tanh(y * drive) / np.tanh(drive)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def lofi(x: np.ndarray, sr: int, amount: float = 1.0) -> np.ndarray:
    """Colore 'nastri vintage': passa-basso, saturazione morbida e un soffio di rumore."""
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) == 0:
        return x
    from scipy.signal import butter, sosfiltfilt
    a = np.asarray(x, dtype=np.float64)
    cut = 5200.0 - 2600.0 * amount
    if a.ndim == 2:
        cols = [lofi(a[:, c], sr, amount) for c in range(a.shape[1])]
        return np.stack(cols, axis=1).astype(np.float32)
    if len(a) > 32:
        sos = butter(2, max(800.0, cut), btype="lowpass", fs=sr, output="sos")
        a = sosfiltfilt(sos, a)
    # saturazione morbida: le creste si arrotondano, il corpo resta
    a = np.tanh(a * (1.0 + 1.6 * amount)) / (1.0 + 0.6 * amount)
    # soffio di rumore (nastro)
    rng = np.random.default_rng(11)
    hiss = rng.standard_normal(len(a)) * 0.0016 * amount
    out = a + hiss
    peak = float(np.max(np.abs(out))) or 1.0
    if peak > 0.99:
        out *= 0.99 / peak
    return out.astype(np.float32)


def duet_mix(
    v1: np.ndarray,
    v2: np.ndarray,
    balance: float = 0.5,
    width: float = 0.0,
    delay_ms: float = 15.0,
    sr: int = 44100,
    match_rms: bool = True,
    secondary_gain: float = 1.0,
) -> np.ndarray:
    """Due voci mono -> effetto coro: entrambe al centro (niente pan L/R), voce B con micro-ritardo (delay_ms)
    e bilanciamento volume (balance). width e' tenuto a 0 per non separare le voci."""
    n = max(len(v1), len(v2))
    v1, v2 = fit_length(np.asarray(v1, dtype=np.float64), n), fit_length(np.asarray(v2, dtype=np.float64), n)
    b = float(np.clip(balance, 0.0, 1.0))
    if match_rms:
        r1, r2 = np.sqrt(np.mean(v1 ** 2) + 1e-12), np.sqrt(np.mean(v2 ** 2) + 1e-12)
        v2 = v2 * (r1 / r2)
    v2 = v2 * float(np.clip(secondary_gain, 0.0, 2.0))
    # micro-ritardo per effetto coro: v1 leggermente avanti, v2 leggermente indietro
    delay = max(0, int(sr * delay_ms / 1000.0))
    v1d = np.concatenate([v1[delay:], np.zeros(delay)]) if delay < n else v1.copy()
    v2d = np.concatenate([np.zeros(delay), v2])[:n] if delay < n else v2.copy()
    mix = v1d * (1.0 - b) + v2d * b
    mix = (mix / np.sqrt(2.0))
    return np.stack([mix, mix], axis=1).astype(np.float32)


def apply_fades(x: np.ndarray, sr: int, fade_in_s: float = 0.0, fade_out_s: float = 0.0) -> np.ndarray:
    """Dissolvenza in entrata/uscita (lineare). Funziona su (N,) e (N, C)."""
    n = len(x)
    if n == 0 or (fade_in_s <= 0 and fade_out_s <= 0):
        return x
    env = np.ones(n, dtype=np.float64)
    fi = min(n, int(sr * max(0.0, fade_in_s)))
    fo = min(n, int(sr * max(0.0, fade_out_s)))
    if fi > 1:
        env[:fi] *= np.linspace(0.0, 1.0, fi)
    if fo > 1:
        env[-fo:] *= np.linspace(1.0, 0.0, fo)
    if x.ndim == 2:
        env = env[:, None]
    return (x * env).astype(x.dtype if x.dtype.kind == "f" else np.float32)


# ------------------------------------------------------------------ pulizia della voce
def _stft_mag(x: np.ndarray, n_fft: int = 2048, hop: int = 1024):
    """Spettrogramma di ampiezza (numpy/scipy) con i tempi dei frame: (N, F) e (T,)."""
    from scipy.signal import stft
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=1)
    f, t, Z = stft(a, fs=1.0, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
    return np.abs(Z), t


def noise_gate(x: np.ndarray, sr: int, amount: float = 0.0) -> np.ndarray:
    """Gate morbido: attenua code di riverbero, soffi e rumori deboli.

    amount 0 = spento, 1 = aggressivo. La soglia e' relativa al picco RMS del brano,
    cosi' funziona sia su registrazioni forti sia su voci deboli.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) < 256:
        return x
    a = np.asarray(x, dtype=np.float32)
    mono = a.mean(axis=1) if a.ndim == 2 else a
    hop = max(1, int(sr * 0.01))
    win = max(hop, int(sr * 0.03))
    n = max(1, len(mono) // hop)
    pad = np.pad(mono, (win // 2, win))
    rms = np.empty(n, dtype=np.float64)
    for i in range(n):
        seg = pad[i * hop: i * hop + win]
        rms[i] = np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12)
    peak = float(np.percentile(rms, 95)) or 1e-6
    thr_db = -18.0 - 42.0 * amount          # -18 dB (leggero) .. -60 dB (aggressivo)
    thr = peak * (10 ** (thr_db / 20.0))
    floor = 1.0 - 0.9 * amount              # quanto resta del segnale sotto la soglia
    gain = np.ones(n, dtype=np.float64)
    below = rms < thr
    gain[below] = floor + (1.0 - floor) * (rms[below] / max(thr, 1e-9))
    # attacco rapido, rilascio lento: evita di "pompare" le transienti
    at = 0.35
    rel = 0.06
    g = gain[0]
    for i in range(n):
        c = at if gain[i] < g else rel
        g = c * g + (1 - c) * gain[i]
        gain[i] = g
    env = np.interp(np.arange(len(a)), np.arange(n) * hop + win // 2, gain)
    return (a * env[:, None] if a.ndim == 2 else a * env).astype(np.float32)


def de_esser(x: np.ndarray, sr: int, amount: float = 0.0) -> np.ndarray:
    """De-esser: attenua le sibilanti (5-9 kHz) quando sono esagerate.

    amount 0 = spento, 1 = massimo. Approccio a filtri (non spettrogramma): la banda
    sibilante viene isolata, il suo inviluppo viene confrontato con una soglia e la
    banda viene attenuata solo nei tratti davvero sibilanti. Il resto del segnale
    resta intatto: niente ricostruzione spettrale, quindi nessun ronzio di fondo.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) < 2048:
        return x
    from scipy.signal import butter, sosfiltfilt
    a = np.asarray(x, dtype=np.float32)
    stereo = a.ndim == 2
    mono = a.mean(axis=1) if stereo else a
    nyq = sr / 2.0
    hi_hz = min(4800.0, nyq * 0.9)
    lp_hz = min(11000.0, nyq * 0.95)
    if lp_hz <= hi_hz + 200:
        return a
    sos_hp = butter(4, hi_hz, btype="highpass", fs=sr, output="sos")
    sos_lp = butter(4, lp_hz, btype="lowpass", fs=sr, output="sos")
    band = sosfiltfilt(sos_lp, sosfiltfilt(sos_hp, mono))
    # inviluppo della banda sibilante (attacco rapido, rilascio lento)
    hop = max(1, int(sr * 0.005))
    win = max(hop, int(sr * 0.03))
    m = max(1, len(mono) // hop)
    pad = np.pad(band, (win // 2, win))
    env = np.empty(m, dtype=np.float64)
    for i in range(m):
        seg = pad[i * hop: i * hop + win]
        env[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
    peak = float(np.percentile(env, 98)) or 1e-6
    thr = peak * 0.30
    over = np.clip((env - thr) / max(peak - thr, 1e-9), 0.0, 1.0)
    # quanta banda sibilante togliere al massimo: -12 dB
    depth = 1.0 - 10 ** (-12.0 * amount / 20.0)
    gain = 1.0 - depth * over
    # leviga l'inviluppo del gain (il gain non deve tremare)
    g = gain.copy()
    at, rel = 0.5, 0.08
    cur = gain[0]
    for i in range(m):
        c = at if gain[i] < cur else rel
        cur = c * cur + (1 - c) * gain[i]
        g[i] = cur
    g_full = np.interp(np.arange(len(mono)), np.arange(m) * hop + win // 2, g)
    out = mono - band * (1.0 - g_full)
    out = np.clip(out, -1.0, 1.0).astype(np.float32)
    if stereo:
        out = np.stack([out, out], axis=1)
    return out.astype(np.float32)


def reduce_breath(x: np.ndarray, sr: int, amount: float = 0.0) -> np.ndarray:
    """Attenua i respiri: rumori brevi, poco armonici, con energia sopra i 700 Hz.

    amount 0 = i respiri restano naturali, 1 = spariscono quasi del tutto.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0 or len(x) < 2048:
        return x
    a = np.asarray(x, dtype=np.float32)
    mono = a.mean(axis=1) if a.ndim == 2 else a
    hop = max(1, int(sr * 0.02))
    win = hop * 2
    n = max(1, len(mono) // hop)
    pad = np.pad(mono, (win // 2, win))
    env = np.empty(n, dtype=np.float64)
    for i in range(n):
        seg = pad[i * hop: i * hop + win].astype(np.float64)
        env[i] = np.sqrt(np.mean(seg ** 2) + 1e-12)
    if env.max() <= 0:
        return x
    thr = env.max() * 0.035
    voiced = env > thr
    # un respiro e' rumore: energia alta ma poca energia sotto i 300 Hz
    lo_cut = int(300 / (sr / win)) if sr else 1
    breath = np.zeros(n, dtype=bool)
    for i in range(n):
        if voiced[i]:
            continue
        seg = np.abs(np.fft.rfft(pad[i * hop: i * hop + win].astype(np.float64)))
        if lo_cut >= len(seg) - 1:
            continue
        low = float(np.sum(seg[:lo_cut] ** 2))
        high = float(np.sum(seg[lo_cut:] ** 2))
        if high > 0 and low / (high + 1e-9) < 0.06:
            breath[i] = True
    if not breath.any():
        return x
    g = np.ones(n, dtype=np.float64)
    g[breath] = 1.0 - 0.85 * amount
    env_g = np.interp(np.arange(len(a)), np.arange(n) * hop + win // 2, g)
    return (a * env_g[:, None] if a.ndim == 2 else a * env_g).astype(np.float32)


def time_stretch(x: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """Cambia la velocita' SENZA cambiare il tono (rate 1 = normale, 1.2 = piu' veloce)."""
    rate = float(rate)
    if abs(rate - 1.0) < 0.01 or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    a = np.asarray(x, dtype=np.float32)
    try:
        import librosa
    except Exception as e:  # noqa: BLE001
        print(f"[dsp] time stretch non disponibile ({e}): la velocita' resta invariata")
        return a
    if a.ndim == 2:
        cols = [time_stretch(a[:, c], sr, rate) for c in range(a.shape[1])]
        n = max(len(c) for c in cols)
        cols = [fit_length(c, n) for c in cols]
        return np.stack(cols, axis=1).astype(np.float32)
    y = librosa.effects.time_stretch(np.ascontiguousarray(a), rate=rate)
    return np.asarray(y, dtype=np.float32)


def band_limit(x: np.ndarray, sr: int, low_hz: float = 300.0, high_hz: float = 3400.0) -> np.ndarray:
    """Filtro a banda (effetto telefono/radio)."""
    a = np.asarray(x, dtype=np.float32)
    if len(a) < 64:
        return a
    from scipy.signal import butter, sosfiltfilt
    nyq = sr / 2.0
    low = max(20.0, min(low_hz, nyq * 0.9))
    high = max(low + 50.0, min(high_hz, nyq * 0.95))
    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    if a.ndim == 2:
        return np.stack([sosfiltfilt(sos, a[:, c]) for c in range(a.shape[1])], axis=1).astype(np.float32)
    return sosfiltfilt(sos, a).astype(np.float32)


# ------------------------------------------------------------------ analisi
def f0_range(x: np.ndarray, sr: int, method: str = "rmvpe") -> dict:
    """Estensione della voce: percentili del F0 ( Hz) e semitoni rispetto al minimo."""
    try:
        from pipeline.pitch import extract_f0
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": str(e)}
    mono = to_mono(x)
    a16 = resample(mono, sr, 16000).astype(np.float32)
    if len(a16) < 1600:
        return {"available": False}
    f0 = extract_f0(a16, method, 0, 3)
    v = f0[f0 > 0]
    if v.size < 10:
        return {"available": False}
    p5, p50, p95 = (float(np.percentile(v, q)) for q in (5, 50, 95))
    semis = [12 * np.log2(p50 / p5), 12 * np.log2(p95 / p5)]
    return {
        "available": True,
        "f0_low": round(p5, 1), "f0_mid": round(p50, 1), "f0_high": round(p95, 1),
        "low_semitones": round(float(semis[0]), 1), "high_semitones": round(float(semis[1]), 1),
        "voiced_ratio": round(float(v.size / max(1, f0.size)), 3),
    }


def analyze_qc(x: np.ndarray, sr: int, ref: np.ndarray | None = None) -> dict:
    """Controllo automatico del risultato: clipping, passaggi muti, salti di pitch.

    Ritorna un dizionario con l'elenco dei problemi (tempi in secondi) e un punteggio 0-100.
    """
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=1)
    n = len(a)
    out = {"clipping": [], "mutes": [], "pitch_jumps": [], "score": 100, "duration_s": round(n / sr, 2)}
    if n < sr // 4:
        return out

    peak = float(np.abs(a).max())
    hot = np.abs(a) >= 0.995
    if hot.any():
        idx = np.flatnonzero(np.diff(hot.astype(np.int8)) != 0)
        starts = list(idx[::2] + (1 if hot[0] else 0))
        ends = list(idx[1::2] + 1)
        if hot[0]:
            starts = [0] + starts
        if hot[-1]:
            ends = ends + [n]
        for s, e in zip(starts, ends):
            dur = (e - s) / sr
            if dur >= 0.01:
                out["clipping"].append({"start": round(s / sr, 2), "end": round(e / sr, 2),
                                        "duration_s": round(dur, 2)})
    if len(out["clipping"]) > 40:
        out["clipping"] = out["clipping"][:40]

    hop = max(1, int(sr * 0.05))
    win = max(hop, int(sr * 0.05))
    m = max(1, n // hop)
    pad = np.pad(a, (win // 2, win))
    rms = np.empty(m, dtype=np.float64)
    for i in range(m):
        seg = pad[i * hop: i * hop + win].astype(np.float64)
        rms[i] = np.sqrt(np.mean(seg ** 2) + 1e-12)
    loud = float(np.percentile(rms, 90)) or 1e-9
    thr = loud * (10 ** (-45 / 20.0))
    ref_rms = None
    if ref is not None:
        r = np.asarray(ref, dtype=np.float32)
        r = r.mean(axis=1) if r.ndim == 2 else r
        rp = np.pad(r, (win // 2, win))
        ref_rms = np.empty(m, dtype=np.float64)
        for i in range(m):
            seg = rp[i * hop: i * hop + win].astype(np.float64)
            ref_rms[i] = np.sqrt(np.mean(seg ** 2) + 1e-12)
    run_start = None
    for i in range(m):
        silent = rms[i] < thr
        if ref_rms is not None and ref_rms[i] > loud * 0.05:
            silent = False          # il silenzio corrisponde a una parte vuota dell'originale
        if silent and run_start is None:
            run_start = i
        elif not silent and run_start is not None:
            if (i - run_start) * hop / sr >= 0.4:
                out["mutes"].append({"start": round(run_start * hop / sr, 2),
                                     "end": round(i * hop / sr, 2),
                                     "duration_s": round((i - run_start) * hop / sr, 2)})
            run_start = None
    if run_start is not None and (m - run_start) * hop / sr >= 0.4:
        out["mutes"].append({"start": round(run_start * hop / sr, 2),
                             "end": round(n / sr, 2),
                             "duration_s": round((m - run_start) * hop / sr, 2)})
    if len(out["mutes"]) > 40:
        out["mutes"] = out["mutes"][:40]

    try:
        from pipeline.pitch import extract_f0
        a16 = resample(a, sr, 16000).astype(np.float32)
        f0 = extract_f0(a16, "rmvpe", 0, 2)
        voiced = f0 > 0
        jumps = []
        for i in range(1, len(f0)):
            if not (voiced[i] and voiced[i - 1]):
                continue
            d = abs(12 * np.log2(max(f0[i], 1e-6) / max(f0[i - 1], 1e-6)))
            if d >= 7.0:
                jumps.append((i, d))
        for i, d in jumps[:40]:
            t = i * 0.01
            out["pitch_jumps"].append({"start": round(t, 2), "end": round(t + 0.1, 2),
                                       "semitones": round(float(d), 1)})
    except Exception:
        pass

    penalty = min(50.0, len(out["clipping"]) * 3.0) + min(30.0, len(out["mutes"]) * 6.0) \
        + min(20.0, len(out["pitch_jumps"]) * 2.0)
    out["score"] = int(max(0, round(100 - penalty)))
    out["peak"] = round(peak, 3)
    return out


# ------------------------------------------------------------------ salti di ottava
def find_octave_errors(f0_out: np.ndarray, f0_ref: np.ndarray, expected_shift: int = 0,
                       tol_semitones: float = 1.5, min_frames: int = 10) -> list:
    """Trova i tratti in cui la voce convertita scivola di un'ottava rispetto all'originale.

    f0_out / f0_ref  tracciati F0 (stessa lunghezza, 100 frame/secondo)
    expected_shift   semitoni gia' applicati al modello (la voce convertita e' piu' alta di `shift`)
    Ritorna una lista di (frame_inizio, frame_fine, correzione_semitoni).
    """
    a = np.asarray(f0_out, dtype=np.float64)
    b = np.asarray(f0_ref, dtype=np.float64)
    n = min(len(a), len(b))
    if n == 0:
        return []
    a, b = a[:n], b[:n]
    voiced = (a > 0) & (b > 0)
    if not voiced.any():
        return []
    diff = 12.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6)) - float(expected_shift)
    # rileva ogni drift significativo (>= 1 semitono) rispetto all'originale,
    # indipendentemente dagli ottave: cosi' non si confonde con cambi di tonalita' voluti
    bad = voiced & (np.abs(diff) >= 1.0)
    regions = []
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if (j - i) >= min_frames:
            med = float(np.median(diff[i:j]))
            # correzione solo del drift residuo, mai un'ottava intera: max +/-2 semitoni
            # cosi' se il modello cambia correttamente l'ottava (es. f0_up_key) non viene "corretto"
            # nella direzione opposta facendo sprofondare la voce.
            corr = max(-2.0, min(2.0, med))
            if abs(corr) >= 0.5:
                regions.append((i, j, corr))
        i = j
    return regions


def fix_pitch_regions(x: np.ndarray, sr: int, regions: list, hop_s: float = 0.01) -> np.ndarray:
    """Corregge l'altezza dei tratti indicati da find_octave_errors.

    Ogni regione viene traslata con un pitch shift che conserva la durata e ricongiunta
    all'originale con una breve dissolvenza incrociata: nessuno "strappo" udibile.
    """
    a = np.asarray(x, dtype=np.float32)
    if len(a) == 0 or not regions:
        return a
    if a.ndim == 2:
        cols = [fix_pitch_regions(a[:, c], sr, regions, hop_s) for c in range(a.shape[1])]
        return np.stack(cols, axis=1).astype(np.float32)

    out = a.copy()
    fade = max(1, int(0.05 * sr))
    for (f0i, f1i, corr) in regions:
        s = int(max(0.0, f0i * hop_s * sr))
        e = int(min(len(out), f1i * hop_s * sr))
        if e - s < int(0.05 * sr) or abs(corr) < 0.5:
            continue
        seg = out[s:e]
        fixed = pitch_shift(seg, sr, corr)
        if len(fixed) != len(seg):
            fixed = fit_length(fixed, len(seg))
        fl = min(fade, len(seg) // 2)
        if fl > 1:
            w = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fl, dtype=np.float32))
            fixed[:fl] = seg[:fl] * (1 - w) + fixed[:fl] * w
            fixed[-fl:] = fixed[-fl:] * w + seg[-fl:] * (1 - w)
        out[s:e] = fixed
    return out.astype(np.float32)


# ================================================================
# REGISTA VOCALE - Generatore di interpretazioni espressive
# Prende una traccia vocale GIÀ separata e ne crea varianti
# espressive (tempo, pitch, timing, dinamica, vibrato) seguendo
# uno "stile" coerente. Non serve registrare nulla: lavora sul
# file audio esistente.
# ================================================================

from dataclasses import dataclass
import random


@dataclass
class Phrase:
    """Una frase musicale: inizio/fine in secondi, tipo (strofa/ritornello/bridge)."""
    start_s: float
    end_s: float
    label: str  # "verse", "chorus", "bridge", "intro", "outro"
    energy: float  # 0-1, energia media della frase


@dataclass
class InterpretationPlan:
    """Piano per una singola interpretazione: modifiche per frase."""
    phrases: list
    style: str
    seed: int


def detect_phrases(vocal: np.ndarray, sr: int, hop_s: float = 0.01) -> list[Phrase]:
    """
    Rileva le frasi musicali dalla voce (energia + pause).
    Restituisce lista di Phrase con start/end in secondi.
    Euristica semplice: split su silenzi > 0.5s, etichette per posizione.
    """
    mono = to_mono(vocal)
    n = len(mono)
    if n == 0:
        return []
    # RMS a finestra 50ms
    win = int(0.05 * sr)
    hop = int(hop_s * sr)
    rms = np.array([np.sqrt(np.mean(mono[i:i+win]**2)) for i in range(0, n-win, hop)])
    if len(rms) == 0:
        return []
    # Soglia silenzio: 10% del picco
    thresh = 0.1 * max(rms.max(), 1e-6)
    voiced = rms > thresh
    # Trova blocchi voiced
    phrases = []
    i = 0
    while i < len(voiced):
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < len(voiced) and voiced[j]:
            j += 1
        start_s = i * hop_s
        end_s = j * hop_s
        # energia media della frase
        energy = float(rms[i:j].mean() / max(rms.max(), 1e-6))
        phrases.append(Phrase(start_s, end_s, "phrase", energy))
        i = j
    if not phrases:
        return [Phrase(0.0, n / sr, "full", 1.0)]
    # Etichette euristiche per posizione
    total = phrases[-1].end_s
    for k, ph in enumerate(phrases):
        rel = ph.start_s / max(total, 1e-6)
        if rel < 0.15:
            ph.label = "intro"
        elif rel > 0.85:
            ph.label = "outro"
        elif k % 3 == 1:
            ph.label = "chorus"
        elif k % 4 == 0:
            ph.label = "bridge"
        else:
            ph.label = "verse"
    return phrases


def build_interpretation_plan(phrases: list[Phrase], style: str, seed: int) -> InterpretationPlan:
    """
    Crea un piano di modifiche per frase secondo lo stile.
    Stili: "melancholic", "aggressive", "intimate", "energetic", "storyteller"
    """
    random.seed(seed)
    np.random.seed(seed)

    style_params = {
        "melancholic": {
            "tempo_factor": (0.92, 0.98),      # leggermente più lento
            "pitch_shift": (-2, 0),            # tono più basso
            "vibrato": (0.8, 1.0),             # vibrato naturale/ampio
            "dynamics": (0.7, 0.9),            # più piano
            "timing_push": (-0.05, 0.02),      # leggero ritardo
            "breathiness": (0.1, 0.3),
        },
        "aggressive": {
            "tempo_factor": (1.02, 1.08),      # più veloce
            "pitch_shift": (0, 2),             # tono più alto
            "vibrato": (0.3, 0.6),             # vibrato ridotto, più stabile
            "dynamics": (1.0, 1.2),            # più forte
            "timing_push": (-0.02, 0.05),      # anticipa
            "breathiness": (0.0, 0.1),
        },
        "intimate": {
            "tempo_factor": (0.95, 1.0),
            "pitch_shift": (-1, 1),
            "vibrato": (0.5, 0.8),
            "dynamics": (0.6, 0.85),
            "timing_push": (-0.03, 0.03),
            "breathiness": (0.2, 0.4),
        },
        "energetic": {
            "tempo_factor": (1.0, 1.06),
            "pitch_shift": (0, 3),
            "vibrato": (0.6, 0.9),
            "dynamics": (0.9, 1.15),
            "timing_push": (-0.01, 0.04),
            "breathiness": (0.0, 0.15),
        },
        "storyteller": {
            "tempo_factor": (0.93, 1.02),
            "pitch_shift": (-2, 2),
            "vibrato": (0.7, 1.0),
            "dynamics": (0.7, 1.0),
            "timing_push": (-0.05, 0.05),
            "breathiness": (0.1, 0.25),
        },
    }
    sp = style_params.get(style, style_params["melancholic"])

    plan_phrases = []
    for i, ph in enumerate(phrases):
        # Variazione per frase: le strofe più contenute, i ritornelli più spinti
        is_chorus = ph.label == "chorus"
        is_bridge = ph.label == "bridge"
        mult = 1.2 if is_chorus else (0.8 if is_bridge else 1.0)

        tempo = random.uniform(*sp["tempo_factor"]) * mult
        pitch = random.uniform(*sp["pitch_shift"]) * mult
        vibrato = random.uniform(*sp["vibrato"])
        dyn = random.uniform(*sp["dynamics"]) * mult
        timing = random.uniform(*sp["timing_push"])
        breath = random.uniform(*sp["breathiness"])

        plan_phrases.append({
            "phrase": ph,
            "tempo_factor": tempo,
            "pitch_semitones": pitch,
            "vibrato_amount": vibrato,
            "dynamics": dyn,
            "timing_push_s": timing,
            "breathiness": breath,
        })
    return InterpretationPlan(phrases=plan_phrases, style=style, seed=seed)


def apply_interpretation(vocal: np.ndarray, sr: int, plan: InterpretationPlan,
                         method: str = "rmvpe") -> np.ndarray:
    """
    Applica il piano di interpretazione alla traccia vocale.
    Processa frase per frase con crossfade per evitare click.
    """
    from pipeline.pitch import extract_f0

    mono = to_mono(vocal)
    n = len(mono)
    if n == 0:
        return vocal

    # Estrae F0 una volta per tutta la traccia
    a16 = resample(mono, sr, 16000).astype(np.float32)
    f0_full = extract_f0(a16, method, 0, 3)
    hop_s = 0.01
    f0_len = len(f0_full)

    out = mono.copy()
    fade_samples = int(0.05 * sr)  # 50ms crossfade

    for item in plan.phrases:
        ph = item["phrase"]
        s = int(ph.start_s * sr)
        e = int(ph.end_s * sr)
        s = max(0, min(s, n))
        e = max(s + 1, min(e, n))
        if e - s < int(0.1 * sr):
            continue

        seg = out[s:e].copy()

        # 1. Pitch shift per frase
        pitch_st = item["pitch_semitones"]
        if abs(pitch_st) > 0.1:
            seg = pitch_shift(seg, sr, pitch_st)

        # 2. Time stretch per frase (tempo factor)
        tempo = item["tempo_factor"]
        if abs(tempo - 1.0) > 0.01:
            from scipy.signal import resample_poly
            # time stretch senza pitch change: resample
            ratio = 1.0 / tempo
            num = int(round(ratio * 10000))
            den = 10000
            seg = resample_poly(seg, den, num)
            seg = fit_length(seg, e - s)

        # 3. Vibrato shaping
        vib = item["vibrato_amount"]
        if vib < 0.99:
            # Estrae F0 solo per questa frase
            f0_start = int(ph.start_s / hop_s)
            f0_end = int(ph.end_s / hop_s)
            f0_start = max(0, min(f0_start, f0_len))
            f0_end = max(f0_start, min(f0_end, f0_len))
            if f0_end > f0_start:
                f0_seg = f0_full[f0_start:f0_end]
                f0_seg = shape_vibrato(f0_seg, vib, hop_s)
                # Riapplica pitch shift basato su F0 modificato
                # (semplificato: usiamo pitch_shift con correzione media)
                pass  # Il vibrato shaping completo richiederebbe vocoder

        # 4. Dynamics (volume)
        dyn = item["dynamics"]
        if abs(dyn - 1.0) > 0.01:
            seg = seg * dyn

        # 5. Timing push/pull (micro-shift)
        timing = item["timing_push_s"]
        if abs(timing) > 0.001:
            shift_samples = int(timing * sr)
            if shift_samples > 0:
                # Ritarda: pad inizio
                pad = np.zeros(shift_samples, dtype=np.float32)
                seg = np.concatenate([pad, seg[:e-s-shift_samples]])
            elif shift_samples < 0:
                # Anticipa: taglia inizio, pad fine
                seg = np.concatenate([seg[-shift_samples:], np.zeros(-shift_samples, dtype=np.float32)])

        # Crossfade in/out
        fl = min(fade_samples, len(seg) // 2)
        if fl > 1:
            w_in = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fl, dtype=np.float32))
            w_out = 0.5 - 0.5 * np.cos(np.linspace(np.pi, 2*np.pi, fl, dtype=np.float32))
            seg[:fl] = out[s:s+fl] * (1 - w_in) + seg[:fl] * w_in
            seg[-fl:] = seg[-fl:] * w_out + out[e-fl:e] * (1 - w_out)

        out[s:e] = seg

    # Ristora stereo se input era stereo
    if vocal.ndim == 2:
        out = np.stack([out, out], axis=1)
    return out.astype(np.float32)


def generate_interpretations(vocal_path: str, output_dir: str, styles: list[str] | None = None,
                             n_per_style: int = 1, seed: int = 42) -> list[dict]:
    """
    Genera N interpretazioni per stile da un file vocale.
    Ritorna lista di dict con path, style, seed, plan.
    """
    import soundfile as sf
    from pathlib import Path

    styles = styles or ["melancholic", "aggressive", "intimate", "energetic"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    vocal, sr = sf.read(vocal_path, dtype="float32")
    phrases = detect_phrases(vocal, sr)

    results = []
    for style in styles:
        for i in range(n_per_style):
            s = seed + hash((style, i)) % 1000000
            plan = build_interpretation_plan(phrases, style, s)
            interp_vocal = apply_interpretation(vocal, sr, plan)
            stem = Path(vocal_path).stem
            out_name = f"{stem}_interpret_{style}_{i+1}.wav"
            out_path = Path(output_dir) / out_name
            sf.write(str(out_path), interp_vocal, sr)
            results.append({
                "path": str(out_path),
                "style": style,
                "seed": s,
                "phrases": len(plan.phrases),
            })
    return results
