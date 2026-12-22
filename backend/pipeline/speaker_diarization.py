"""Local, experimental speaker-change detection for isolated vocal stems."""

import threading

import numpy as np

_ENCODER = None
_ENCODER_LOCK = threading.Lock()
_EMBEDDING_SEPARATION_THRESHOLD = 0.08


def _cluster_speakers(embeddings: np.ndarray):
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) < 8:
        return None

    norms = np.linalg.norm(vectors, axis=1)
    valid = (norms > 1e-8) & np.isfinite(vectors).all(axis=1)
    if np.count_nonzero(valid) < 8:
        return None
    vectors = vectors[valid] / norms[valid, None]
    original_indexes = np.flatnonzero(valid)

    similarities = vectors @ vectors.T
    first, second = np.unravel_index(np.argmin(similarities), similarities.shape)
    centers = vectors[[first, second]].copy()
    labels = np.zeros(len(vectors), dtype=np.int8)

    for _ in range(20):
        labels = np.argmax(vectors @ centers.T, axis=1).astype(np.int8)
        if np.all(labels == labels[0]):
            return None
        updated = []
        for label in (0, 1):
            cluster = vectors[labels == label]
            center = cluster.mean(axis=0)
            norm = np.linalg.norm(center)
            if norm <= 1e-8:
                return None
            updated.append(center / norm)
        updated = np.asarray(updated)
        if np.allclose(updated, centers):
            centers = updated
            break
        centers = updated

    counts = np.bincount(labels, minlength=2)
    minimum_cluster_size = max(3, int(np.ceil(len(vectors) * 0.1)))
    if np.any(counts < minimum_cluster_size):
        return None

    within_similarities = []
    for label in (0, 1):
        cluster = vectors[labels == label]
        if len(cluster) > 1:
            pairwise = cluster @ cluster.T
            within_similarities.extend(pairwise[np.triu_indices(len(cluster), k=1)])
    if not within_similarities:
        return None

    between_similarity = float(
        np.mean(vectors[labels == 0] @ vectors[labels == 1].T)
    )
    separation = float(np.mean(within_similarities)) - between_similarity
    if separation < _EMBEDDING_SEPARATION_THRESHOLD:
        return None

    first_label = int(labels[np.argmin(original_indexes)])
    second_label = 1 - first_label
    first_center, second_center = centers[first_label], centers[second_label]
    center_scores = vectors @ np.stack((first_center, second_center)).T
    score_difference = (center_scores[:, 1] - center_scores[:, 0]) / 0.08
    secondary_probabilities = 1.0 / (1.0 + np.exp(-np.clip(score_difference, -20, 20)))

    # stabilizzazione temporale (le finestre sono in ordine cronologico):
    # 1) mediana su 5 passi: un errore di classificazione isolato non scambia
    #    piu' il cantante per una frase intera;
    # 2) due medie mobili: transizioni pulite a ogni cambio vero;
    # 3) uscita dalla zona incerta (0.5 = voci mischiate e sentite entrambe).
    seq = secondary_probabilities.astype(np.float64)
    if len(seq) >= 5:
        padded = np.pad(seq, (2, 2), mode="edge")
        seq = np.median(np.stack([padded[i:i + len(seq)] for i in range(5)]), axis=0)
    for _ in range(2):
        padded = np.pad(seq, (1, 1), mode="edge")
        seq = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
    clipped = np.clip(seq, 1e-4, 1 - 1e-4)
    logit = np.log(clipped / (1 - clipped))
    seq = 1.0 / (1.0 + np.exp(-np.clip(1.8 * logit, -20, 20)))

    # ancoraggio identita': il cantante principale (modello 1) e' quello che
    # canta di piu' nel brano, non chi inizia per primo: niente inversione A/B
    if float(np.mean(seq)) > 0.5:
        seq = 1.0 - seq

    # sequenza di Viterbi: cambiare cantante costa, quindi passano solo i
    # cambi veri e sostenuti; le oscillazioni locali non scambiano piu' le voci
    p_clip = np.clip(seq, 1e-4, 1 - 1e-4)
    emit = np.stack([-np.log(1 - p_clip), -np.log(p_clip)], axis=1)
    switch_cost = 1.1
    trans = np.array([[0.0, switch_cost], [switch_cost, 0.0]])
    n_steps = len(seq)
    costs = emit[0].copy()
    backtrack = np.zeros((n_steps, 2), dtype=np.int8)
    for i in range(1, n_steps):
        joined = costs.reshape(2, 1) + trans
        backtrack[i] = np.argmin(joined, axis=0)
        costs = emit[i] + np.min(joined, axis=0)
    states = np.zeros(n_steps, dtype=np.int8)
    states[-1] = int(np.argmin(costs))
    for i in range(n_steps - 1, 0, -1):
        states[i - 1] = backtrack[i, states[i]]
    seq = np.where(states == 1, np.maximum(seq, 0.9), np.minimum(seq, 0.1))
    secondary_probabilities = seq

    probabilities = np.full(len(embeddings), np.nan, dtype=np.float32)
    probabilities[original_indexes] = secondary_probabilities.astype(np.float32)
    return probabilities, separation


def _interpolate_mask(length: int, sample_rate: int, centers_seconds, probabilities):
    centers = np.asarray(centers_seconds, dtype=np.float64)
    probs = np.asarray(probabilities, dtype=np.float32)
    mask = np.empty(length, dtype=np.float32)
    if length <= 0 or sample_rate <= 0 or len(centers) == 0:
        return np.zeros(max(0, length), dtype=np.float32)

    center_samples = np.clip(np.rint(centers * sample_rate).astype(np.int64), 0, length - 1)
    order = np.argsort(center_samples)
    center_samples = center_samples[order]
    probs = probs[order]
    unique_samples, unique_indexes = np.unique(center_samples, return_index=True)
    center_samples = unique_samples
    probs = probs[unique_indexes]
    mask[: center_samples[0]] = probs[0]
    for index in range(len(center_samples) - 1):
        start = int(center_samples[index])
        end = int(center_samples[index + 1])
        if end > start:
            mask[start:end] = np.linspace(
                probs[index], probs[index + 1], end - start, endpoint=False, dtype=np.float32
            )
    mask[center_samples[-1] :] = probs[-1]
    return mask


def route_converted_audio(primary_audio, secondary_audio, secondary_mask):
    """Apply the singer mask to both converted tracks, resizing it to each output."""
    def fit_mask(length):
        mask = np.asarray(secondary_mask, dtype=np.float32)
        if length <= 0 or len(mask) == 0:
            return np.zeros(max(0, length), dtype=np.float32)
        if len(mask) == length:
            return mask
        old_positions = np.linspace(0.0, 1.0, len(mask), dtype=np.float32)
        new_positions = np.linspace(0.0, 1.0, length, dtype=np.float32)
        return np.interp(new_positions, old_positions, mask).astype(np.float32)

    primary = np.asarray(primary_audio, dtype=np.float32)
    secondary = np.asarray(secondary_audio, dtype=np.float32)
    primary_mask = fit_mask(len(primary))
    secondary_mask = fit_mask(len(secondary))
    primary_mask = primary_mask.reshape((-1,) + (1,) * (primary.ndim - 1))
    secondary_mask = secondary_mask.reshape((-1,) + (1,) * (secondary.ndim - 1))
    return primary * (1.0 - primary_mask), secondary * secondary_mask


def _load_encoder():
    global _ENCODER
    if _ENCODER is not None:
        return _ENCODER
    with _ENCODER_LOCK:
        if _ENCODER is not None:
            return _ENCODER
        try:
            from resemblyzer import VoiceEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Per riconoscere i cantanti installa 'Riconoscimento automatico voci' "
                "dalla scheda Scarica."
            ) from exc
        _ENCODER = VoiceEncoder(device="cpu", verbose=False)
    return _ENCODER


def _embed_windows(wav, encoder, cancel_check=None, progress_cb=None):
    chunk_samples = 30 * 16_000
    step_samples = 26 * 16_000
    embeddings = []
    windows = []
    start = 0
    while start < len(wav):
        if cancel_check is not None:
            cancel_check()
        end = min(start + chunk_samples, len(wav))
        chunk = wav[start:end]
        if len(chunk) < 4 * 16_000:
            break
        _, chunk_embeddings, slices = encoder.embed_utterance(
            chunk, return_partials=True, rate=1.3, min_coverage=0.75
        )
        embeddings.append(np.asarray(chunk_embeddings))
        windows.extend(
            (start + window.start, min(end, start + window.stop))
            for window in slices
        )
        if progress_cb is not None:
            progress_cb(min(1.0, end / len(wav)))
        if end == len(wav):
            break
        start += step_samples

    if not embeddings:
        return np.empty((0, 0), dtype=np.float32), []
    return np.concatenate(embeddings, axis=0), windows


def detect_secondary_singer(
    audio: np.ndarray,
    sample_rate: int,
    cancel_check=None,
    progress_cb=None,
):
    """Return a soft per-sample mask for the second singer, or None if uncertain."""
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if signal.ndim != 1 or sample_rate <= 0 or len(signal) < sample_rate * 4:
        return None

    try:
        from resemblyzer.audio import normalize_volume
        from resemblyzer.hparams import audio_norm_target_dBFS, sampling_rate as encoder_rate
    except ImportError as exc:
        raise RuntimeError(
            "Per riconoscere i cantanti installa 'Riconoscimento automatico voci' "
            "dalla scheda Scarica."
        ) from exc

    if not np.isfinite(signal).all() or float(np.max(np.abs(signal))) <= 1e-8:
        return None
    encoder = _load_encoder()
    if cancel_check is not None:
        cancel_check()
    if sample_rate == encoder_rate:
        wav = signal
    else:
        import librosa
        wav = librosa.resample(signal, orig_sr=sample_rate, target_sr=encoder_rate)
    wav = normalize_volume(wav, audio_norm_target_dBFS, increase_only=True)
    if len(wav) < encoder_rate * 4:
        return None

    embeddings, windows = _embed_windows(
        wav, encoder, cancel_check=cancel_check, progress_cb=progress_cb
    )
    rms_floor = max(float(np.sqrt(np.mean(np.square(signal)) + 1e-12)) * 0.01, 1e-5)
    active_indexes = []
    centers_seconds = []
    for index, (window_start, window_end) in enumerate(windows):
        start = max(0, int(window_start * sample_rate / encoder_rate))
        end = min(len(signal), int(window_end * sample_rate / encoder_rate))
        if end <= start:
            continue
        rms = float(np.sqrt(np.mean(np.square(signal[start:end])) + 1e-12))
        if rms < rms_floor:
            continue
        active_indexes.append(index)
        centers_seconds.append((start + end) / (2 * sample_rate))

    clustered = _cluster_speakers(np.asarray(embeddings)[active_indexes])
    if clustered is None:
        return None
    probabilities, separation = clustered
    valid = np.isfinite(probabilities)
    if np.count_nonzero(valid) < 8:
        return None
    mask = _interpolate_mask(
        len(signal),
        sample_rate,
        np.asarray(centers_seconds)[valid],
        probabilities[valid],
    )
    return {
        "mask": mask,
        "separation": separation,
        "windows": int(np.count_nonzero(valid)),
    }
