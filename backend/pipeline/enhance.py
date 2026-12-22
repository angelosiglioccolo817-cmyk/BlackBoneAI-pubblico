"""Local vocal enhancement with DeepFilterNet."""
import numpy as np

from pipeline import dsp

CHUNK_SECONDS = 30
OVERLAP_SECONDS = 1
ENHANCEMENT_STRENGTH = 0.7


def _load_model():
    import torch
    from df import enhance as df_enhance, init_df
    from df.model import ModelParams

    model, state, _ = init_df(log_file=None)
    sample_rate = int(ModelParams().sr)

    def process(audio: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        enhanced = df_enhance(model, state, tensor, atten_lim_db=12)
        return enhanced.detach().cpu().numpy().astype(np.float32, copy=False)

    return sample_rate, process


def _enhance_chunks(audio: np.ndarray, sample_rate: int, process, check, report) -> np.ndarray:
    chunk_size = sample_rate * CHUNK_SECONDS
    overlap = sample_rate * OVERLAP_SECONDS
    stride = chunk_size - overlap
    total = max(1, (audio.shape[1] + stride - 1) // stride)
    rendered = np.zeros((audio.shape[0], 0), dtype=np.float32)

    for index, start in enumerate(range(0, audio.shape[1], stride), start=1):
        check()
        chunk = audio[:, start:start + chunk_size]
        enhanced = np.asarray(process(chunk), dtype=np.float32)
        if enhanced.shape != chunk.shape:
            raise RuntimeError(
                f"DeepFilterNet ha restituito una forma audio inattesa: "
                f"{enhanced.shape} invece di {chunk.shape}."
            )
        if not np.isfinite(enhanced).all():
            raise RuntimeError("DeepFilterNet ha prodotto audio non finito.")

        if rendered.size:
            overlap_size = min(rendered.shape[1] - start, enhanced.shape[1])
            if overlap_size <= 0:
                rendered = np.concatenate((rendered, enhanced), axis=1)
            else:
                fade = np.linspace(0.0, 1.0, overlap_size, endpoint=False, dtype=np.float32)
                seam = (
                    rendered[:, start:start + overlap_size] * (1.0 - fade)
                    + enhanced[:, :overlap_size] * fade
                )
                rendered = np.concatenate(
                    (rendered[:, :start], seam, enhanced[:, overlap_size:]), axis=1
                )
        else:
            rendered = enhanced

        report(1, index / total, f"AI locale: pulizia voce ({index}/{total})")

    check()
    return rendered


def enhance_audio(audio: np.ndarray, sample_rate: int, check, report) -> np.ndarray:
    """Enhance a time-first mono/stereo vocal stem and preserve its duration."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or not data.shape[0] or not data.shape[1]:
        raise ValueError("La voce da migliorare non contiene audio valido.")
    if sample_rate <= 0:
        raise ValueError(f"Frequenza di campionamento non valida: {sample_rate}")

    model_rate, process = _load_model()
    model_input = data if sample_rate == model_rate else dsp.resample(data, sample_rate, model_rate)
    enhanced = _enhance_chunks(model_input.T, model_rate, process, check, report).T
    if model_rate != sample_rate:
        enhanced = dsp.resample(enhanced, model_rate, sample_rate)
    enhanced = dsp.fit_length(enhanced, len(data))
    result = (
        data * (1.0 - ENHANCEMENT_STRENGTH) + enhanced * ENHANCEMENT_STRENGTH
    ).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Il risultato del miglioramento contiene valori non validi.")
    return result
