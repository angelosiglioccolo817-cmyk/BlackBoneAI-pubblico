"""
Separazione voce/strumentale con MDX23C in formato ONNX (alternativa a Demucs).

E' la stessa architettura dei modelli UVR "MDX23C" (TFC-TDF): l'audio viene trasformato in
spettrogramma, il modello produce lo spettrogramma della voce, e la base e' la differenza.
La differenza rispetto a Demucs: e' molto piu' lento su CPU (circa 0,7x la durata del brano)
ma reagisce in modo diverso ai suoni, e per certe voci lascia meno artefatti.

Il modello (Kim_Vocal_2.onnx, ~64 MB) viene scaricato dall'installer in backend/models/mdx/.
"""
import os
import shutil
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mdx" / "Kim_Vocal_2.onnx"

_N_FFT = 6144
_HOP = 2048
_OVERLAP = 4          # quante finestre sovrapposte (meno = piu' veloce)
_SR = 44100


def available() -> bool:
    return MODEL_PATH.exists()


class MDX23COnnx:
    """Separatore MDX23C-ONNX."""

    def __init__(self, model_path: Path | None = None):
        import onnxruntime as ort
        path = Path(model_path or MODEL_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Modello MDX23C non trovato: {path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            if "CUDAExecutionProvider" not in self.sess.get_providers():
                print("[MDX23C] CUDA non disponibile, uso CPU")
        except Exception:
            self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            print("[MDX23C] Fallback a CPU")
        shape = self.sess.get_inputs()[0].shape
        self.dim_f = int(shape[2])
        self.dim_t = int(shape[3])
        self.chunk = _HOP * (self.dim_t - 1)
        self.step = max(1, self.chunk // _OVERLAP)
        self._window = None

    def _stft(self, x):
        import torch
        if self._window is None:
            self._window = torch.hann_window(_N_FFT, periodic=True)
        s = torch.stft(x, _N_FFT, _HOP, window=self._window, center=True, return_complex=False)
        s = s.permute(0, 3, 1, 2)                     # (B, 2, F, T)
        s = s.reshape(2, 2, -1, s.shape[-1]).reshape(4, -1, s.shape[-1])
        return s[..., : self.dim_f, :]

    def _istft(self, x):
        import torch
        if self._window is None:
            self._window = torch.hann_window(_N_FFT, periodic=True)
        n_bins = _N_FFT // 2 + 1
        x = torch.cat([x, torch.zeros(x.shape[0], n_bins - x.shape[1], x.shape[2])], -2)
        x = x.reshape(-1, 2, n_bins, x.shape[-1]).permute(0, 2, 3, 1)
        x = x[..., 0] + x[..., 1] * 1j
        full = torch.cat([x, x[:, 1:-1, :].flip(-2).conj()], dim=1)   # torch>=2.1: spettro completo
        return torch.istft(full, _N_FFT, _HOP, window=self._window, center=True,
                           onesided=False, return_complex=True).real

    def vocals(self, audio: np.ndarray, sr: int, cancel_event=None, progress_cb=None) -> np.ndarray:
        """audio: (N,) mono o (N, 2) stereo. Ritorna la voce alla stessa lunghezza e allo stesso sr."""
        import torch
        from scipy import signal

        a = np.asarray(audio, dtype=np.float32)
        stereo = a.ndim == 2 and a.shape[1] >= 2
        if not stereo:
            a = a[:, None] if a.ndim == 2 else a[None, :]
            a = np.repeat(a, 2, axis=1)
        total = a.shape[0]
        if sr != _SR:
            # dsp.resample lavora su (campioni, canali): NON passare a.T
            from pipeline.dsp import resample
            a = resample(a, sr, _SR)
            total = a.shape[0]

        x = torch.from_numpy(a.T.astype(np.float32))     # (canali, campioni)
        peak = float(x.abs().max())
        scale = 0.9 / peak if peak > 1e-6 else 1.0
        x = x * scale

        ov = torch.tensor(signal.windows.hamming(self.chunk), dtype=torch.float32)
        result = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
        counter = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
        starts = list(range(0, max(1, x.shape[1] - self.chunk + 1), self.step)) or [0]
        for i, start in enumerate(starts):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("separazione annullata")
            part = x[:, start: start + self.chunk]
            length = part.shape[-1]
            spec = self._stft(part)
            if spec.shape[-1] < self.dim_t:
                spec = torch.nn.functional.pad(spec, (0, self.dim_t - spec.shape[-1]))
            pred = self.sess.run(None, {"input": spec.unsqueeze(0).contiguous().numpy()})[0]
            out = self._istft(torch.from_numpy(pred)[0])
            ln = min(length, out.shape[-1], self.chunk)
            result[:, start: start + ln] += out[:, :ln] * ov[:ln]
            counter[:, start: start + ln] += ov[:ln]
            if progress_cb:
                progress_cb((i + 1) / len(starts))
        counter.clamp_(min=1e-10)
        out = ((result / counter) / scale).T.numpy()      # (N, canali)
        if out.shape[0] < total:
            out = np.pad(out, ((0, total - out.shape[0]), (0, 0)))
        out = out[:total]
        if sr != _SR:
            from pipeline.dsp import resample
            out = resample(out, _SR, sr)
        if not stereo:
            out = out[:, :1]
        return out.astype(np.float32)


_engine = None


def get_engine() -> MDX23COnnx:
    global _engine
    if _engine is None:
        _engine = MDX23COnnx()
    return _engine


def separate_mdx(input_path: Path, job_id: str, out_dir: Path, progress_cb=None,
                 cancel_event=None) -> dict:
    """Separa un brano con MDX23C. Ritorna {"vocals": path, "instrumental": path}."""
    import soundfile as sf
    from pipeline.dsp import resample

    input_path = Path(input_path)
    audio, sr = sf.read(str(input_path), dtype="float32")
    if audio.ndim == 1:
        audio = audio[:, None]
    orig_sr = sr
    if sr != _SR:
        # il modello lavora a 44,1 kHz: si porta l'audio a 44,1 kHz e poi si riporta
        # alla frequenza originale, cosi' gli stem restano perfettamente allineati all'originale
        audio = resample(audio, sr, _SR)
    vocals = get_engine().vocals(audio, _SR, cancel_event=cancel_event, progress_cb=progress_cb)
    instrumental = audio - vocals
    if orig_sr != _SR:
        vocals = resample(vocals, _SR, orig_sr)
        instrumental = resample(instrumental, _SR, orig_sr)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v_path = out_dir / "vocals.wav"
    i_path = out_dir / "instrumental.wav"
    sf.write(str(v_path), vocals, orig_sr)
    sf.write(str(i_path), instrumental, orig_sr)
    return {"vocals": str(v_path), "instrumental": str(i_path), "cached": False}
