import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import numpy as np
import soundfile as sf
import torch

from pipeline.model_cache import audio_separator_model_dir, model_cache_lock

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_WORKER = Path(__file__).parent / "separate_worker.py"
_MODEL_FILENAMES = {
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
}
_MIN_ROFORMER_CHUNK_SECONDS = 10
_MODEL_DOWNLOAD_LOCK = threading.Lock()


def _is_cuda_oom(error):
    message = str(error).lower()
    return "out of memory" in message and ("cuda" in message or "gpu" in message)


def _is_retryable_cuda_error(error):
    message = str(error).lower()
    return _is_cuda_oom(error) or (
        "cuda" in message and "unknown error" in message
    )


def _next_cuda_retry_chunk_sec(chunk_sec):
    if chunk_sec <= 6:
        return None
    return max(6, chunk_sec // 2)


def _chunk_activity_message(chunk_index, total, gpu_name, elapsed_seconds=0):
    message = f"Sto isolando la voce - Elaborazione chunk {chunk_index}/{total} su {gpu_name}"
    if elapsed_seconds >= 20:
        minutes, seconds = divmod(int(elapsed_seconds), 60)
        elapsed = f"{minutes} min {seconds} s" if minutes else f"{seconds} s"
        message += f" · da {elapsed}"
    return message


def _worker_python_executable():
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        base_python = Path(sys.base_prefix) / "python.exe"
        if base_python.is_file():
            return str(base_python)
    return sys.executable


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Separazione annullata")


def _prepare_model_download(model: str, output_dir: Path):
    model_filename = _MODEL_FILENAMES.get(model)
    if model_filename is None:
        raise ValueError(f"Modello RoFormer non supportato: {model}")

    from audio_separator.separator import Separator

    model_dir = audio_separator_model_dir()
    with _MODEL_DOWNLOAD_LOCK, model_cache_lock():
        separator = Separator(model_file_dir=str(model_dir), output_dir=str(output_dir))
        separator.download_model_and_data(model_filename)


def _split_audio(input_path: Path, chunk_dir: Path, chunk_sec: int = 60, overlap_sec: int = 2):
    if not Path(input_path).exists():
        raise FileNotFoundError(f"File audio non trovato: {input_path}")
    audio, sr = sf.read(str(input_path))
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    elif audio.ndim == 2 and audio.shape[1] == 1:
        pass
    elif audio.ndim == 2 and audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)

    chunk_samples = int(chunk_sec * sr)
    overlap_samples = max(0, int(overlap_sec * sr))
    if chunk_samples <= 0 or overlap_samples >= chunk_samples:
        raise ValueError("La durata di overlap deve essere inferiore alla durata del chunk.")
    hop = chunk_samples - overlap_samples

    chunks = []
    idx = 0
    chunk_idx = 0
    total = audio.shape[0]

    while idx < total:
        start = idx
        end = min(idx + chunk_samples, total)
        remaining = total - end
        if remaining > 0 and remaining < sr * 3:
            end = total
        chunk = audio[start:end]
        if len(chunk) < sr * 3:
            if chunks and len(chunk) > 0:
                last = chunks[-1]
                last_end = last["end_sample"]
                tail = audio[last_end:end]
                last_audio = np.vstack([last["audio"], tail])
                last['audio'] = last_audio
                last['end'] = end / sr
                last["end_sample"] = end
                sf.write(str(last['path']), last_audio, sr)
            break
        if len(chunk) == 0:
            break
        cpath = chunk_dir / f"chunk_{chunk_idx:04d}.wav"
        sf.write(str(cpath), chunk, sr)
        chunks.append({
            'idx': chunk_idx,
            'path': cpath,
            'start': start / sr,
            'end': end / sr,
            'start_sample': start,
            'end_sample': end,
            'audio': chunk,
            'sr': sr
        })
        chunk_idx += 1
        if end >= total:
            break
        idx += hop

    return chunks, sr


def _prepare_model_input(chunk, output_dir: Path):
    """Pad short RoFormer chunks beyond MDXC's minimum inference window."""
    audio = np.asarray(chunk["audio"], dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[0] == 0:
        raise ValueError("Un chunk audio deve contenere campioni mono o multicanale.")

    sr = int(chunk["sr"])
    original_samples = audio.shape[0]
    minimum_samples = sr * _MIN_ROFORMER_CHUNK_SECONDS
    if original_samples >= minimum_samples:
        return chunk["path"], original_samples

    padding = minimum_samples - original_samples
    pad_mode = "reflect" if original_samples > 1 else "edge"
    padded_audio = np.pad(audio, ((0, padding), (0, 0)), mode=pad_mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "model_input.wav"
    sf.write(str(input_path), padded_audio, sr)
    return input_path, original_samples


def _trim_audio_to_original_duration(audio, original_samples: int, input_sr: int, output_sr: int):
    target_samples = int(round(original_samples * output_sr / input_sr))
    return audio[:target_samples]


def _merge_chunks(chunks, sr, overlap_sec: int = 2):
    if not chunks:
        raise RuntimeError("No chunks to merge")

    chunks_sorted = sorted(chunks, key=lambda x: x['idx'])
    positioned = []
    cursor = 0
    for c in chunks_sorted:
        audio = np.asarray(c["result_audio"], dtype=np.float32)
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)
        if audio.ndim != 2:
            raise ValueError("L'audio di un chunk deve essere mono o multicanale.")
        if "start" in c:
            start = int(round(float(c["start"]) * sr))
        else:
            start = max(0, cursor - int(overlap_sec * sr))
        positioned.append((start, audio))
        cursor = start + len(audio)

    channels = positioned[0][1].shape[1]
    if any(audio.shape[1] != channels for _, audio in positioned):
        raise ValueError("I chunk hanno un numero di canali diverso.")

    total_samples = max(start + len(audio) for start, audio in positioned)
    mixed = np.zeros((total_samples, channels), dtype=np.float64)
    weights = np.zeros(total_samples, dtype=np.float64)
    for idx, (start, audio) in enumerate(positioned):
        end = start + len(audio)
        weight = np.ones(len(audio), dtype=np.float64)
        if idx:
            previous_start, previous = positioned[idx - 1]
            overlap = max(0, previous_start + len(previous) - start)
            overlap = min(overlap, len(audio))
            if overlap:
                weight[:overlap] *= np.linspace(0.0, 1.0, overlap, dtype=np.float64)
        if idx + 1 < len(positioned):
            next_start, _ = positioned[idx + 1]
            overlap = max(0, end - next_start)
            overlap = min(overlap, len(audio))
            if overlap:
                weight[-overlap:] *= np.linspace(1.0, 0.0, overlap, dtype=np.float64)
        mixed[start:end] += audio * weight[:, None]
        weights[start:end] += weight

    valid = weights > 1e-12
    mixed[valid] /= weights[valid, None]
    return mixed.squeeze()

def separate_chunked(
    input_path: Path,
    job_id: str,
    progress_cb=None,
    model: str = "bs_roformer",
    chunk_sec: int = 60,
    overlap_sec: int = 2,
    cancel_event=None,
):
    _check_cancelled(cancel_event)
    if progress_cb:
        try:
            progress_cb(0.01, "Sto isolando la voce - Suddivisione in chunk")
        except Exception:
            pass
    print("[STEP] Sto isolando la voce - Suddivisione in chunk")

    work_dir = Path(os.environ.get("TEMP", "/tmp")) / f"chunk_sep_{job_id}_{os.getpid()}"
    chunk_dir = work_dir / "chunks"
    out_chunk_dir = work_dir / "out"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    out_chunk_dir.mkdir(parents=True, exist_ok=True)

    try:
        chunks, sr = _split_audio(input_path, chunk_dir, chunk_sec, overlap_sec)
        total = len(chunks)
        if progress_cb:
            try:
                progress_cb(0.05, f"Sto isolando la voce - Elaborazione chunk 0/{total}")
            except Exception:
                pass
        print(f"[STEP] Sto isolando la voce - Elaborazione chunk 0/{total}")

        if progress_cb:
            try:
                progress_cb(0.06, "Sto isolando la voce - Preparazione modello")
            except Exception:
                pass
        print("[STEP] Sto isolando la voce - Preparazione modello")
        _prepare_model_download(model, out_chunk_dir)
        _check_cancelled(cancel_event)

        queue = Queue()
        for c in chunks:
            queue.put(c)

        results = {}
        lock = threading.Lock()
        completed = [0]
        stop_event = threading.Event()

        def worker(gpu_id, gpu_name):
            while not stop_event.is_set():
                _check_cancelled(cancel_event)
                try:
                    c = queue.get_nowait()
                except:
                    break

                cdir = out_chunk_dir / f"chunk_{c['idx']:04d}"
                cdir.mkdir(parents=True, exist_ok=True)
                model_input_path, original_samples = _prepare_model_input(c, cdir)

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["AUDIO_SEPARATOR_MODEL_DIR"] = str(audio_separator_model_dir())
                env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                if gpu_id == "0":
                    env.setdefault("OMP_NUM_THREADS", "4")
                    env.setdefault("MKL_NUM_THREADS", "4")
                else:
                    env.setdefault("OMP_NUM_THREADS", "2")
                    env.setdefault("MKL_NUM_THREADS", "2")
                env["PYTHONPATH"] = os.pathsep.join([str(_BACKEND_DIR.parent / "venv" / "Lib" / "site-packages"), str(_BACKEND_DIR), env.get("PYTHONPATH", "")])

                with lock:
                    print(f"[{gpu_name}] Avviato chunk {c['idx']+1}/{total}")
                    progress_fraction = 0.05 + (completed[0] / total) * 0.85
                if progress_cb:
                    try:
                        progress_cb(
                            progress_fraction,
                            _chunk_activity_message(c["idx"] + 1, total, gpu_name),
                        )
                    except Exception:
                        pass

                try:
                    kind = "bs" if "bs" in model else "mel"
                    kwargs = {}
                    if os.name == "nt":
                        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    p = subprocess.Popen(
                        [_worker_python_executable(), str(_WORKER), str(model_input_path), str(cdir), kind, str(gpu_id)],
                        cwd=str(_BACKEND_DIR.parent),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        **kwargs,
                    )
                    process_started = time.monotonic()
                    deadline = process_started + 900
                    last_heartbeat = process_started
                    while p.poll() is None:
                        if cancel_event is not None and cancel_event.is_set():
                            stop_event.set()
                            p.terminate()
                            try:
                                p.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                p.kill()
                                p.wait()
                            raise RuntimeError("Separazione annullata")
                        if time.monotonic() >= deadline:
                            p.kill()
                            p.wait()
                            raise RuntimeError(f"Timeout durante la separazione del chunk {c['idx']}")
                        now = time.monotonic()
                        if progress_cb and now - last_heartbeat >= 20:
                            try:
                                progress_cb(
                                    progress_fraction,
                                    _chunk_activity_message(
                                        c["idx"] + 1, total, gpu_name, now - process_started
                                    ),
                                )
                            except Exception:
                                pass
                            last_heartbeat = now
                        time.sleep(0.1)
                    stderr_out = p.stderr.read().decode("utf-8", errors="replace") if p.stderr else ""
                    _check_cancelled(cancel_event)

                    done_file = cdir / "_done.json"
                    if done_file.exists():
                        files = json.loads(done_file.read_text(encoding="utf-8"))
                        v = None
                        i = None
                        for f in files:
                            sname = Path(f).stem.lower()
                            if v is None and 'voc' in sname and 'inst' not in sname and 'no_voc' not in sname:
                                v = f
                            if i is None and ('inst' in sname or 'no_voc' in sname or 'instrumental' in sname):
                                i = f
                        if v is None and files:
                            v = files[0]
                        if i is None:
                            for f in files:
                                if f != v:
                                    i = f
                                    break
                        va, sr2 = sf.read(v)
                        ia, sr_i = sf.read(i)
                        va = _trim_audio_to_original_duration(va, original_samples, c["sr"], sr2)
                        ia = _trim_audio_to_original_duration(ia, original_samples, c["sr"], sr_i)
                        results[c['idx']] = {'v': va, 'i': ia, 'sr': sr2}
                    else:
                        # Include stderr in error
                        raise RuntimeError(f"No _done.json for chunk {c['idx']}. stderr: {stderr_out[-500:]}")
                except Exception as e:
                    stop_event.set()
                    with lock:
                        print(f"[{gpu_name}] ERRORE chunk {c['idx']}: {e}")
                    raise

                with lock:
                    completed[0] += 1
                    comp = completed[0]
                    prog = 0.05 + (comp / total) * 0.85
                    msg = _chunk_activity_message(comp, total, gpu_name) + " completato"
                    try:
                        if progress_cb:
                            progress_cb(prog, msg)
                    except Exception:
                        pass
                    print(f"[PROGRESS] {int(prog*100)}% {msg}")

        gpus = []
        if torch.cuda.device_count() >= 2:
            gpus = [('0', 'GPU0-RTX5050'), ('1', 'GPU1-GTX1050Ti')]
        elif torch.cuda.device_count() == 1:
            gpus = [('0', 'GPU0')]
        else:
            gpus = []

        worker_error = None
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futures = [ex.submit(worker, gid, gname) for gid, gname in gpus]
            for f in futures:
                try:
                    f.result()
                except Exception as e:
                    if worker_error is None:
                        worker_error = e

        if worker_error is not None:
            _check_cancelled(cancel_event)
            retry_chunk_sec = _next_cuda_retry_chunk_sec(chunk_sec)
            if _is_retryable_cuda_error(worker_error) and retry_chunk_sec is not None:
                if _is_cuda_oom(worker_error):
                    message = (
                        f"Memoria GPU insufficiente con chunk di {chunk_sec}s; "
                        f"riprovo con chunk di {retry_chunk_sec}s"
                    )
                else:
                    message = (
                        f"Errore CUDA temporaneo con chunk di {chunk_sec}s; "
                        f"riavvio il worker e riprovo con chunk di {retry_chunk_sec}s"
                    )
                print(f"[STEP] {message}")
                if progress_cb:
                    try:
                        progress_cb(0.06, message)
                    except Exception:
                        pass
                shutil.rmtree(work_dir)
                return separate_chunked(
                    input_path,
                    job_id,
                    progress_cb=progress_cb,
                    model=model,
                    chunk_sec=retry_chunk_sec,
                    overlap_sec=overlap_sec,
                    cancel_event=cancel_event,
                )
            raise RuntimeError(f"Worker fallito: {worker_error}")

        _check_cancelled(cancel_event)
        if progress_cb:
            try:
                progress_cb(0.92, "Sto isolando la voce - Unione segmenti con overlap-add")
            except Exception:
                pass
        print("[STEP] Sto isolando la voce - Unione segmenti con overlap-add")

        v_chunks = []
        i_chunks = []
        out_sr = None
        for idx in range(total):
            _check_cancelled(cancel_event)
            if idx not in results:
                raise RuntimeError(f"Missing result for chunk {idx}")
            v_chunks.append({'idx': idx, 'result_audio': results[idx]['v']})
            i_chunks.append({'idx': idx, 'result_audio': results[idx]['i']})
            if out_sr is None:
                out_sr = results[idx].get('sr', sr)

        v_merged = _merge_chunks(v_chunks, out_sr, overlap_sec)
        i_merged = _merge_chunks(i_chunks, out_sr, overlap_sec)

        out_dir = work_dir / "final"
        out_dir.mkdir(parents=True, exist_ok=True)
        v_out = out_dir / "vocals.wav"
        i_out = out_dir / "instrumental.wav"
        sf.write(str(v_out), v_merged.astype(np.float32), out_sr)
        sf.write(str(i_out), i_merged.astype(np.float32), out_sr)

        if progress_cb:
            try:
                progress_cb(0.98, "Sto isolando la voce - Completamento")
            except Exception:
                pass
        print("[STEP] Sto isolando la voce - Completamento")

        return {"vocals": str(v_out), "instrumental": str(i_out), "cached": False, "sr": out_sr}
    finally:
        if cancel_event is not None and cancel_event.is_set():
            shutil.rmtree(work_dir, ignore_errors=True)
