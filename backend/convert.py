"""
Conversione vocale.

- ModelHub: cache LRU dei modelli RVC gia' caricati (cambiare voce e' istantaneo se e' in cache),
  con HuBERT e RMVPE caricati UNA sola volta e condivisi. warmup() precarica in background.
- RVCConverter.convert(): pipeline RVC v2 con F0 (HuBERT -> indice faiss -> F0 -> protect -> sintesi),
  con parametri per-conversione (ConvertParams), progresso e annullamento.
- SeedVCConverter: zero-shot, invariato.
"""
import sys
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

# infer_module, rmvpe.py e cuda_graph.py stanno dentro pipeline/ e vanno nel sys.path.
_PIPELINE_DIR = str(Path(__file__).resolve().parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)

from config import MODELS_DIR, SEED_VC_DIR, DEVICE, IS_HALF, HUBERT_MODEL_PATH, MODEL_CACHE_SIZE, RVC_TRAIN_DIR


_tls = threading.local()


def _primary_dev() -> str:
    """GPU principale della conversione (quella di "Più GPU"; altrimenti DEVICE)."""
    try:
        from gpu_routes import gpu_device
        return gpu_device("convert") or DEVICE
    except Exception:
        return DEVICE


def _dev() -> str:
    """GPU del thread corrente: i thread di "Più GPU" ne hanno una propria, gli altri la principale."""
    return getattr(_tls, "dev", None) or _primary_dev()


def _dev_index(dev):
    d = str(dev)
    return int(d.split(":")[1]) if d.startswith("cuda:") else None


def _half(dev=None) -> bool:
    """fp16 solo dove conviene: sulle schede Pascal (GTX 10) l'fp16 e' lentissimo."""
    if not IS_HALF:
        return False
    try:
        import torch
        d = str(dev or _dev())
        if not d.startswith("cuda"):
            return False
        i = _dev_index(d)
        i = torch.cuda.current_device() if i is None else i
        return torch.cuda.get_device_capability(i)[0] >= 7
    except Exception:
        return IS_HALF


def _workers() -> list:
    """GPU che lavorano insieme alla conversione ([] = "Più GPU" spento)."""
    try:
        from gpu_routes import gpu_workers
        return gpu_workers()
    except Exception:
        return []


_f0_lock = threading.Lock()


def _f0(*args, **kwargs):
    """extract_f0 sempre sulla GPU principale e una chiamata alla volta (i suoi modelli stanno li')."""
    with _f0_lock:
        i = _dev_index(_primary_dev())
        if i is None:
            return extract_f0(*args, **kwargs)
        import torch
        with torch.cuda.device(i):
            return extract_f0(*args, **kwargs)


from pipeline import dsp
from pipeline.params import ConvertParams
from pipeline.pitch import extract_f0, detect_key, auto_tune_f0, f0_to_semitones
from pipeline.separate import Cancelled

_SR_HUBERT = 16000
_WINDOW = 160                 # 10 ms a 16 kHz -> 100 frame/secondo
_SEGMENT_S = 30               # elaborazione a pezzi per non saturare la RAM
_PAD_S = 1                    # contesto extra ai lati di ogni pezzo (scartato dopo)

_F0_MIN, _F0_MAX = 50, 1100
_F0_MEL_MIN = 1127 * np.log(1 + _F0_MIN / 700)
_F0_MEL_MAX = 1127 * np.log(1 + _F0_MAX / 700)
_FEAT_DIM = 768                 # dimensione delle caratteristiche HuBERT (indice faiss)
_KEY_SAMPLE_S = 60              # secondi di audio usati per rilevare la tonalita'

_FAISS_PROBE = """
import sys
import faiss
import numpy as np

index = faiss.read_index(sys.argv[1])
if index.d != int(sys.argv[2]):
    raise RuntimeError("dimensione indice non compatibile")
try:
    ivf = faiss.extract_index_ivf(index)
    ivf.nprobe = 1
    ivf.make_direct_map()
except Exception:
    pass
if index.ntotal < 1:
    raise RuntimeError("indice vuoto")
query = np.random.default_rng(0).random((8, index.d), dtype=np.float32)
index.search(query, min(8, index.ntotal))
"""


def _probe_faiss_index(path: Path) -> tuple[bool, str]:
    """Esegue una ricerca FAISS fuori processo: gli errori nativi non terminano l'app."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", _FAISS_PROBE, str(path), str(_FEAT_DIM)],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return False, "verifica FAISS scaduta dopo 30 secondi"
    except OSError as e:
        return False, f"impossibile avviare la verifica FAISS ({e})"
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        return False, detail or f"processo di verifica terminato con codice {result.returncode}"
    return True, ""


def _f0_to_coarse(f0: np.ndarray) -> np.ndarray:
    f0_mel = 1127 * np.log(1 + f0 / 700)
    pos = f0_mel > 0
    f0_mel[pos] = (f0_mel[pos] - _F0_MEL_MIN) * 254 / (_F0_MEL_MAX - _F0_MEL_MIN) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    return np.rint(f0_mel).astype(np.int64)


# ------------------------------------------------------------------ HuBERT condiviso
_hubert_lock = threading.Lock()
_hubert = {}  # dispositivo -> (model, kind)


def get_hubert():
    dev = _dev()
    with _hubert_lock:
        if dev not in _hubert:
            half = _half(dev)
            try:
                import fairseq
                models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([str(HUBERT_MODEL_PATH)])
                model = models[0].to(dev)
                _hubert[dev] = ((model.half() if half else model.float()).eval(), "fairseq")
            except Exception as e:
                print(f"[RVC] fairseq non disponibile ({e}); uso transformers (content-vec).")
                from transformers import HubertModel
                model = HubertModel.from_pretrained("lengyue233/content-vec-best").to(dev)
                _hubert[dev] = ((model.half() if half else model.float()).eval(), "hf")
        return _hubert[dev]


def _hubert_features(wav):
    import torch
    model, kind = get_hubert()
    if kind == "fairseq":
        mask = torch.zeros(wav.shape, dtype=torch.bool, device=wav.device)
        return model.extract_features(source=wav, padding_mask=mask, output_layer=12)[0]
    return model(wav, output_hidden_states=True).hidden_states[12]


def analyze_voice(vocal_audio: np.ndarray, sr: int, params: ConvertParams,
                  converter: "RVCConverter | None" = None) -> tuple[dict, int]:
    """Analizza la voce cantata: tonalita' e tono ideale per il modello.

    Ritorna (chiave, semi-toni da applicare). La tonalita' serve all'auto-tune, il tono
    ideale sposta la voce nel registro in cui il modello rende meglio.
    """
    mono = dsp.to_mono(vocal_audio)
    audio16 = dsp.resample(mono, sr, _SR_HUBERT).astype(np.float32)
    sample = audio16[: int(_KEY_SAMPLE_S * _SR_HUBERT)]
    f0_ref = _f0(sample, params.pitch_method, 0, params.filter_radius)
    key = detect_key(f0_ref)
    shift = params.f0_up_key
    if params.auto_tone and converter is not None:
        ideal = converter._ideal_f0()
        if ideal > 0:
            auto_shift = int(round(f0_to_semitones(f0_ref, np.array([ideal], dtype=np.float32))))
            auto_shift = max(-7, min(7, auto_shift))   # oltre una quinta la base e la voce si contraddicono
            shift = max(-24, min(24, shift + auto_shift))
            key["ideal_f0"] = round(ideal, 1)
            key["shift"] = shift
    return key, shift


class RVCConverter:
    def __init__(self, model_name: str, _share=None):
        """model_name: cartella models/rvc/<model_name>/ con model.pth e (opzionale) index.index"""
        model_dir = MODELS_DIR / "rvc" / model_name
        self.name = model_name
        self._rep_lock = threading.Lock()
        self._reps = {}          # "Più GPU": copie del modello su altre schede
        self.pth_path = model_dir / "model.pth"
        self.index_path = model_dir / "index.index"
        if not self.pth_path.exists():
            raise FileNotFoundError(f"Modello RVC non trovato: {self.pth_path}")

        import torch
        import torch.serialization as _ts
        try:
            import fairseq.data.dictionary as _fdd
            _ts.add_safe_globals([_fdd.Dictionary])
        except Exception:
            pass
        try:
            ckpt = torch.load(str(self.pth_path), map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[RVC] torch.load weights_only=False fallito ({e}); riprovo con weights_only=True")
            try:
                ckpt = torch.load(str(self.pth_path), map_location="cpu", weights_only=True)
            except Exception as e2:
                raise RuntimeError(f"Impossibile caricare il modello {self.pth_path}: {e2}")

        version = str(ckpt.get("version", "v2"))
        use_f0 = int(ckpt.get("f0", 1))
        if version != "v2" or use_f0 != 1:
            raise NotImplementedError(
                f"Supportati solo modelli RVC v2 con F0 (questo e' version={version}, f0={use_f0})."
            )

        cfg = list(ckpt["config"])
        cfg[-3] = ckpt["weight"]["emb_g.weight"].shape[0]  # numero speaker reale
        self.tgt_sr = int(cfg[-1])

        from infer_module.models import SynthesizerTrnMs768NSFsid
        try:
            net_g = SynthesizerTrnMs768NSFsid(*cfg, is_half=_half())
        except TypeError:
            net_g = SynthesizerTrnMs768NSFsid(*cfg)
        if hasattr(net_g, "enc_q"):
            del net_g.enc_q
        net_g.load_state_dict(ckpt["weight"], strict=False)
        net_g.eval().to(_dev())
        self.net_g = net_g.half() if _half() else net_g.float()

        self.index = None
        self.big_npy = None
        if _share is not None:
            self.index, self.big_npy = _share.index, _share.big_npy  # copia su un'altra GPU: indice condiviso
        else:
            self._load_index(model_dir)
        get_hubert()  # condiviso: costa solo la prima volta

    # --------------------------------------------------------------- indice faiss
    def _load_index(self, model_dir: Path):
        """Carica index.index del modello (se c'e' ed e' compatibile).

        L'indice e' la "sede" delle caratteristiche vocali del modello: cercandolo dentro
        l'audio da convertire si ottiene una resa molto piu' vicina alla voce target.
        Se il file non c'e' ma i dati di addestramento del modello sono ancora in
        tools/rvc/logs/<nome>/3_feature768, l'indice viene ricostruito al volo.
        """
        import faiss

        path = model_dir / "index.index"
        if path.exists():
            try:
                can_search, reason = _probe_faiss_index(path)
                if not can_search:
                    print(f"[RVC] index disattivato: la ricerca FAISS non e' sicura ({reason}).")
                    return
                index = faiss.read_index(str(path))
                if index.d != _FEAT_DIM:
                    print(f"[RVC] index ignorato: {index.d} dimensioni invece di {_FEAT_DIM}.")
                    return
                try:
                    ivf = faiss.extract_index_ivf(index)
                    ivf.nprobe = 1
                    ivf.make_direct_map()  # senza questa mappa reconstruct() fallisce sugli indici IVF
                except Exception:
                    pass
                self.index = index
                print(f"[RVC] indice caricato: {path.name} ({index.ntotal} vettori).")
            except Exception as e:
                print(f"[RVC] index non leggibile ({e}); procedo senza index.")
            return

        # nessun file index: prova a ricostruirlo dai dati di addestramento
        try:
            self._build_index(model_dir)
        except Exception as e:
            print(f"[RVC] index non disponibile ({e}); la somiglianza al modello restera' disattivata.")

    def _build_index(self, model_dir: Path):
        from config import RVC_TRAIN_DIR
        feats_dir = RVC_TRAIN_DIR / "logs" / self.name / "3_feature768"
        files = sorted(feats_dir.glob("*.npy")) if feats_dir.exists() else []
        if not files:
            return
        import faiss
        big = np.concatenate([np.load(p).astype(np.float32) for p in files], axis=0)
        if big.ndim != 2 or big.shape[1] != _FEAT_DIM:
            print(f"[RVC] dati di addestramento non compatibili con l'indice ({big.shape}).")
            return
        rng = np.random.default_rng(1234)
        big = big[rng.permutation(big.shape[0])]
        if big.shape[0] > 200_000:  # oltre 200k vettori si prende un sottoinsieme rappresentativo
            big = big[rng.choice(big.shape[0], 200_000, replace=False)]
        n_ivf = max(1, min(int(16 * np.sqrt(big.shape[0])), big.shape[0] // 39))
        index = faiss.index_factory(_FEAT_DIM, f"IVF{n_ivf},Flat")
        ivf = faiss.extract_index_ivf(index)
        ivf.nprobe = 1
        ivf.make_direct_map()
        index.train(big)
        for i in range(0, big.shape[0], 8192):
            index.add(big[i: i + 8192])
        index_path = model_dir / "index.index"
        tmp = index_path.with_suffix(".index.tmp")
        faiss.write_index(index, str(tmp))
        tmp.replace(index_path)
        self.index = index
        print(f"[RVC] indice ricostruito dai dati di addestramento: {index.ntotal} vettori.")

    @property
    def has_index(self) -> bool:
        return self.index is not None

    def warmup(self):
        """Un'inferenza su 1 s di silenzio: compila i kernel CUDA, evita il 'primo passaggio lento'."""
        try:
            self._infer_segment(np.zeros(_SR_HUBERT, dtype=np.float32), ConvertParams())
        except Exception as e:
            print(f"[RVC] warmup ignorato: {e}")

    # --------------------------------------------------------------- inferenza
    def _infer_segment(self, seg: np.ndarray, p: ConvertParams, key: dict | None = None,
                        f0_shift: int = 0) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        dtype = torch.half if _half() else torch.float
        p_len = len(seg) // _WINDOW

        f0 = _f0(seg, p.pitch_method, f0_shift, p.filter_radius)
        if p.auto_tune > 0 and key:
            # intonazione corretta: ogni nota viene portata sulla scala della tonalita' rilevata
            f0 = auto_tune_f0(f0, key["tonic"], key["mode"], p.auto_tune)
        if p.vibrato < 0.999:
            # vibrato regolato: 1 = naturale, 0 = pitch stabilizzato (i salti si addolciscono)
            f0 = dsp.shape_vibrato(f0, p.vibrato, hop_s=0.01)
        if p.pitch_stabilize > 0.001:
            # stabilizzazione aggiuntiva: appiattisce i salti tra le note (anti autotune mal fatto)
            f0 = dsp.shape_vibrato(f0, 1.0 - p.pitch_stabilize, hop_s=0.01)
        f0 = dsp.fit_length(f0, p_len)
        pitchf = torch.from_numpy(f0).float()[None].to(_dev())
        pitch = torch.from_numpy(_f0_to_coarse(f0.copy()))[None].to(_dev())

        wav = torch.from_numpy(seg).float()[None].to(_dev()).to(dtype)
        with torch.inference_mode():
            feats = _hubert_features(wav)
            feats0 = feats.clone() if p.protect < 0.5 else None

            if self.index is not None and p.index_rate > 0:
                try:
                    npy = feats[0].float().cpu().numpy()
                    score, ix = self.index.search(npy, k=8)
                    weight = np.square(1.0 / np.maximum(score, 1e-9))
                    weight /= weight.sum(axis=1, keepdims=True)
                    if self.big_npy is not None:
                        retr_vectors = self.big_npy[ix]
                    else:
                        flat = ix.reshape(-1)
                        vecs = []
                        for i in flat:
                            ii = int(i)
                            if ii < 0:
                                vecs.append(np.zeros(self.index.d, dtype=np.float32))
                            else:
                                try:
                                    vecs.append(self.index.reconstruct(ii))
                                except Exception:
                                    vecs.append(np.zeros(self.index.d, dtype=np.float32))
                        retr_vectors = np.stack(vecs).reshape(ix.shape + (-1,))
                    npy = np.sum(retr_vectors * np.expand_dims(weight, axis=2), axis=1)
                    retr = torch.from_numpy(npy).unsqueeze(0).to(_dev()).to(feats.dtype)
                    feats = retr * p.index_rate + (1 - p.index_rate) * feats
                except Exception as e:
                    print(f"[RVC] index search fallito ({e}); procedo senza index.")

            feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            if feats0 is not None:
                feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

            if feats.shape[1] < p_len:
                p_len = feats.shape[1]
                pitch = pitch[:, :p_len]
                pitchf = pitchf[:, :p_len]
            feats = feats[:, :p_len]
            if feats0 is not None:
                feats0 = feats0[:, :p_len]
                pitchff = pitchf.clone()
                pitchff[pitchf > 0] = 1
                pitchff[pitchf < 1] = p.protect
                pitchff = pitchff.unsqueeze(-1)
                feats = (feats * pitchff + feats0 * (1 - pitchff)).to(feats0.dtype)

            lengths = torch.tensor([p_len], device=_dev())
            sid = torch.tensor([0], device=_dev()).long()
            out = self.net_g.infer(feats, lengths, pitch, pitchf, sid)[0][0, 0]
        return out.float().cpu().numpy()

    def _ideal_f0(self) -> float:
        """F0 mediano della voce del modello, dedotto dai dati di addestramento (2a_f0).

        Serve a capire in quale registro il modello rende bene: se la canzone e' molto piu'
        alta (o bassa) di quel registro, la voce va spostata.
        """
        d = RVC_TRAIN_DIR / "logs" / self.name / "2a_f0"
        if not d.exists():
            return 0.0
        medians = []
        for p in sorted(d.glob("*.npy"))[:60]:
            try:
                a = np.load(p).astype(np.float32)
            except Exception:
                continue
            a = a[a > 0]
            if a.size:
                medians.append(float(np.median(a)))
        return float(np.median(medians)) if medians else 0.0

    def _replica(self, dev):
        """Copia del modello sulla GPU `dev` (creata una volta sola, poi riusata)."""
        with self._rep_lock:
            r = self._reps.get(dev)
            if r is None:
                prev = getattr(_tls, "dev", None)
                _tls.dev = dev
                try:
                    r = RVCConverter(self.name, _share=self)
                finally:
                    _tls.dev = prev
                self._reps[dev] = r
            return r

    def _run_segments(self, run_seg, n, progress_cb, cancel_event):
        """Esegue i `n` pezzi della canzone. Con "Più GPU" i pezzi vengono distribuiti tra le schede:
        ogni scheda prende il prossimo pezzo libero, quindi quella piu' veloce ne fa di piu'."""
        def check():
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled()

        devs = _workers() if n >= 2 else []
        if n < 2:
            print("[gpu] conversione su una sola GPU: la voce e' un unico pezzo (meno di ~30 s), niente da dividere")
        elif len(devs) < 2:
            print("[gpu] conversione su una sola GPU: 'Più GPU' o 'Dividi la conversione' e' spento, "
                  "oppure c'e' una sola scheda")
        replicas = []
        if len(devs) >= 2:
            for d in devs[1:]:
                try:
                    replicas.append((d, self._replica(d)))
                except Exception as e:  # noqa: BLE001
                    print(f"[gpu] la GPU {d} non e' utilizzabile per la conversione ({type(e).__name__}: {e})")
        if len(devs) >= 2 and not replicas:
            print("[gpu] conversione su una sola GPU: la seconda scheda non si e' potuta preparare (vedi sopra)")
        if replicas:
            print(f"[gpu] conversione divisa tra {', '.join([devs[0]] + [d for d, _ in replicas])} ({n} pezzi)")
        if not replicas:
            out = []
            for i in range(n):
                check()
                out.append(run_seg(self, i))
                if progress_cb:
                    progress_cb((i + 1) / n)
            return out

        import queue
        q = queue.Queue()
        for i in range(n):
            q.put(i)
        results = [None] * n
        state = {"done": 0, "err": None, "per": {}}
        lock = threading.Lock()
        stop = threading.Event()

        def work(dev, model, is_primary):
            _tls.dev = dev
            try:
                import torch
                idx = _dev_index(dev)
                if idx is not None:
                    torch.cuda.set_device(idx)
            except Exception:
                pass
            try:
                while not stop.is_set():
                    try:
                        i = q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        check()
                        results[i] = run_seg(model, i)
                    except Cancelled:
                        raise
                    except Exception as e:  # noqa: BLE001
                        if is_primary:
                            raise
                        print(f"[gpu] {dev} lascia la conversione ({type(e).__name__}: {e}): "
                              "il pezzo passa all'altra GPU")
                        q.put(i)
                        return
                    with lock:
                        state["done"] += 1
                        state["per"][dev] = state["per"].get(dev, 0) + 1
                        done = state["done"]
                    if progress_cb:
                        progress_cb(done / n)
            except BaseException as e:  # noqa: BLE001
                state["err"] = state["err"] or e
                stop.set()

        threads = [threading.Thread(target=work, args=(d, m, False), daemon=True, name=f"conv-{d}")
                   for d, m in replicas]
        for t in threads:
            t.start()
        prev = getattr(_tls, "dev", None)
        try:
            work(devs[0], self, True)
        finally:
            _tls.dev = prev
        for t in threads:
            t.join()
        print("[gpu] pezzi convertiti: " + ", ".join(f"{d}={c}" for d, c in sorted(state["per"].items())))
        if state["err"] is not None:
            raise state["err"]
        for i in range(n):                      # pezzi rimasti indietro (una GPU e' uscita)
            if results[i] is None:
                check()
                results[i] = run_seg(self, i)
        return results

    def convert(self, vocal_audio: np.ndarray, sr: int, params: ConvertParams | None = None,
                progress_cb=None, cancel_event=None) -> np.ndarray:
        """
        vocal_audio: voce isolata (mono o stereo) a `sr` Hz.
        Ritorna audio mono float32 alla STESSA `sr` e stessa lunghezza dell'input.
        """
        p = params or ConvertParams()
        original_len = len(vocal_audio) if np.ndim(vocal_audio) == 1 else max(np.shape(vocal_audio))
        mono = dsp.to_mono(vocal_audio)
        if p.vocal_clean > 0:
            # pulizia PRIMA della conversione: una voce senza code di riverbero e soffi
            # viene convertita in modo molto piu' pulito
            mono = dsp.noise_gate(mono.astype(np.float32), sr, p.vocal_clean)
        audio16 = dsp.resample(mono, sr, _SR_HUBERT).astype(np.float32)

        # tonalita' della canzone (per l'auto-tune) e registro ideale del modello
        key = None
        shift = p.f0_up_key
        if p.auto_tune > 0 or p.auto_tone:
            if p.key_tonic >= 0:
                # la tonalita' e' gia' stata calcolata (chi ha avviato il job): il tono e' gia' deciso
                from pipeline.pitch import NOTE_NAMES
                key = {"tonic": p.key_tonic, "mode": p.key_mode,
                       "name": f"{NOTE_NAMES[p.key_tonic]} {'maggiore' if p.key_mode == 'major' else 'minore'}"}
                print(f"[RVC] tonalita': {key['name']} | tono applicato: {shift:+d} semitoni")
            else:
                sample = audio16[: int(_KEY_SAMPLE_S * _SR_HUBERT)]
                f0_ref = _f0(sample, p.pitch_method, 0, p.filter_radius)
                key = detect_key(f0_ref)
                if p.auto_tone:
                    ideal = self._ideal_f0()
                    if ideal > 0:
                        auto_shift = int(round(f0_to_semitones(f0_ref, np.array([ideal], dtype=np.float32))))
                        auto_shift = max(-2, min(2, auto_shift))   # massimo un tono intero: la voce non deve sprofondare
                        shift = max(-24, min(24, shift + auto_shift))
                        print(f"[RVC] tonalita' rilevata: {key['name']} | registro ideale del modello: "
                              f"{ideal:.0f} Hz | tono applicato: {shift:+d} semitoni")
                    else:
                        print("[RVC] registro del modello non determinabile: il tono resta quello impostato.")
                else:
                    print(f"[RVC] tonalita' rilevata: {key['name']} (correzione intonazione {p.auto_tune:.0%})")

        total = len(audio16)
        seg_len = _SEGMENT_S * _SR_HUBERT
        pad = _PAD_S * _SR_HUBERT
        spf = self.tgt_sr // 100
        n_seg = max(1, -(-total // seg_len))

        starts = list(range(0, total, seg_len))

        def run_seg(model, idx):
            start = starts[idx]
            end = min(start + seg_len, total)
            s, e = max(0, start - pad), min(total, end + pad)
            chunk = audio16[s:e]
            rem = len(chunk) % _WINDOW
            if rem:
                chunk = np.pad(chunk, (0, _WINDOW - rem))
            out = model._infer_segment(chunk, p, key=key, f0_shift=shift)
            head = (start - s) // _WINDOW * spf
            frames = -(-(end - start) // _WINDOW)
            return out[head: head + frames * spf]

        pieces = self._run_segments(run_seg, len(starts), progress_cb, cancel_event)

        # unione dei pezzi con dissolvenza incrociata ai bordi: elimina i click
        # che si sentono a ogni giunzione tra segmenti di 30 s inferiti separatamente.
        if pieces:
            fade_n = max(1, int(0.01 * self.tgt_sr))  # 10 ms di crossfade
            out_parts = [np.ascontiguousarray(pieces[0], dtype=np.float32)]
            for i in range(1, len(pieces)):
                prev = out_parts[-1]
                cur = np.ascontiguousarray(pieces[i], dtype=np.float32)
                n = min(fade_n, len(prev), len(cur))
                if n > 1:
                    w = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32))
                    out_parts[-1] = prev[:-n]
                    boundary = prev[-n:] * (1.0 - w) + cur[:n] * w
                    out_parts.append(boundary.astype(np.float32))
                    out_parts.append(cur[n:])
                else:
                    out_parts.append(cur)
            audio_out = np.concatenate(out_parts)
        else:
            audio_out = np.zeros(0, dtype=np.float32)
        audio_out = dsp.fit_length(audio_out, int(round(total / _SR_HUBERT * self.tgt_sr)))

        # dinamica: mescola il volume della voce originale con quello del modello
        if p.rms_mix_rate < 1.0:
            audio_out = dsp.change_rms(mono, sr, audio_out, self.tgt_sr, p.rms_mix_rate)

        # correzione dei salti di ottava: il modello a volte "scivola" di un'ottava
        if p.octave_guard and len(audio_out) > 0:
            try:
                out16 = dsp.resample(audio_out, self.tgt_sr, _SR_HUBERT).astype(np.float32)
                f0_ref = _f0(audio16, p.pitch_method, 0, p.filter_radius)
                f0_out = _f0(out16, p.pitch_method, 0, p.filter_radius)
                regions = dsp.find_octave_errors(f0_out, f0_ref, expected_shift=shift, tol_semitones=6.0)
                if regions:
                    audio_out = dsp.fix_pitch_regions(audio_out, self.tgt_sr, regions)
                    print(f"[RVC] corretti {len(regions)} tratti con salto di ottava.")
            except Exception as e:  # noqa: BLE001
                print(f"[RVC] controllo dei salti di ottava non riuscito ({e}).")

        # voce originale sotto la convertita: restano respiri e consonanti reali
        if p.orig_mix > 0 and len(mono) > 0:
            w = float(np.clip(p.orig_mix, 0.0, 0.3))
            orig = dsp.fit_length(mono.astype(np.float32), len(audio_out))
            r_conv = float(np.sqrt(np.mean(audio_out ** 2)) + 1e-9)
            r_orig = float(np.sqrt(np.mean(orig ** 2)) + 1e-9)
            orig = orig * (r_conv / r_orig)
            audio_out = (audio_out * (1.0 - w) + orig * w).astype(np.float32)

        # pulizia post-conversione: rimuove valori anomali (NaN/Inf) che causano scoppio
        # e applica un gate leggero sui silenzi per eliminare gracchio e fruscio residuo
        audio_out = np.nan_to_num(audio_out, nan=0.0, posinf=0.0, neginf=0.0)
        if len(audio_out) > 0:
            audio_out = dsp.noise_gate(audio_out, self.tgt_sr, 0.15).astype(np.float32)

        # voce stile Vocaloid: intonazione quantizzata alle semitoni, vibrato quasi azzerato,
        # alti brillanti per il timbro sintetico cristallino
        if p.vocaloid_mode and len(audio_out) > 0:
            audio_out = dsp.apply_vocaloid(audio_out, self.tgt_sr, float(getattr(p, "vocaloid_amount", 0.6)))

        peak = np.abs(audio_out).max() if len(audio_out) else 0.0
        if peak > 1.0:
            audio_out = audio_out / (peak / 0.99)

        audio_out = dsp.resample(audio_out, self.tgt_sr, sr)
        audio_out = dsp.fit_length(audio_out.astype(np.float32), original_len)
        return audio_out


class ModelHub:
    """Cache LRU dei modelli RVC. Thread-safe."""

    def __init__(self, capacity: int = MODEL_CACHE_SIZE, factory=RVCConverter):
        self.capacity = max(1, capacity)
        self._factory = factory
        self._models: "OrderedDict[str, object]" = OrderedDict()
        self._lock = threading.RLock()
        self._warmup_thread: threading.Thread | None = None

    def get(self, name: str):
        with self._lock:
            if name in self._models:
                self._models.move_to_end(name)
                return self._models[name]
            m = self._factory(name)
            self._models[name] = m
            while len(self._models) > self.capacity:
                self._models.popitem(last=False)
                self._free_gpu()
            return m

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._models)

    def invalidate(self, name: str):
        with self._lock:
            if self._models.pop(name, None) is not None:
                self._free_gpu()

    def unload_all(self):
        with self._lock:
            cancel = getattr(self, "_warmup_cancel", None)
            if cancel is not None:
                cancel.set()
            warmup = self._warmup_thread
            self._models.clear()
        if warmup and warmup is not threading.current_thread():
            warmup.join(timeout=30)
            if warmup.is_alive():
                raise RuntimeError("Il precaricamento di un modello vocale e' ancora in corso.")
        self._free_gpu()

    def warmup_async(self, name: str, delay: float = 0.0):
        """Precarica il modello in background.

        'delay' serve all'app desktop: l'avvio della finestra (WebView2) e il caricamento
        di torch/CUDA nello stesso momento fanno crashare il processo (access violation in
        msvcp140). Percio' il warmup parte dopo qualche secondo, quando la finestra e' pronta.
        Se arriva un'altra richiesta nel frattempo, la precedente viene annullata: cosi'
        non si carica lo stesso modello piu' volte.
        """
        cancel = threading.Event()
        with self._lock:
            old = getattr(self, "_warmup_cancel", None)
            if old is not None:
                old.set()
            self._warmup_cancel = cancel

        def _run():
            try:
                try:
                    from gpu_routes import use_gpu
                    use_gpu("convert")          # anche il thread di warmup usa la GPU di conversione
                except Exception:
                    pass
                if delay and cancel.wait(delay):
                    return                      # annullato: c'e' una richiesta piu' recente
                with self._lock:
                    if name in self._models:   # gia' caricato (conversione in corso): non serve
                        return
                m = self.get(name)
                if hasattr(m, "warmup"):
                    m.warmup()
            except Exception as e:
                print(f"[hub] warmup di {name} fallito: {e}")
            finally:
                with self._lock:
                    if self._warmup_thread is threading.current_thread():
                        self._warmup_thread = None

        thread = threading.Thread(target=_run, daemon=True)
        with self._lock:
            self._warmup_thread = thread
        thread.start()

    @staticmethod
    def _free_gpu():
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


hub = ModelHub()


class SeedVCConverter:
    def __init__(self):
        if not SEED_VC_DIR.exists():
            raise FileNotFoundError(f"Seed-VC non trovato in {SEED_VC_DIR}. Clona il repo (vedi README).")
        sys.path.insert(0, str(SEED_VC_DIR))
        from inference import SeedVCInference
        self.engine = SeedVCInference(device=_dev())

    def convert(self, source_audio, reference_audio, sr):
        return self.engine.convert(source=source_audio, reference=reference_audio, sr=sr)
