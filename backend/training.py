"""
Allenamento di una voce RVC (v2, con pitch) a partire da una cartella di audio.

Le fasi di preparazione sono nostre (usano gli stessi modelli dell'inferenza, quindi le caratteristiche
coincidono con quelle usate poi in conversione):
    1. preparazione audio   -> 0_gt_wavs / 1_16k_wavs      (facoltativo: isola prima la voce con Demucs)
    2. pitch (F0)           -> 2a_f0 / 2b-f0nsf
    3. caratteristiche voce -> 3_feature768                 (HuBERT/content-vec, layer 12)
La fase 4 (training vero) e' il programma ufficiale di RVC (infer/modules/train/train.py, scaricato dalla
scheda "Scarica modelli"), lanciato come processo separato con gli stessi argomenti della WebUI di RVC.
Poi: indice faiss e installazione in models/rvc/<nome>/.

Python puro nel modulo: gli import pesanti (torch, soundfile, ...) stanno dentro le funzioni reali delle
fasi, che nei test si sostituiscono con funzioni finte (parametro `steps`).
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path

SRS = {"32k": 32000, "40k": 40000, "48k": 48000}
F0_METHODS = ("rmvpe", "crepe", "harvest")
FINAL_EXIT_CODES = (0, 2333333)          # train.py termina con os._exit(2333333) quando ha finito
STAGES = [("prepara", "Preparazione audio", 0, 8), ("pitch", "Estrazione del pitch", 8, 20),
          ("feature", "Caratteristiche della voce", 20, 35), ("train", "Allenamento", 35, 92),
          ("index", "Indice di somiglianza", 92, 97), ("install", "Installazione della voce", 97, 100)]
_NAME_RE = re.compile(r"^[A-Za-z0-9][\w\- ]{0,47}$")


class TrainCancelled(Exception):
    pass


@dataclass
class TrainConfig:
    name: str = "MiaVoce"
    sr: str = "40k"
    epochs: int = 200
    save_every: int = 25
    batch_size: int = 4
    f0_method: str = "rmvpe"
    isolate_vocals: bool = False
    build_index: bool = True
    pretrained: bool = True
    save_latest: bool = True
    install_as: str = ""

    @staticmethod
    def parse(raw: dict) -> "TrainConfig":
        c = TrainConfig()
        name = str(raw.get("name", "")).strip()
        if not _NAME_RE.match(name):
            raise ValueError("Il nome dell'esperimento deve avere 1-48 caratteri: lettere, numeri, spazi, - e _.")
        c.name = name
        c.sr = str(raw.get("sr", c.sr))
        if c.sr not in SRS:
            raise ValueError("La frequenza deve essere 32k, 40k o 48k.")
        for key, lo, hi in (("epochs", 1, 5000), ("save_every", 1, 1000), ("batch_size", 1, 64)):
            try:
                v = int(float(raw.get(key, getattr(c, key))))
            except (TypeError, ValueError):
                raise ValueError(f"Valore non valido per {key}")
            setattr(c, key, max(lo, min(hi, v)))
        c.f0_method = str(raw.get("f0_method", c.f0_method))
        if c.f0_method not in F0_METHODS:
            raise ValueError("Metodo pitch non valido.")
        for key in ("isolate_vocals", "build_index", "pretrained", "save_latest"):
            v = raw.get(key, getattr(c, key))
            setattr(c, key, v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on"))
        ia = str(raw.get("install_as") or "").strip() or c.name
        if not _NAME_RE.match(ia):
            raise ValueError("Il nome della voce non e' valido.")
        c.install_as = ia
        return c


def f0_to_coarse(f0: "list | object"):
    import numpy as np
    f0 = np.asarray(f0, dtype=np.float64).copy()
    lo = 1127 * np.log(1 + 50 / 700)
    hi = 1127 * np.log(1 + 1100 / 700)
    mel = 1127 * np.log(1 + f0 / 700)
    pos = mel > 0
    mel[pos] = (mel[pos] - lo) * 254 / (hi - lo) + 1
    mel[mel <= 1] = 1
    mel[mel > 255] = 255
    return np.rint(mel).astype(np.int64)


def kill_tree(proc: subprocess.Popen):
    """Ferma il processo e i suoi figli (il training RVC avvia processi di lavoro)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=0x08000000)
        else:
            import signal
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                proc.terminate()
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass


class Trainer:
    def __init__(self, train_dir: Path, rvc_dir: Path, models_dir: Path, steps: dict | None = None,
                 python_exe: str | None = None, pip_install=None, device: str = "cpu"):
        self.train_dir = Path(train_dir)
        self.rvc = Path(rvc_dir)
        self.models = Path(models_dir)
        self.python = python_exe or __import__("downloads")._python_exe()
        self.device = device
        self._pip = pip_install or self._default_pip
        self._steps = steps or {}
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._log_pos: dict[str, int] = {}     # byte gia' letti da ogni train.log
        self._tail: list[str] = []              # ultime righe del log corrente
        self.state = self._idle()

    # ------------------------------------------------------------------ stato
    @staticmethod
    def _idle():
        return {"status": "idle", "name": None, "stage": None, "stage_label": "", "percent": 0.0, "epoch": 0,
                "epochs": 0, "message": "", "error": None, "started": None, "finished": None, "installed_as": None,
                "eta_s": None}

    def get_state(self) -> dict:
        with self._lock:
            return dict(self.state)

    @property
    def running(self) -> bool:
        return self.state["status"] == "running"

    def _set(self, **kw):
        with self._lock:
            self.state.update(kw)

    def _stage(self, key: str, frac: float, msg: str = ""):
        for k, label, lo, hi in STAGES:
            if k == key:
                frac = max(0.0, min(1.0, frac))
                pct = round(lo + (hi - lo) * frac, 1)
                with self._lock:
                    self.state.update(stage=k, stage_label=label, percent=max(pct, self.state["percent"] if self.state["stage"] == k else 0.0))
                    if msg:
                        self.state["message"] = msg
                    st = self.state["started"] or time.time()
                    el = time.time() - st
                    p = self.state["percent"]
                    self.state["eta_s"] = round(el * (100 - p) / p) if p >= 12 and el > 20 and key == "train" else None
                return

    # ----------------------------------------------------------- cartelle
    def exp_dir(self, name: str) -> Path:
        return self.rvc / "logs" / name

    def dataset_dir(self, name: str) -> Path:
        return self.train_dir / name / "dataset"

    def log_path(self, name: str) -> Path:
        return self.train_dir / name / "train.log"

    def state_file(self, name: str) -> Path:
        return self.train_dir / name / "state.json"

    def _log(self, name: str, line: str):
        try:
            p = self.log_path(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8", errors="replace") as f:
                f.write(line.rstrip("\n") + "\n")
        except OSError:
            pass

    def read_log(self, name: str, tail: int = 200) -> list[str]:
        try:
            return self.log_path(name).read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
        except OSError:
            return []

    def _tail_log(self, name: str) -> list[str]:
        """Righe nuove del train.log: il processo RVC scrive direttamente sul file, quindi se l'app
        muore l'output resta intatto e l'allenamento si puo' riagganciare al riavvio."""
        p = self.log_path(name)
        out: list[str] = []
        try:
            with open(p, "rb") as f:
                f.seek(self._log_pos.get(name, 0))
                data = f.read()
                self._log_pos[name] = f.tell()
            txt = data.decode("utf-8", errors="replace")
            out = [l for l in txt.splitlines() if l.strip()]
        except OSError:
            return []
        return out

    def _drain(self, cfg, lines: list[str]):
        for ln in lines:
            self._parse_progress(cfg, ln)
        self._tail = (self._tail + lines)[-60:]

    def _run_file(self, name: str) -> Path:
        return self.train_dir / name / "run.json"

    def _write_run(self, cfg, pid: int | None):
        try:
            p = self._run_file(cfg.name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"pid": pid, "name": cfg.name, "started": time.time(),
                                     "config": asdict(cfg)}), encoding="utf-8")
        except OSError:
            pass

    def _clear_run(self, name: str):
        try:
            self._run_file(name).unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if not pid or pid <= 0:
            return False
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                                 text=True, creationflags=0x08000000)
            return str(pid) in (out.stdout or "")
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def recover(self):
        """Al riavvio: se un allenamento e' rimasto vivo (l'app era stata chiusa) lo si riaggancia,
        altrimenti si completa l'installazione di una voce gia' allenata."""
        if self.running:
            return
        for d in sorted(self.train_dir.glob("*")) if self.train_dir.exists() else []:
            rp = d / "run.json"
            if not rp.exists():
                continue
            try:
                info = json.loads(rp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rp.unlink(missing_ok=True)
                continue
            name = str(info.get("name") or d.name)
            pid = int(info.get("pid") or 0)
            raw = info.get("config") or {}
            cfg = None
            try:
                cfg = TrainConfig(**{k: v for k, v in raw.items() if k in TrainConfig.__dataclass_fields__})
            except Exception:
                cfg = None
            if cfg is None:
                try:
                    cfg = TrainConfig.parse({"name": name})
                except ValueError:
                    rp.unlink(missing_ok=True)
                    continue
            if self._pid_alive(pid):
                self._log(name, f"[app] riaggancio all'allenamento '{name}' (processo {pid} ancora attivo)")
                self.state.update(status="running", name=name, epochs=cfg.epochs, started=info.get("started"),
                                  message="Allenamento ripreso dopo la chiusura dell'app", percent=35.0, stage="train",
                                  stage_label="Allenamento", error=None)
                self._thread = threading.Thread(target=self._recover_run, args=(cfg, pid), daemon=True)
                self._thread.start()
                return
            # il processo e' morto: se i pesi ci sono si completa l'installazione
            rp.unlink(missing_ok=True)
            if self._weights_ready(cfg):
                self._log(name, f"[app] l'allenamento di '{name}' e' stato interrotto: completo l'installazione")
                self.state.update(status="running", name=name, epochs=cfg.epochs, message="Completamento dell'installazione",
                                  percent=92.0, stage="install", stage_label="Installazione della voce", error=None)
                self._thread = threading.Thread(target=self._recover_finish, args=(cfg,), daemon=True)
                self._thread.start()
                return

    def _recover_run(self, cfg: TrainConfig, pid: int):
        name = cfg.name
        self._log_pos[name] = 0
        try:
            while self._pid_alive(pid):
                self._drain(cfg, self._tail_log(name))
                time.sleep(1.0)
            self._drain(cfg, self._tail_log(name))
            if not self._weights_ready(cfg):
                raise RuntimeError("L'allenamento si e' fermato senza produrre il modello.\n" + "\n".join(self._tail[-8:]))
            self._stage("index", 0.0, "Costruzione dell'indice")
            self._steps.get("index", self._real_index)(cfg, self.exp_dir(name), self._index_target(cfg), self._cancel)
            self._stage("install", 0.0, "Installazione della voce")
            self._install(cfg)
            self._write_state(cfg, finished=True)
            self._clear_run(name)
            self._set(status="done", percent=100.0, message="Voce pronta", finished=time.time(),
                      installed_as=cfg.install_as, eta_s=None)
            self._log(name, f"=== Fatto: voce '{cfg.install_as}' installata ===")
        except Exception as e:  # noqa: BLE001
            self._set(status="error", error=f"{e}", message="Errore", finished=time.time(), eta_s=None)
            self._log(name, f"ERRORE: {e}")

    def _recover_finish(self, cfg: TrainConfig):
        name = cfg.name
        try:
            self._steps.get("index", self._real_index)(cfg, self.exp_dir(name), self._index_target(cfg), self._cancel)
            self._install(cfg)
            self._write_state(cfg, finished=True)
            self._set(status="done", percent=100.0, message="Voce pronta", finished=time.time(),
                      installed_as=cfg.install_as, eta_s=None)
            self._log(name, f"=== Fatto: voce '{cfg.install_as}' installata ===")
        except Exception as e:  # noqa: BLE001
            self._set(status="error", error=f"{e}", message="Errore", finished=time.time(), eta_s=None)
            self._log(name, f"ERRORE: {e}")

    def experiments(self) -> list[dict]:
        out = []
        if not self.train_dir.exists():
            return out
        for d in sorted(self.train_dir.iterdir(), key=lambda p: p.name.lower()):
            if not d.is_dir() or not _NAME_RE.match(d.name):
                continue
            files = [f for f in (d / "dataset").glob("*") if f.is_file()] if (d / "dataset").exists() else []
            info = {}
            try:
                info = json.loads((d / "state.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            out.append({"name": d.name, "files": len(files), "size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 1),
                        "epochs_done": info.get("epochs_done", 0), "config": info.get("config"), "installed_as": info.get("installed_as")})
        return out

    def delete_experiment(self, name: str):
        if self.running and self.state["name"] == name:
            raise RuntimeError("L'allenamento e' in corso: fermalo prima.")
        if not _NAME_RE.match(name):
            raise ValueError("Nome non valido")
        shutil.rmtree(self.train_dir / name, ignore_errors=True)
        shutil.rmtree(self.exp_dir(name), ignore_errors=True)

    # -------------------------------------------------------------- controllo
    def start(self, cfg: TrainConfig, extra_files: list[Path] | None = None):
        with self._lock:
            if self.running:
                raise RuntimeError("C'e' gia' un allenamento in corso.")
            files = sorted(f for f in (self.dataset_dir(cfg.name).glob("*") if self.dataset_dir(cfg.name).exists() else []) if f.is_file())
            if extra_files:
                files += list(extra_files)
            if not files and not (self.exp_dir(cfg.name) / "3_feature768").exists():
                raise ValueError("Questo esperimento non ha ancora audio: aggiungi i file della voce.")
            self._cancel.clear()
            self.state = self._idle()
            self.state.update(status="running", name=cfg.name, epochs=cfg.epochs, started=time.time(), message="Avvio...")
            self._thread = threading.Thread(target=self._run, args=(cfg, files), daemon=True)
            self._thread.start()

    def stop(self) -> bool:
        if not self.running:
            return False
        self._cancel.set()
        p = self._proc
        if p and p.poll() is None:
            kill_tree(p)
        self._set(message="Interruzione...")
        return True

    def wait(self, timeout: float = 60.0):
        t = self._thread
        if t:
            t.join(timeout)

    def _check(self):
        if self._cancel.is_set():
            raise TrainCancelled()

    # ------------------------------------------------------------------ flusso
    def _run(self, cfg: TrainConfig, files: list[Path]):
        name = cfg.name
        exp = self.exp_dir(name)
        try:
            self._log(name, f"=== Allenamento '{name}' ({cfg.sr}, {cfg.epochs} epoche) ===")
            self._preflight(cfg)
            exp.mkdir(parents=True, exist_ok=True)
            step = lambda k: self._steps.get(k) or getattr(self, "_real_" + k)

            if not self._ready(exp, "0_gt_wavs", ".wav") or files:
                self._stage("prepara", 0.0, "Preparazione dell'audio")
                n = step("prepare")(cfg, files, exp, lambda f, m="": self._stage("prepara", f, m or "Preparazione dell'audio"), self._cancel)
                self._log(name, f"audio preparato: {n} pezzi")
            self._check()
            self._stage("pitch", 0.0, "Estrazione del pitch")
            step("f0")(cfg, exp, lambda f: self._stage("pitch", f, "Estrazione del pitch"), self._cancel)
            self._check()
            self._stage("feature", 0.0, "Caratteristiche della voce")
            step("features")(cfg, exp, lambda f: self._stage("feature", f, "Caratteristiche della voce"), self._cancel)
            self._check()
            n_rows = self._write_filelist_and_config(cfg, exp)
            self._log(name, f"filelist: {n_rows} esempi")
            self._stage("train", 0.0, "Avvio dell'allenamento")
            self._free_gpu()
            self._run_training(cfg, exp)
            self._check()
            if cfg.build_index:
                self._stage("index", 0.0, "Costruzione dell'indice")
                self._steps.get("index", self._real_index)(cfg, exp, self._index_target(cfg), self._cancel)
            self._check()
            self._stage("install", 0.0, "Installazione della voce")
            self._install(cfg)
            self._write_state(cfg, finished=True)
            self._set(status="done", percent=100.0, message="Voce pronta", finished=time.time(), installed_as=cfg.install_as, eta_s=None)
            self._log(name, f"=== Fatto: voce '{cfg.install_as}' installata ===")
        except TrainCancelled:
            self._write_state(cfg)
            self._set(status="cancelled", message="Interrotto: puoi riprendere piu' tardi dallo stesso punto", finished=time.time(), eta_s=None)
            self._log(name, "=== Interrotto ===")
        except Exception as e:  # noqa: BLE001
            self._write_state(cfg)
            self._set(status="error", error=f"{e}", message="Errore", finished=time.time(), eta_s=None)
            self._log(name, f"ERRORE: {e}")
        finally:
            self._proc = None
            self._clear_run(name)

    def _preflight(self, cfg: TrainConfig):
        script = self.rvc / "infer" / "modules" / "train" / "train.py"
        if not script.exists():
            raise RuntimeError("Manca il codice di allenamento RVC: scaricalo dalla scheda \"Scarica modelli\".")
        for f in ("configs/v1/40k.json", "configs/v2/32k.json", "configs/v2/48k.json"):
            pass  # esiste solo quello che serve (vedi _config_json)
        if not self._config_json(cfg).exists():
            raise RuntimeError(f"Nel codice RVC manca {self._config_json(cfg).relative_to(self.rvc)}: scaricalo di nuovo.")
        self.patch_rvc_code(cfg.name)
        if cfg.pretrained:
            g, d = self._pretrained(cfg)
            if not g.exists() or not d.exists():
                raise RuntimeError(f"Mancano i modelli di partenza a {cfg.sr}: scaricali dalla scheda \"Scarica modelli\" "
                                   f"oppure togli la spunta \"Parti da un modello base\".")

    def patch_rvc_code(self, name: str = "") -> bool:
        """Il codice RVC va adattato per funzionare su Windows con una sola GPU:
          - matplotlib >= 3.10 ha rimosso tostring_rgb() (l'allenamento si ferma alla prima epoca)
          - senza matplotlib lo spettrogramma non si puo' disegnare: si salta l'immagine invece di fermare l'allenamento
          - DDP con gloo e tensori CUDA va in errore su Windows: si usa un sostituto leggero
          - i worker del DataLoader esauriscono la RAM: se ne riducono
        Le correzioni sono minime e vengono applicate una volta sola."""
        changed = self._patch_rvc_matplotlib(name)
        changed = self._patch_rvc_no_mpl(name) or changed
        changed = self._patch_rvc_ddp(name) or changed
        return changed

    def _patch_rvc_no_mpl(self, name: str = "") -> bool:
        """Senza matplotlib lo spettrogramma non si disegna: l'immagine di anteprima salta,
        l'allenamento prosegue (matplotlib serve solo per le immagini, non per i pesi)."""
        p = self.rvc / "infer" / "lib" / "train" / "utils.py"
        if not p.exists():
            return False
        try:
            s = p.read_text(encoding="utf-8")
        except OSError:
            return False
        old = "def plot_spectrogram_to_numpy(spectrogram):\n    global MATPLOTLIB_FLAG\n    if not MATPLOTLIB_FLAG:\n        import matplotlib"
        if old not in s:
            return False
        new = ("def plot_spectrogram_to_numpy(spectrogram):\n"
               "    global MATPLOTLIB_FLAG\n"
               "    try:\n"
               "        import matplotlib\n"
               "    except Exception:\n"
               "        import numpy as _np\n"
               "        return _np.zeros((64, 256, 3), dtype='uint8')\n"
               "    if not MATPLOTLIB_FLAG:")
        try:
            p.write_text(s.replace(old, new), encoding="utf-8")
        except OSError:
            return False
        if name:
            self._log(name, "[app] codice RVC: lo spettrogramma funziona anche senza matplotlib")
        return True

    def _patch_rvc_matplotlib(self, name: str = "") -> bool:
        p = self.rvc / "infer" / "lib" / "train" / "utils.py"
        if not p.exists():
            return False
        try:
            s = p.read_text(encoding="utf-8")
        except OSError:
            return False
        old = 'data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep="")'
        if old not in s:
            return False
        new = ('buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)\n'
               '    data = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[:, :, :3]')
        try:
            p.write_text(s.replace(old, new), encoding="utf-8")
        except OSError:
            return False
        if name:
            self._log(name, "[app] codice RVC adattato a matplotlib 3.10+")
        return True

    _DDP_BLOCK = """
class _SingleGPU(torch.nn.Module):
    \"\"\"Sostituto di DDP per una sola GPU: su Windows DDP con gloo e tensori CUDA va in errore.\"\"\"

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

"""

    def _patch_rvc_ddp(self, name: str = "") -> bool:
        p = self.rvc / "infer" / "modules" / "train" / "train.py"
        if not p.exists():
            return False
        try:
            s = p.read_text(encoding="utf-8")
        except OSError:
            return False
        repl = {
            "net_g = DDP(net_g, device_ids=[rank])": "net_g = _SingleGPU(net_g)",
            "net_d = DDP(net_d, device_ids=[rank])": "net_d = _SingleGPU(net_d)",
            "net_g = DDP(net_g)": "net_g = _SingleGPU(net_g)",
            "net_d = DDP(net_d)": "net_d = _SingleGPU(net_d)",
            # 4 worker + prefetch 8 esauriscono la RAM (ogni worker e' un processo con torch e CUDA)
            "num_workers=4,": "num_workers=2,",
            "prefetch_factor=8,": "prefetch_factor=2,",
        }
        hit = False
        out = []
        for ln in s.splitlines(keepends=True):
            for a, b in repl.items():
                if a in ln:
                    ln = ln.replace(a, b)
                    hit = True
            out.append(ln)
        if not hit:
            return False
        s = "".join(out)
        if "class _SingleGPU" not in s:
            marker = "def run(rank, n_gpus, hps, logger"
            i = s.find(marker)
            if i < 0:
                return False
            s = s[:i] + self._DDP_BLOCK.lstrip("\n") + "\n" + s[i:]
        try:
            p.write_text(s, encoding="utf-8")
        except OSError:
            return False
        if name:
            self._log(name, "[app] codice RVC adattato: DDP disattivato (una sola GPU)")
        return True

    @staticmethod
    def _ready(exp: Path, sub: str, ext: str) -> bool:
        d = exp / sub
        return d.exists() and any(p.suffix == ext for p in d.iterdir())

    def _pretrained(self, cfg):
        base = self.rvc / "assets" / "pretrained_v2"
        return base / f"f0G{cfg.sr}.pth", base / f"f0D{cfg.sr}.pth"

    def _config_json(self, cfg) -> Path:
        # come la WebUI di RVC: v2 a 40k usa la configurazione v1
        sub = "v1" if cfg.sr == "40k" else "v2"
        return self.rvc / "configs" / sub / f"{cfg.sr}.json"

    # ---------------------------------------------------- filelist + configurazione
    def _write_filelist_and_config(self, cfg: TrainConfig, exp: Path) -> int:
        gt, feat, f0d, nsf = (exp / "0_gt_wavs", exp / "3_feature768", exp / "2a_f0", exp / "2b-f0nsf")
        stem = lambda p: p.name.split(".")[0]
        names = ({stem(p) for p in gt.glob("*.wav")} & {stem(p) for p in feat.glob("*.npy")}
                 & {stem(p) for p in f0d.glob("*.npy")} & {stem(p) for p in nsf.glob("*.npy")})
        if len(names) < 3:
            raise RuntimeError(f"Troppo pochi esempi utili ({len(names)}): servono almeno qualche minuto di voce pulita.")
        rows = [f"{gt.as_posix()}/{n}.wav|{feat.as_posix()}/{n}.npy|{f0d.as_posix()}/{n}.wav.npy|{nsf.as_posix()}/{n}.wav.npy|0"
                for n in sorted(names)]
        mute = self.rvc / "logs" / "mute"
        if (mute / "0_gt_wavs" / f"mute{cfg.sr}.wav").exists():
            for _ in range(2):
                rows.append(f"{mute.as_posix()}/0_gt_wavs/mute{cfg.sr}.wav|{mute.as_posix()}/3_feature768/mute.npy|"
                            f"{mute.as_posix()}/2a_f0/mute.wav.npy|{mute.as_posix()}/2b-f0nsf/mute.wav.npy|0")
        random.shuffle(rows)
        (exp / "filelist.txt").write_text("\n".join(rows), encoding="utf-8")
        cj = exp / "config.json"
        if not cj.exists():
            shutil.copyfile(self._config_json(cfg), cj)
        return len(names)

    # --------------------------------------------------------------- training
    def _train_cmd(self, cfg: TrainConfig, batch: int | None = None) -> list[str]:
        g, d = self._pretrained(cfg)
        bs = batch or cfg.batch_size
        cmd = [self.python, "-u", "infer/modules/train/train.py", "-e", cfg.name, "-sr", cfg.sr, "-f0", "1",
               "-bs", str(bs), "-te", str(cfg.epochs), "-se", str(cfg.save_every)]
        if cfg.pretrained:
            cmd += ["-pg", g.relative_to(self.rvc).as_posix(), "-pd", d.relative_to(self.rvc).as_posix()]
        cmd += ["-l", "1" if cfg.save_latest else "0", "-c", "0", "-sw", "1", "-v", "v2"]
        if self.device == "cuda":
            cmd += ["-g", "0"]
        return cmd

    def _weights_ready(self, cfg: TrainConfig) -> bool:
        """True se il codice RVC ha gia' scritto i pesi della voce."""
        if list(self.exp_dir(cfg.name).glob("G_*.pth")):
            return True
        return (self.rvc / "assets" / "weights" / f"{cfg.name}.pth").exists()

    @staticmethod
    def _free_gpu():
        """Libera la VRAM tenuta dall'app (modelli in cache): l'allenamento ha bisogno di tutta la GPU.
        Le fasi di preparazione (pitch e caratteristiche) girano dentro il processo dell'app e lasciano
        in memoria i modelli: senza questo svuotamento l'allenamento non trova memoria sulla GPU."""
        try:
            import torch
            for mod, attr in (("pipeline.convert", "_hubert"), ("pipeline.pitch", "_rmvpe")):
                try:
                    m = __import__(mod, fromlist=["x"])
                    if attr == "_hubert":
                        lock = getattr(m, "_hubert_lock", None)
                        if lock is None:
                            setattr(m, attr, {})
                        else:
                            with lock:
                                cache = getattr(m, attr, None)
                                if isinstance(cache, dict):
                                    cache.clear()
                                else:
                                    setattr(m, attr, {})
                    elif getattr(m, attr, None) is not None:
                        setattr(m, attr, None)
                except Exception:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    _EPOCH_END = re.compile(r"====>\s*Epoch:\s*(\d+)")
    _EPOCH_PROG = re.compile(r"Train Epoch:\s*(\d+)\s*\[(\d+)%\]")
    _EPOCH_LOSS = re.compile(r"====>\s*Epoch:\s*(\d+).*?'gen_loss':\s*'?([\d.]+)'?.*?"
                              r"(?:'disc_loss':\s*'?([\d.]+)'?)?", re.S)
    _MISSING = re.compile(r"No module named '([\w\.\-]+)'")

    def _run_training(self, cfg: TrainConfig, exp: Path):
        env = dict(os.environ)
        env.update(PYTHONPATH=str(self.rvc) + os.pathsep + env.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8",
                   PYTHONUNBUFFERED="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", no_proxy="*")
        tried: set[str] = set()
        batch = cfg.batch_size
        for attempt in range(6):
            self._check()
            tail: list[str] = []
            cmd = self._train_cmd(cfg, batch)
            self._log(cfg.name, "$ " + " ".join(cmd))
            # l'output va direttamente sul file di log: se l'app viene chiusa l'allenamento continua
            # e al riavvio lo si riaggancia (niente output perso, nessun processo bloccato)
            logp = self.log_path(cfg.name)
            logp.parent.mkdir(parents=True, exist_ok=True)
            with open(logp, "a", encoding="utf-8", errors="replace") as fh:
                self._proc = subprocess.Popen(cmd, cwd=str(self.rvc), env=env, stdout=fh,
                                              stderr=subprocess.STDOUT,
                                              creationflags=0x08000000 if os.name == "nt" else 0,
                                              start_new_session=(os.name != "nt"))
                self._write_run(cfg, self._proc.pid)
                while True:
                    new = self._tail_log(cfg.name)
                    if new:
                        self._drain(cfg, new)
                        tail = (tail + new)[-40:]
                    if self._proc.poll() is not None:
                        break
                    self._check()
                    time.sleep(0.4)
                code = self._proc.returncode
            new = self._tail_log(cfg.name)
            if new:
                self._drain(cfg, new)
                tail = (tail + new)[-40:]
            self._check()
            joined = "\n".join(tail)
            low = joined.lower()
            oom = ("out of memory" in low or "cublas_status_alloc_failed" in low
                   or "not enough memory" in low or "cuda error" in low)
            if oom:
                if batch > 1:
                    batch = max(1, batch // 2)
                    self._log(cfg.name, f"[app] memoria GPU esaurita: riprovo con batch {batch}")
                    self._set(message=f"Memoria GPU insufficiente: riprovo con batch {batch}")
                    continue
                raise RuntimeError("Memoria GPU insufficiente anche con batch 1: chiudi le altre applicazioni "
                                   "che usano la GPU (browser, videogiochi, schede video) e riprova.\n"
                                   + "\n".join(tail[-6:]))
            m = self._MISSING.search(joined)
            if m:
                pkg = m.group(1).split(".")[0]
                if pkg in tried:
                    raise RuntimeError(f"Manca la libreria '{pkg}' e non riesco a installarla.\n{tail[-1] if tail else ''}")
                tried.add(pkg)
                self._set(message=f"Installo la libreria mancante: {pkg}")
                self._log(cfg.name, f"[app] installo {pkg}")
                self._pip(pkg)
                continue
            if code in FINAL_EXIT_CODES or "Training is done" in joined:
                if self._weights_ready(cfg):
                    self._stage("train", 1.0, "Allenamento completato")
                    return
                # RVC termina con codice 0 anche se il processo che allena e' morto: controllo i pesi
                raise RuntimeError("L'allenamento si e' fermato senza produrre il modello.\n"
                                   + "\n".join(tail[-8:]))
            raise RuntimeError("L'allenamento si e' fermato (codice %s). Ultime righe:\n%s" % (code, "\n".join(tail[-8:])))
        raise RuntimeError("Allenamento non riuscito dopo diversi tentativi.")

    def _parse_progress(self, cfg: TrainConfig, line: str):
        epoch = None
        frac = 0.0
        m = self._EPOCH_END.search(line)
        if m:
            epoch = int(m.group(1))
            self._set(epoch=epoch)
            self._stage("train", min(1.0, epoch / max(1, cfg.epochs)), f"Epoca {epoch} di {cfg.epochs}")
            return
        m = self._EPOCH_PROG.search(line)
        if m:
            epoch, frac = int(m.group(1)), int(m.group(2)) / 100.0
            self._set(epoch=max(0, epoch - 1) if frac < 1 else epoch)
            self._stage("train", min(1.0, ((epoch - 1) + frac) / max(1, cfg.epochs)), f"Epoca {epoch} di {cfg.epochs}")

    # ------------------------------------------------- consigli e stime sul dataset
    _AUDIO_EXT = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus")

    def dataset_info(self, name: str) -> dict:
        """Quanto audio c'e' nel dataset e se e' sufficiente per un buon modello."""
        d = self.dataset_dir(name)
        total_s, files = 0.0, 0
        if d.exists():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() in self._AUDIO_EXT:
                    files += 1
                    total_s += self._file_duration(f)
        minutes = total_s / 60.0
        if minutes < 2:
            level, advice = "insufficiente", ("Hai pochissimo audio: servono almeno 10 minuti puliti "
                                             "per un risultato decente.")
        elif minutes < 5:
            level, advice = "scarso", (f"Hai {minutes:.0f} minuti di audio: per un buon risultato "
                                       "servono almeno 10 minuti, meglio 20-30.")
        elif minutes < 10:
            level, advice = "sufficiente", (f"Hai {minutes:.0f} minuti di audio: si puo' iniziare, "
                                            "ma 20 minuti danno una voce molto piu' fedele.")
        elif minutes <= 40:
            level, advice = "buono", f"Hai {minutes:.0f} minuti di audio: ottimo materiale per l'allenamento."
        else:
            level, advice = "ottimo", (f"Hai {minutes:.0f} minuti di audio: hai piu' materiale "
                                       "del necessario, l'allenamento sara' piu' lento.")
        return {"files": files, "seconds": round(total_s, 1), "minutes": round(minutes, 1),
                "level": level, "advice": advice, "recommended_minutes": 20}

    @staticmethod
    def _file_duration(path: Path) -> float:
        try:
            import soundfile as sf
            info = sf.info(str(path))
            if info.samplerate:
                return info.frames / info.samplerate
        except Exception:
            pass
        try:
            import librosa
            return float(librosa.get_duration(path=str(path)))
        except Exception:
            return 0.0

    def estimate(self, name: str, epochs: int) -> dict:
        """Stima del tempo di allenamento in base alla GPU, ai dati e alle epoche."""
        info = self.dataset_info(name)
        minutes = max(0.5, info["minutes"])
        # tarato su una RTX 5050: ~4 s per epoca per ogni minuto di audio
        per_epoch = minutes * 4.0 * (1.0 if self.device == "cuda" else 7.0)
        total = per_epoch * max(1, int(epochs))
        device = self.device or "cpu"
        return {
            "epochs": int(epochs), "minutes": round(minutes, 1), "device": device,
            "per_epoch_s": round(per_epoch), "total_s": round(total),
            "total_h": round(total / 3600, 1),
            "note": ("stima su una GPU di fascia media: il tempo reale dipende dalla scheda"
                     if device == "cuda" else "su CPU l'allenamento e' parecchio piu' lento"),
        }

    def loss_curve(self, name: str) -> list[dict]:
        """Curva della perdita: una coppia (epoca, perdita) per ogni epoca conclusa."""
        out = []
        for line in self.read_log(name, 5000):
            m = self._EPOCH_LOSS.search(line)
            if not m:
                continue
            gen, disc = m.group(2), m.group(3)
            try:
                out.append({"epoch": int(m.group(1)),
                            "gen_loss": float(gen) if gen else None,
                            "disc_loss": float(disc) if disc else None})
            except (TypeError, ValueError):
                continue
        return out

    @staticmethod
    def _default_pip(pkg: str):
        from downloads import _python_exe
        r = subprocess.run([_python_exe(), "-m", "pip", "install", pkg, "--no-warn-script-location"],
                           capture_output=True, text=True, creationflags=0x08000000 if os.name == "nt" else 0)
        if r.returncode != 0:
            raise RuntimeError(f"Installazione di '{pkg}' non riuscita:\n{r.stdout[-400:]}{r.stderr[-400:]}")

    # ----------------------------------------------------- indice + installazione
    def _index_target(self, cfg: TrainConfig) -> Path:
        return self.train_dir / cfg.name / "added.index"

    def _find_weights(self, cfg: TrainConfig) -> Path | None:
        for d in (self.rvc / "assets" / "weights", self.rvc / "weights"):
            p = d / f"{cfg.name}.pth"
            if p.exists():
                return p
            cands = sorted(d.glob(f"{cfg.name}_e*_s*.pth"), key=lambda x: x.stat().st_mtime, reverse=True) if d.exists() else []
            if cands:
                return cands[0]
        return None

    def _install(self, cfg: TrainConfig):
        w = self._find_weights(cfg)
        if not w:
            raise RuntimeError("L'allenamento e' finito ma non trovo il modello (cartella assets/weights).")
        dst = self.models / "rvc" / cfg.install_as
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(w, dst / "model.pth")
        idx = self._index_target(cfg)
        if cfg.build_index and idx.exists():
            shutil.copyfile(idx, dst / "index.index")

    def _write_state(self, cfg: TrainConfig, finished: bool = False):
        try:
            f = self.state_file(cfg.name)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"config": asdict(cfg), "epochs_done": self.state.get("epoch", 0),
                                     "finished": finished, "installed_as": cfg.install_as if finished else None}), encoding="utf-8")
        except OSError:
            pass

    # ========================================================= fasi reali (usano torch & co)
    def _read_audio(self, path: Path):
        import numpy as np
        import soundfile as sf
        try:
            a, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception:
            from pipeline.mix import find_ffmpeg
            ff = find_ffmpeg()
            if not ff:
                raise RuntimeError(f"Non riesco a leggere {path.name} (serve ffmpeg per questo formato).")
            tmp = path.with_suffix(".conv.wav")
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "44100", str(tmp)],
                               capture_output=True, creationflags=0x08000000 if os.name == "nt" else 0)
            if r.returncode != 0:
                raise RuntimeError(f"Non riesco a leggere {path.name}.")
            a, sr = sf.read(str(tmp), dtype="float32")
            tmp.unlink(missing_ok=True)
        if a.ndim == 2:
            a = a.mean(axis=1)
        return np.ascontiguousarray(a, dtype=np.float32), int(sr)

    def _real_prepare(self, cfg, files, exp: Path, progress, cancel) -> int:
        import numpy as np
        from pipeline import dsp
        sr_t = SRS[cfg.sr]
        gt, w16 = exp / "0_gt_wavs", exp / "1_16k_wavs"
        for d in (gt, w16):
            d.mkdir(parents=True, exist_ok=True)
        count = 0
        for i, path in enumerate(files):
            self._check()
            src = Path(path)
            if cfg.isolate_vocals:
                try:
                    import deps
                    deps.patch_pipeline()
                except Exception:  # noqa: BLE001 - la riparazione e' un extra
                    pass
                from pipeline.separate import separate_track
                progress(i / len(files), f"Isolo la voce: {src.name}")
                stems = separate_track(src, f"tr_{cfg.name}_{i}", progress_cb=None, shifts=0, overlap=0.25,
                                       cancel_event=cancel, model="htdemucs", use_cache=True)
                src = Path(stems["vocals"])
            audio, sr = self._read_audio(src)
            audio = dsp.highpass(dsp.resample(audio, sr, sr_t), sr_t, 48)
            for j, seg in enumerate(self._slice(audio, sr_t)):
                peak = float(np.abs(seg).max())
                if peak > 2.5 or peak < 1e-4:
                    continue
                seg = (seg / peak * (0.95 * 0.8)) + (1 - 0.8) * seg
                # vanno scritti come WAV float32 (come fa RVC): se sono PCM_16, scipy li rilegge
                # come interi e lo spettrogramma risulta 32768 volte troppo grande -> allenamento a NaN
                self._write_wav(gt / f"{i}_{j}.wav", sr_t, seg)
                self._write_wav(w16 / f"{i}_{j}.wav", 16000, dsp.resample(seg, sr_t, 16000))
                count += 1
            progress((i + 1) / len(files))
        if count < 3:
            raise RuntimeError("Dall'audio non escono abbastanza pezzi di voce: servono almeno qualche minuto di parlato o canto pulito.")
        return count

    @staticmethod
    def _write_wav(path: Path, sr: int, data):
        """Scrive un WAV float32 (formato atteso dal codice di allenamento RVC)."""
        import numpy as np
        from scipy.io import wavfile
        wavfile.write(str(path), sr, np.asarray(data, dtype=np.float32))
        # RVC riusa lo spettrogramma calcolato prima: se il file e' cambiato, quello vecchio va rimosso
        stale = path.with_suffix(".spec.pt")
        if stale.exists():
            try:
                stale.unlink()
            except OSError:
                pass

    @staticmethod
    def _slice(audio, sr, per=3.7, overlap=0.3, thr_db=-42.0, min_sil=0.4, min_len=0.6):
        """Taglia nei silenzi lunghi, poi in finestre di 3.7 s con 0.3 s di sovrapposizione (come la preparazione di RVC)."""
        import numpy as np
        hop = max(1, int(sr * 0.01))
        n = len(audio) // hop
        if n == 0:
            return []
        rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
        silent = 20 * np.log10(rms) < thr_db
        cuts, i = [0], 0
        while i < n:
            if silent[i]:
                j = i
                while j < n and silent[j]:
                    j += 1
                if (j - i) * 0.01 >= min_sil:
                    cuts.append(((i + j) // 2) * hop)
                i = j
            else:
                i += 1
        cuts.append(len(audio))
        out = []
        for a, b in zip(cuts, cuts[1:]):
            seg = audio[a:b]
            if len(seg) < min_len * sr:
                continue
            tail, k = per + overlap, 0
            while True:
                start = int(sr * (per - overlap) * k)
                k += 1
                if len(seg[start:]) > tail * sr:
                    out.append(seg[start: start + int(per * sr)])
                else:
                    if len(seg[start:]) >= min_len * sr:
                        out.append(seg[start:])
                    break
        return out

    def _real_f0(self, cfg, exp: Path, progress, cancel):
        import numpy as np
        from pipeline.pitch import extract_f0
        src, d1, d2 = exp / "1_16k_wavs", exp / "2a_f0", exp / "2b-f0nsf"
        d1.mkdir(exist_ok=True)
        d2.mkdir(exist_ok=True)
        files = sorted(src.glob("*.wav"))
        for i, p in enumerate(files):
            self._check()
            if (d1 / f"{p.name}.npy").exists() and (d2 / f"{p.name}.npy").exists():
                continue
            a, _ = self._read_audio(p)
            f0 = extract_f0(a, cfg.f0_method, 0, 0)
            np.save(d2 / f"{p.name}.npy", f0.astype(np.float32), allow_pickle=False)
            np.save(d1 / f"{p.name}.npy", f0_to_coarse(f0), allow_pickle=False)
            progress((i + 1) / len(files))

    def _real_features(self, cfg, exp: Path, progress, cancel):
        import numpy as np
        import torch
        from config import DEVICE, IS_HALF
        from pipeline.convert import _hubert_features
        src, dst = exp / "1_16k_wavs", exp / "3_feature768"
        dst.mkdir(exist_ok=True)
        files = sorted(src.glob("*.wav"))
        dtype = torch.half if IS_HALF else torch.float
        for i, p in enumerate(files):
            self._check()
            out = dst / (p.name.split(".")[0] + ".npy")
            if out.exists():
                continue
            a, _ = self._read_audio(p)
            with torch.inference_mode():
                feats = _hubert_features(torch.from_numpy(a)[None].to(DEVICE).to(dtype))
            arr = feats.squeeze(0).float().cpu().numpy()
            if np.isnan(arr).any():
                self._log(cfg.name, f"[attenzione] {p.name} contiene valori non validi: saltato")
                continue
            np.save(out, arr, allow_pickle=False)
            progress((i + 1) / len(files))
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    def _real_index(self, cfg, exp: Path, target: Path, cancel):
        import numpy as np
        import faiss
        feats = [np.load(p) for p in sorted((exp / "3_feature768").glob("*.npy"))]
        if not feats:
            raise RuntimeError("Nessuna caratteristica per costruire l'indice.")
        big = np.concatenate(feats, 0).astype(np.float32)
        rng = np.random.default_rng(1234)
        big = big[rng.permutation(big.shape[0])]
        if big.shape[0] > 200_000:  # come la WebUI: oltre i 200k vettori ne usa un sottoinsieme rappresentativo
            big = big[rng.choice(big.shape[0], 200_000, replace=False)]
        n_ivf = max(1, min(int(16 * np.sqrt(big.shape[0])), big.shape[0] // 39))
        index = faiss.index_factory(768, f"IVF{n_ivf},Flat")
        faiss.extract_index_ivf(index).nprobe = 1
        index.train(big)
        for i in range(0, big.shape[0], 8192):
            self._check()
            index.add(big[i: i + 8192])
        target.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(target))
