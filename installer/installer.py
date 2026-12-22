"""
Installer di BlackBone AI (Windows 10/11) - builder riscritto (5.22).

    Installa BlackBone AI.cmd           (consigliato: trova o scarica Python da solo)
    python installer.py                 finestra grafica
    python installer.py --console       senza finestra (anche con --yes)
    python installer.py --console --dry-run   mostra cosa farebbe, senza installare

Cosa fa, in ordine: copia l'app, crea un ambiente Python isolato (venv),
installa PyTorch nella variante giusta per la tua scheda video, le librerie,
Demucs, ffmpeg e il modello di pitch RMVPE, importa codice RVC e voci dal
vecchio progetto (se lo trova), crea i collegamenti (Desktop e menu Start),
registra la disinstallazione in "App e funzionalita'" e controlla che tutto
funzioni (compresa una prova reale della GPU, con ripiego automatico sulla
versione CPU se CUDA non risponde).

Scelta della variante PyTorch (il punto dove il vecchio installer si rompeva):
il vecchio si fermava a "c'e' una scheda NVIDIA?" e installava sempre
torch 2.6+cu124. Ma le RTX serie 50 (Blackwell, CC 12.0) su cu124 non hanno
kernel e la conversione esplode a runtime; idem per driver vecchi o schede
con compute capability < 7.5. Il nuovo legge nome, versione del driver e
compute capability da nvidia-smi e sceglie:

    CC >= 12.0 (RTX 50xx)  o  driver >= 570   -> torch 2.7.0 + cu128
    driver >= 551 (altre NVIDIA moderne)      -> torch 2.6.0 + cu124
    Pascal/Volta (CC 6.0-7.0, GTX serie 10)   -> torch 2.2.2 + cu118, solo se il driver
                                                 regge CUDA 11.8 (>= 520); altrimenti CPU.
                                                 Su Windows le GTX 10xx arrivano a driver
                                                 ~475, quindi in pratica: CPU, ma l'app
                                                 funziona lo stesso (piu' lenta in GPU).
    tutto il resto                            -> versione CPU (funziona sempre)

Dopo l'installazione fa una prova vera (matmul su GPU): se CUDA non risponde
come previsto e la scelta era automatica, reinstalla da solo la CPU.
Solo libreria standard di Python: nessuna dipendenza per l'installer stesso.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

APP_NAME = "BlackBone AI"
APP_VERSION = "7.11"
REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\BlackBoneAI"
IS_WIN = os.name == "nt"

# varianti torch: (versione torch, versione torchvision, tag indice wheel)
FLAVOR_CUDA128 = ("2.7.0", "0.22.0", "cu128")
FLAVOR_CUDA124 = ("2.6.0", "0.21.0", "cu124")
FLAVOR_LEGACY = ("2.2.2", "0.17.2", "cu118")   # Pascal/Volta (CC 6.x-7.0, es. GTX serie 10)
FLAVOR_CPU = ("2.7.0", "0.22.0", "cpu")
MIN_FREE_GB = 10
PYTHON_FLOOR = (3, 10)   # accettiamo 3.10 - 3.12 gia' presenti; scarichiamo 3.10.11 se manca tutto


def _resolve_here() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def _resolve_payload(here: Path) -> Path:
    for cand in (here / "payload", here.parent / "payload"):
        if cand.exists():
            return cand
    return here / "payload"


HERE = _resolve_here()
PAYLOAD = _resolve_payload(HERE)

FFMPEG_URLS = [
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
]
RMVPE_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"
RVC_RAW = "https://raw.githubusercontent.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/main/infer/lib/infer_pack/"
RVC_FILES = ["attentions.py", "commons.py", "models.py", "modules.py", "transforms.py"]
HUBERT_HF = "lengyue233/content-vec-best"
PYTHON310_URL = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe"
UA = {"User-Agent": "BlackBoneAI-Installer/" + APP_VERSION}


class Cancelled(Exception):
    pass


class Options:
    def __init__(self):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
        self.dest = Path(base) / "BlackBoneAI"
        self.gpu = "auto"                 # auto | cuda | cpu
        self.import_from = None           # cartella del vecchio progetto (voicecover-ai)
        self.desktop = True
        self.startmenu = True
        self.launch = True
        self.dry = False


# --------------------------------------------------------------------------- contesto
class Ctx:
    """Contesto condiviso dai passaggi: log, avanzamento, annullamento, esiti."""

    def __init__(self, opt: Options, log, progress):
        self.opt, self._log, self._progress = opt, log, progress
        self.cancel = threading.Event()
        self.warnings = []
        self.logfile = None
        self.proc = None
        self.constraints = None          # file pip -c (solo variante legacy: blocca torch 2.2.2)
        self.info = {"gpu": "", "torch": "", "cuda_ok": None}

    @property
    def dest(self):
        return self.opt.dest

    @property
    def backend(self):
        return self.dest / "backend"

    @property
    def venv_py(self):
        return self.dest / "venv" / ("Scripts/python.exe" if IS_WIN else "bin/python")

    def log(self, msg=""):
        self._log(msg)
        if self.logfile:
            try:
                self.logfile.write(msg + "\n")
                self.logfile.flush()
            except OSError:
                pass

    def warn(self, msg):
        self.warnings.append(msg)
        self.log("[avviso] " + msg)

    def check(self):
        if self.cancel.is_set():
            raise Cancelled()

    def run(self, cmd, cwd=None, env=None, ok_codes=(0,), quiet=False):
        """Esegue un comando e ne scrive l'output nel log. Ritorna il codice di uscita."""
        self.check()
        self.log("> " + " ".join(str(x) for x in cmd))
        if self.opt.dry:
            return 0
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        e = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                 PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1", PIP_DEFAULT_TIMEOUT="300")
        if env:
            e.update(env)
        self.proc = subprocess.Popen([str(x) for x in cmd], cwd=cwd, env=e,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=flags)
        last = ""
        try:
            for raw in iter(self.proc.stdout.readline, b""):
                if self.cancel.is_set():
                    self.proc.kill()
                    raise Cancelled()
                line = raw.decode("utf-8", errors="replace").rstrip()
                if not line:
                    continue
                last = line
                if quiet and not re.search(r"error|failed|warning", line, re.I):
                    if self.logfile:
                        self.logfile.write(line + "\n")
                    continue
                self.log("  " + line[:300])
            self.proc.wait()
        finally:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
        if self.proc.returncode not in ok_codes:
            self.log(f"  (codice di uscita {self.proc.returncode}: {last[:200]})")
        return self.proc.returncode

    def pip(self, *args, quiet=True):
        extra = ["-c", str(self.constraints)] if self.constraints else []
        return self.run([self.venv_py, "-m", "pip", "install", *extra, *args], quiet=quiet)

    def download(self, url, dest: Path, min_bytes=0, label=""):
        """Scarica con riprese e avanzamento. Ritorna True se il file e' completo."""
        self.check()
        label = label or dest.name
        self.log(f"Scarico {label}...")
        if self.opt.dry:
            self.log(f"  [dry-run] {url} -> {dest}")
            return True
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                    total = int(r.headers.get("Content-Length") or 0)
                    got, t0, shown = 0, time.time(), 0
                    while True:
                        self.check()
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - t0 > 2 and got - shown > 8e6:
                            shown = got
                            self.log(f"  {label}: {got / 1e6:.0f}" + (f" / {total / 1e6:.0f}" if total else "") + " MB")
                if total and got < total:
                    raise OSError("download incompleto")
                if got < min_bytes:
                    raise OSError(f"file troppo piccolo ({got} byte)")
                tmp.replace(dest)
                return True
            except Cancelled:
                tmp.unlink(missing_ok=True)
                raise
            except Exception as exc:  # noqa: BLE001
                self.log(f"  tentativo {attempt}/3 non riuscito: {type(exc).__name__}: {exc}")
                time.sleep(1.5 * attempt)
        return False


# --------------------------------------------------------------------------- GPU: rileva, decidi, verifica
def _nvidia_smi() -> str | None:
    cands = [shutil.which("nvidia-smi")]
    if IS_WIN:
        cands += [r"C:\Windows\System32\nvidia-smi.exe",
                  r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def detect_gpu() -> dict:
    """Scheda NVIDIA (nome, driver, compute capability) via nvidia-smi. Mai eccezioni."""
    info = {"nvidia": False, "name": "", "driver": 0.0, "cc": 0.0}
    exe = _nvidia_smi()
    if not exe:
        return info
    try:
        r = subprocess.run([exe, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        if r.returncode != 0 or not lines:
            return info
        parts = [p.strip() for p in lines[0].split(",")]
        if len(parts) < 1 or not parts[0]:
            return info
        info["nvidia"] = True
        info["name"] = parts[0]
        m = re.match(r"(\d+)(?:\.(\d+))?", parts[1]) if len(parts) > 1 else None
        if m:
            info["driver"] = float(m.group(1) + "." + (m.group(2) or "0"))
        if len(parts) > 2:
            try:
                info["cc"] = float(parts[2])
            except ValueError:
                pass
    except Exception:  # noqa: BLE001
        pass
    return info


def decide_flavor(gpu_mode: str, gpu: dict) -> tuple[tuple, str]:
    """Quale torch installare. Ritorna (flavor, motivo leggibile)."""
    name = gpu.get("name") or "scheda NVIDIA"
    cc = float(gpu.get("cc") or 0)
    drv = float(gpu.get("driver") or 0)
    if gpu_mode == "cpu":
        return FLAVOR_CPU, "versione CPU (scelta tua)"
    if gpu_mode == "cuda":
        if cc and 6.0 <= cc < 7.5:
            return FLAVOR_LEGACY, f"CUDA forzato su {name} (scheda legacy Pascal/Volta: torch +cu118)"
        if cc >= 12.0 or drv >= 570:
            return FLAVOR_CUDA128, f"CUDA forzato su {name}"
        return FLAVOR_CUDA124, f"CUDA forzato su {name}"
    # auto
    if not gpu.get("nvidia"):
        return FLAVOR_CPU, "nessuna scheda NVIDIA trovata: versione CPU"
    if cc and cc < 6.0:
        return FLAVOR_CPU, (f"{name} (compute capability {cc:g}) e' troppo vecchia per le build CUDA "
                            "utilizzabili: versione CPU (l'app funziona, conversione piu' lenta).")
    if cc and 6.0 <= cc < 7.5:
        if drv >= 520:
            return FLAVOR_LEGACY, (f"{name} e' una scheda legacy (Pascal/Volta, CC {cc:g}): provo "
                                   "torch +cu118 e verifico la GPU; se non risponde ripiego sulla CPU.")
        return FLAVOR_CPU, (f"{name} e' una scheda legacy tipo GTX serie 10 (CC {cc:g}) e il driver "
                            f"({drv:g}) e' sotto 520, il minimo per CUDA 11.8: installo la CPU, "
                            "l'app funziona lo stesso (conversione piu' lenta). Su Windows i driver "
                            "delle GTX 10xx si fermano a ~475: e' normale, non e' un errore.")
    if drv >= 570:
        return FLAVOR_CUDA128, f"{name} (driver {drv:g}) -> torch +cu128 (RTX 50xx compresa)"
    if cc >= 12.0:
        return FLAVOR_CPU, (f"{name} e' una scheda Blackwell ma il driver ({drv:g}) e' troppo vecchio "
                            "per CUDA 12.8: installo la CPU. Aggiorna i driver NVIDIA e rilancia "
                            "'Ripara o aggiorna' per attivare la GPU.")
    if drv >= 551:
        return FLAVOR_CUDA124, f"{name} (driver {drv:g}) -> torch +cu124"
    return FLAVOR_CPU, (f"{name} ha il driver {drv:g}, troppo vecchio per le build CUDA "
                        "(servono >= 551): installo la CPU. Aggiorna i driver NVIDIA e rilancia "
                        "'Ripara o aggiorna' per attivare la GPU.")


def _torch_probe(venv_py: Path) -> dict | None:
    """{v, cuda, name, kernel} dal venv, o None se torch non parte nemmeno."""
    code = (
        "import json,torch\n"
        "o={'v':torch.__version__,'cuda':bool(torch.cuda.is_available()),'name':'','kernel':False}\n"
        "if o['cuda']:\n"
        " o['name']=torch.cuda.get_device_name(0)\n"
        " try:\n"
        "  a=torch.randn(64,64,device='cuda'); float((a@a).sum().item()); o['kernel']=True\n"
        " except Exception as e:\n"
        "  o['kernel']=str(e)[:160]\n"
        "print(json.dumps(o))"
    )
    try:
        r = subprocess.run([str(venv_py), "-c", code], capture_output=True, text=True, timeout=180,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:  # noqa: BLE001
        return None
    for line in reversed((r.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def _flavor_matches(probe: dict | None, flavor: tuple) -> bool:
    if not probe:
        return False
    tv, _vv, tag = flavor
    v = str(probe.get("v") or "")
    if not v.startswith(tv):
        return False
    if tag == "cpu":
        return "+cpu" in v
    return tag in v


# --------------------------------------------------------------------------- vecchio progetto
def old_project_ok(p: Path) -> bool:
    return (p / "backend" / "pipeline" / "infer_module" / "models.py").exists()


def find_old_project():
    home = Path.home()
    cands = []
    for parent in (home / "Downloads", home / "Desktop", home / "Documents", home):
        cands.append(parent / "voicecover-ai")
        try:
            cands += [d for d in parent.iterdir() if d.is_dir() and "voicecover" in d.name.lower()]
        except OSError:
            pass
    for c in cands:
        if c.exists() and old_project_ok(c):
            return c
    return None


def copytree(src: Path, dst: Path, skip=("__pycache__", ".git", "*.bak", "*.pyc", "*.log")):
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*skip))


# --------------------------------------------------------------------------- passaggi
_PAYLOAD_FILES = ("requirements-core.txt", "requirements.txt", "installer.py",
                  "install_env.ps1", "uninstall.ps1", "blackbone.ico")


def step_copy(c: Ctx):
    if not PAYLOAD.exists():
        raise RuntimeError(f"Non trovo la cartella 'payload' accanto all'installer ({PAYLOAD}).")
    c.log(f"Copio l'app in {c.dest}")
    if c.opt.dry:
        return
    c.dest.mkdir(parents=True, exist_ok=True)
    c.logfile = open(c.dest / "install.log", "a", encoding="utf-8")
    c.logfile.write(f"\n===== installazione {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    # non tocca mai models/ e storage/ dell'utente: nel payload non ci sono
    for part in ("backend", "frontend", "assets"):
        copytree(PAYLOAD / part, c.dest / part)
    inst = c.dest / "installer"
    inst.mkdir(exist_ok=True)
    for name in _PAYLOAD_FILES:  # solo file noti: mai dll o residui di build
        src = HERE / name
        if src.is_file():
            shutil.copy2(src, inst / name)
    if (HERE / "requirements-core.txt").exists():
        shutil.copy2(HERE / "requirements-core.txt", c.dest / "requirements-core.txt")
    if (HERE.parent / "Installa BlackBone AI.cmd").exists():
        shutil.copy2(HERE.parent / "Installa BlackBone AI.cmd", c.dest / "Ripara o aggiorna.cmd")
    for d in ("models", "storage"):
        (c.backend / d).mkdir(exist_ok=True)


def _probe_python(exe: str, prefix=()) -> Path | None:
    """Se exe e' un Python accettabile (3.10-3.12), ritorna il percorso vero."""
    try:
        r = subprocess.run(
            [exe, *prefix, "-c", "import sys,json;print(json.dumps([sys.executable,list(sys.version_info[:3])]))"],
            capture_output=True, text=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            return None
        for line in reversed((r.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("["):
                real_exe, ver = json.loads(line)
                if len(ver) >= 2 and ver[0] == 3 and 10 <= ver[1] <= 12 and Path(real_exe).exists():
                    return Path(real_exe)
    except Exception:  # noqa: BLE001
        return None
    return None


def _find_python():
    candidates: list[tuple[str, tuple]] = []
    if IS_WIN:
        for v in ("-3.10", "-3.11", "-3.12"):
            candidates.append(("py", (v,)))
        for name in ("python3.12", "python3.11", "python3.10", "python311", "python310", "python"):
            found = shutil.which(name)
            if found:
                candidates.append((found, ()))
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        prog = os.environ.get("ProgramFiles") or r"C:\Program Files"
        for base in (Path(local) / "Programs" / "Python" / "Python310" / "python.exe",
                     Path(local) / "Programs" / "Python" / "Python311" / "python.exe",
                     Path(local) / "Programs" / "Python" / "Python312" / "python.exe",
                     Path(prog) / "Python310" / "python.exe",
                     Path(prog) / "Python311" / "python.exe",
                     Path(r"C:\Python310\python.exe")):
            if base.exists():
                candidates.append((str(base), ()))
        try:
            import winreg
            for root_key in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for ver in ("3.10", "3.11", "3.12"):
                    for sub in (rf"Software\Python\PythonCore\{ver}\InstallPath",
                                rf"Software\WOW6432Node\Python\PythonCore\{ver}\InstallPath"):
                        try:
                            with winreg.OpenKey(root_key, sub) as k:
                                for val_name in ("ExecutablePath", ""):
                                    try:
                                        val, _ = winreg.QueryValueEx(k, val_name)
                                    except OSError:
                                        continue
                                    p = Path(val)
                                    if p.is_dir():
                                        p = p / "python.exe"
                                    if p.exists():
                                        candidates.append((str(p), ()))
                        except OSError:
                            pass
        except Exception:  # noqa: BLE001
            pass
    else:
        for name in ("python3.12", "python3.11", "python3.10", "python3", "python"):
            found = shutil.which(name)
            if found:
                candidates.append((found, ()))
    for exe, prefix in candidates:
        real = _probe_python(exe, prefix)
        if real:
            return real
    return None


def _install_python310(c: Ctx):
    if not IS_WIN:
        return None
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    target_dir = Path(local) / "Programs" / "Python" / "Python310"
    installer_exe = Path(tempfile.gettempdir()) / "python-3.10.11-amd64.exe"
    c.log("Python 3.10-3.12 non trovato: scarico Python 3.10.11...")
    if not c.download(PYTHON310_URL, installer_exe, min_bytes=15_000_000, label="Python 3.10.11"):
        return None
    try:
        rc = c.run([installer_exe, "/quiet", "InstallAllUsers=0", "PrependPath=0",
                    "Include_launcher=1", "Include_pip=1", "Include_tcltk=1",
                    "Include_test=0", "Include_doc=0", f"TargetDir={target_dir}"],
                   ok_codes=(0, 3010))
        if rc not in (0, 3010):
            c.warn(f"Installazione di Python terminata con codice {rc}.")
    finally:
        installer_exe.unlink(missing_ok=True)
    found = _find_python()
    if found:
        return found
    cand = target_dir / "python.exe"
    return cand if cand.exists() else None


def _venv_ok(c: Ctx) -> bool:
    """Il venv esistente e' della versione giusta e pip risponde?"""
    if not c.venv_py.exists():
        return False
    try:
        r = subprocess.run([str(c.venv_py), "-c",
                            "import sys;print(list(sys.version_info[:2]));import pip;print('pip-ok')"],
                           capture_output=True, text=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        out = r.stdout or ""
        m = re.search(r"\[(\d+),\s*(\d+)\]", out)
        return r.returncode == 0 and "pip-ok" in out and m is not None and 10 <= int(m.group(2)) <= 12
    except Exception:  # noqa: BLE001
        return False


def step_venv(c: Ctx):
    if not c.opt.dry and _venv_ok(c):
        c.log("Ambiente Python gia' presente e valido: lo riuso (aggiorno pip).")
        c.run([c.venv_py, "-m", "pip", "install", "--upgrade", "pip", "setuptools<81", "wheel"], quiet=True)
        return
    if c.venv_py.exists() and not c.opt.dry:
        c.log("Ambiente Python esistente non valido/incompleto: lo ricreo da zero.")
        shutil.rmtree(c.dest / "venv", ignore_errors=True)
    py = _find_python()
    if not py:
        if c.opt.dry:
            c.log("  [dry-run] Python 3.10-3.12 non trovato: scaricherei e installerei Python 3.10.11")
            local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            py = Path(local) / "Programs" / "Python" / "Python310" / "python.exe"
        else:
            py = _install_python310(c)
            if not py:
                raise RuntimeError("Impossibile trovare o installare Python 3.10-3.12 per creare l'ambiente venv.")
    c.log(f"Creo l'ambiente Python isolato (venv) con {py}...")
    if c.run([py, "-m", "venv", c.dest / "venv"]) != 0:
        if not c.opt.dry:
            shutil.rmtree(c.dest / "venv", ignore_errors=True)
            if c.run([py, "-m", "venv", "--without-pip", c.dest / "venv"]) != 0 or not c.venv_py.exists():
                raise RuntimeError("Non riesco a creare l'ambiente Python (venv).")
            if c.run([c.venv_py, "-m", "ensurepip", "--upgrade"], quiet=True) != 0:
                raise RuntimeError("Non riesco a inizializzare pip nell'ambiente Python (venv).")
        else:
            raise RuntimeError("Non riesco a creare l'ambiente Python (venv).")
    if not c.opt.dry and not c.venv_py.exists():
        raise RuntimeError("Ambiente venv non creato correttamente.")
    c.run([c.venv_py, "-m", "pip", "install", "--upgrade", "pip", "setuptools<81", "wheel"], quiet=True)


def _install_torch_flavor(c: Ctx, flavor: tuple) -> bool:
    tv, vv, tag = flavor
    index = f"https://download.pytorch.org/whl/{tag}"
    pkgs = (f"torch=={tv}", f"torchaudio=={tv}", f"torchvision=={vv}")
    return c.pip(*pkgs, "--index-url", index) == 0


def _set_legacy_constraints(c: Ctx, flavor: tuple):
    """Con la variante legacy blocca torch 2.2.2: senza, pip (requirements/Demucs)
    se lo ritrovasse piu' vecchio di quanto vuole transformers lo sostituirebbe
    con una build moderna senza kernel Pascal, e la GPU tornerebbe rotta."""
    if flavor != FLAVOR_LEGACY:
        c.constraints = None
        return
    p = c.dest / "pip-constraints.txt"
    p.write_text(f"torch=={flavor[0]}+{flavor[2]}\ntorchaudio=={flavor[0]}+{flavor[2]}\n"
                 f"torchvision=={flavor[1]}+{flavor[2]}\n", encoding="utf-8")
    c.constraints = p
    c.log("Versioni PyTorch legacy bloccate per i passaggi successivi (file pip-constraints.txt).")


def step_torch(c: Ctx):
    gpu = detect_gpu()
    flavor, reason = decide_flavor(c.opt.gpu, gpu)
    tag = flavor[2]
    is_cuda = tag != "cpu"
    if gpu.get("nvidia"):
        c.log(f"Scheda video: {gpu['name']} (driver {gpu['driver']:g}, compute capability {gpu['cc']:g}).")
    else:
        c.log("Scheda video NVIDIA non rilevata.")
    c.log(f"PyTorch scelto: {flavor[0]}+{tag} - {reason}.")
    c.info["gpu"] = reason

    if c.opt.dry:
        c.pip(f"torch=={flavor[0]}", "--index-url", f"https://download.pytorch.org/whl/{tag}")
        return

    probe = _torch_probe(c.venv_py)
    if probe and _flavor_matches(probe, flavor):
        if is_cuda and not (probe.get("cuda") and probe.get("kernel") is True):
            c.warn(f"PyTorch {probe.get('v')} c'e' gia' ma la GPU non risponde "
                   f"(cuda={probe.get('cuda')}, kernel={probe.get('kernel')!r}): reinstallo pulito.")
        else:
            c.log(f"PyTorch {probe.get('v')} gia' installato e funzionante"
                  + (f" su {probe.get('name')}" if probe.get("name") else "") + ".")
            _set_legacy_constraints(c, flavor)
            c.info.update(torch=str(probe.get("v")), cuda_ok=True if is_cuda else None)
            return
    if probe and str(probe.get("v") or ""):
        c.log(f"Disinstallo la variante PyTorch attuale ({probe.get('v')}) per sostituirla con quella giusta...")
        c.run([c.venv_py, "-m", "pip", "uninstall", "-y", "torch", "torchaudio", "torchvision"], quiet=True)

    if not _install_torch_flavor(c, flavor):
        if is_cuda:
            c.warn("PyTorch CUDA non installato: ripiego sulla versione CPU (piu' lenta ma funzionante).")
            flavor = FLAVOR_CPU
            if not _install_torch_flavor(c, flavor):
                raise RuntimeError("Installazione di PyTorch non riuscita (controlla connessione e spazio su disco).")
        else:
            raise RuntimeError("Installazione di PyTorch non riuscita (controlla connessione e spazio su disco).")

    # prova vera: import + (se CUDA) un calcolo sulla GPU. E' qui che il vecchio
    # installer scopriva troppo tardi le schede non supportate (kernel mancante).
    probe = _torch_probe(c.venv_py)
    if not probe:
        raise RuntimeError("PyTorch installato ma non si avvia: controlla install.log e rilancia 'Ripara o aggiorna'.")
    c.info["torch"] = str(probe.get("v") or "")
    if flavor[2] != "cpu":
        if probe.get("cuda") and probe.get("kernel") is True:
            c.log(f"GPU verificata: {probe.get('name')} ({probe.get('v')}).")
            _set_legacy_constraints(c, flavor)
            c.info["cuda_ok"] = True
            return
        detail = probe.get("kernel") if isinstance(probe.get("kernel"), str) else "CUDA non disponibile"
        if c.opt.gpu == "cuda":
            raise RuntimeError(f"Hai forzato CUDA ma la GPU non risponde ({detail}). "
                               "Aggiorna i driver NVIDIA oppure rilancia con --gpu cpu.")
        c.warn(f"La GPU non risponde come previsto ({detail}): reinstallo la versione CPU, "
               "che funziona sempre. Potrai riprovare la GPU aggiornando i driver.")
        c.run([c.venv_py, "-m", "pip", "uninstall", "-y", "torch", "torchaudio", "torchvision"], quiet=True)
        _set_legacy_constraints(c, FLAVOR_CPU)
        if not _install_torch_flavor(c, FLAVOR_CPU):
            raise RuntimeError("Anche la versione CPU di PyTorch non si e' installata: controlla install.log.")
        probe = _torch_probe(c.venv_py)
        c.info.update(torch=str((probe or {}).get("v") or ""), cuda_ok=False, gpu="CPU (ripiego automatico)")
        c.log("PyTorch CPU installato e verificato.")
    else:
        c.log(f"PyTorch {probe.get('v')} installato e verificato.")
        c.info["cuda_ok"] = None


def step_packages(c: Ctx):
    req = None
    for cand in (HERE / "requirements-core.txt",
                 PAYLOAD / "requirements-core.txt",
                 c.dest / "installer" / "requirements-core.txt",
                 c.dest / "requirements-core.txt"):
        if cand.exists():
            req = cand
            break
    if req is None:
        raise RuntimeError("Non trovo requirements-core.txt né in _MEIPASS né nella cartella di installazione.")
    c.log("Installo le librerie dell'app (qualche minuto)...")
    if c.pip("-r", req) == 0:
        _smoke_libs(c)
        return
    c.log("Qualcosa non e' andato: riprovo una libreria alla volta.")
    failed = []
    for line in req.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line and c.pip(line) != 0:
            failed.append(line)
    must = ("fastapi", "uvicorn", "python-multipart", "soundfile", "numpy", "scipy", "pyloudnorm", "librosa")
    bad = [f for f in failed if f.lower().startswith(must)]
    if bad:
        raise RuntimeError("Non sono riuscito a installare: " + ", ".join(bad))
    for f in failed:
        c.warn(f"libreria opzionale non installata: {f}")
    _smoke_libs(c)


def _smoke_libs(c: Ctx):
    if c.opt.dry:
        return
    r = subprocess.run([str(c.venv_py), "-c",
                        "import fastapi, uvicorn, soundfile, librosa, numpy, scipy; print('libs ok')"],
                       capture_output=True, text=True, timeout=180,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode == 0:
        c.log("Librerie verificate.")
    else:
        c.warn("Una libreria fondamentale non si avvia (vedi install.log): rilancia 'Ripara o aggiorna'.")


def step_demucs(c: Ctx):
    c.log("Installo Demucs (separazione voce/strumentale)...")
    # --no-deps: evita 'diffq', che su Windows richiede un compilatore C++
    if c.pip("demucs==4.0.1", "--no-deps") != 0:
        raise RuntimeError("Installazione di Demucs non riuscita.")
    c.pip("--only-binary=:all:", "diffq")  # facoltativo: se non c'e' il pacchetto pronto, si prosegue
    c.pip("--only-binary=:all:", "torchcrepe==0.0.23", "--no-deps")   # pitch alternativo, facoltativo


def step_ffmpeg(c: Ctx):
    bin_dir = c.dest / "tools" / "ffmpeg" / "bin"
    if (bin_dir / "ffmpeg.exe").exists():
        c.log("ffmpeg gia' presente.")
        return
    tmp = Path(tempfile.gettempdir()) / "blackbone_ffmpeg.zip"
    for url in FFMPEG_URLS:
        if c.download(url, tmp, min_bytes=20_000_000, label="ffmpeg"):
            break
    else:
        c.warn("ffmpeg non scaricato: l'export MP3 sara' disattivato (WAV e FLAC funzionano). Puoi rilanciare "
               "'Ripara o aggiorna' quando sei online.")
        return
    if c.opt.dry:
        return
    bin_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp) as z:
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1].lower()
            if base in ("ffmpeg.exe", "ffprobe.exe") and "/bin/" in name:
                with z.open(name) as src, open(bin_dir / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    tmp.unlink(missing_ok=True)
    if not (bin_dir / "ffmpeg.exe").exists():
        c.warn("ffmpeg: archivio inatteso, export MP3 non disponibile.")


def step_import_old(c: Ctx):
    """Codice RVC (infer_module), voci e modelli dal vecchio progetto; altrimenti codice RVC da GitHub."""
    infer = c.backend / "pipeline" / "infer_module"
    old = c.opt.import_from
    if old and not c.opt.dry:
        old = Path(old)
        if not old_project_ok(old):
            c.warn(f"{old} non sembra il vecchio progetto (manca backend/pipeline/infer_module): lo ignoro.")
            old = None
    if old:
        c.log(f"Importo dal vecchio progetto: {old}")
        if not c.opt.dry:
            copytree(old / "backend" / "pipeline" / "infer_module", infer)
            om = old / "backend" / "models"
            for f in ("hubert_base.pt", "rmvpe.pt"):
                if (om / f).exists() and not (c.backend / "models" / f).exists():
                    shutil.copy2(om / f, c.backend / "models" / f)
            if (om / "rvc").exists():
                n = 0
                for d in (om / "rvc").iterdir():
                    if d.is_dir() and (d / "model.pth").exists() and not (c.backend / "models" / "rvc" / d.name).exists():
                        copytree(d, c.backend / "models" / "rvc" / d.name)
                        n += 1
                c.log(f"  voci importate: {n}")
            sv = om / "seed-vc"
            if sv.exists() and not (c.backend / "seed-vc").exists():
                c.log("  copio Seed-VC...")
                copytree(sv, c.backend / "seed-vc")
    if (infer / "models.py").exists() or c.opt.dry and old:
        return
    c.log("Scarico il codice RVC da GitHub (infer_module)...")
    ok = True
    for f in RVC_FILES:
        ok = c.download(RVC_RAW + f, infer / f, min_bytes=500, label=f) and ok
    if ok and not c.opt.dry:
        (infer / "__init__.py").write_text("", encoding="utf-8")
        c.run([c.venv_py, c.backend / "fix_imports.py"], cwd=c.backend)
    elif not ok:
        c.warn("Non sono riuscito a ottenere infer_module: la conversione vocale non partira' finche' non lo "
               "copi in backend\\pipeline\\infer_module (dal vecchio progetto).")


def step_models(c: Ctx):
    rm = c.backend / "models" / "rmvpe.pt"
    if rm.exists():
        c.log("rmvpe.pt gia' presente.")
    elif not c.download(RMVPE_URL, rm, min_bytes=50_000_000, label="rmvpe.pt (modello di pitch)"):
        c.warn("rmvpe.pt non scaricato: copialo in backend\\models (serve per ogni conversione).")
    # encoder vocale (content-vec) di transformers: 380 MB, meglio averlo subito che al primo avvio
    c.log("Preparo l'encoder vocale (content-vec)...")
    code = ("from transformers import HubertModel; HubertModel.from_pretrained(%r); print('encoder ok')" % HUBERT_HF)
    if c.run([c.venv_py, "-c", code], env={"HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}, quiet=True) != 0:
        c.warn("Encoder vocale non scaricato ora: verra' scaricato al primo avvio (serve internet).")


def _ps(c: Ctx, script: str):
    f = Path(tempfile.gettempdir()) / "blackbone_setup.ps1"
    f.write_text("\ufeff" + script, encoding="utf-8")
    try:
        return c.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", f], quiet=True)
    finally:
        f.unlink(missing_ok=True)


def step_shortcuts(c: Ctx):
    if not IS_WIN:
        c.log("Collegamenti: solo su Windows.")
        return
    pyw = c.dest / "venv" / "Scripts" / "pythonw.exe"
    icon = c.dest / "assets" / "blackbone.ico"
    places = []
    if c.opt.desktop:
        places.append("[Environment]::GetFolderPath('Desktop')")
    if c.opt.startmenu:
        places.append("[Environment]::GetFolderPath('Programs')")
    if c.opt.dry or not places:
        c.log("Creo i collegamenti (Desktop / menu Start) e i file 'Avvia BlackBone AI.cmd'.")
        return
    q = lambda p: str(p).replace("'", "''")
    lines = ["$ErrorActionPreference='Stop'", "$s=New-Object -ComObject WScript.Shell"]
    for place in places:
        lines += [f"$d=Join-Path ({place}) 'BlackBone AI.lnk'", "$l=$s.CreateShortcut($d)",
                  f"$l.TargetPath='{q(pyw)}'", f"$l.Arguments='app.py'", f"$l.WorkingDirectory='{q(c.backend)}'",
                  f"$l.IconLocation='{q(icon)},0'", "$l.Description='BlackBone AI - cover vocali con IA'", "$l.Save()"]
    if _ps(c, "\n".join(lines)) != 0:
        c.warn("Non sono riuscito a creare i collegamenti: avvia l'app con 'Avvia BlackBone AI.cmd' nella cartella.")
    (c.dest / "Avvia BlackBone AI.cmd").write_text(
        '@echo off\r\ncd /d "%~dp0backend"\r\nstart "" "%~dp0venv\\Scripts\\pythonw.exe" app.py\r\n', encoding="utf-8")
    (c.dest / "Avvia con diagnostica.cmd").write_text(
        '@echo off\r\ncd /d "%~dp0backend"\r\n"%~dp0venv\\Scripts\\python.exe" app.py\r\npause\r\n', encoding="utf-8")


UNINSTALL_CMD = r'''@echo off
chcp 65001 >nul
setlocal
set "APP=%~dp0"
if "%APP:~-1%"=="\" set "APP=%APP:~0,-1%"
echo.
echo  Disinstallazione di BlackBone AI
echo  ---------------------------------
choice /C SN /M "Vuoi davvero rimuovere BlackBone AI"
if errorlevel 2 exit /b
set "KEEP="
choice /C SN /M "Vuoi conservare le tue voci e le cover create (le copio in Documenti\BlackBoneAI-dati)"
if errorlevel 2 goto go
set "KEEP=%USERPROFILE%\Documents\BlackBoneAI-dati"
mkdir "%KEEP%" 2>nul
if exist "%APP%\backend\models\rvc" xcopy "%APP%\backend\models\rvc" "%KEEP%\voci\" /E /I /Y /Q >nul
if exist "%APP%\backend\storage\output" xcopy "%APP%\backend\storage\output" "%KEEP%\cover\" /E /I /Y /Q >nul
echo  Dati salvati in %KEEP%
:go
powershell -NoProfile -Command "foreach($f in 'Desktop','Programs'){ Remove-Item (Join-Path ([Environment]::GetFolderPath($f)) 'BlackBone AI.lnk') -ErrorAction SilentlyContinue }"
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\BlackBoneAI" /f >nul 2>&1
echo  Rimuovo i file...
start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & rmdir /s /q "%APP%""
exit /b
'''


def step_register(c: Ctx):
    if c.opt.dry:
        c.log("Registro la disinstallazione in 'App e funzionalita''.")
        return
    (c.dest / "Disinstalla BlackBone AI.cmd").write_text(UNINSTALL_CMD.replace("\n", "\r\n"), encoding="utf-8")
    if not IS_WIN:
        return
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, REG_KEY) as k:
        def sv(n, v):
            winreg.SetValueEx(k, n, 0, winreg.REG_SZ, v)
        sv("DisplayName", APP_NAME)
        sv("DisplayVersion", APP_VERSION)
        sv("Publisher", "BlackBone")
        sv("InstallLocation", str(c.dest))
        sv("DisplayIcon", str(c.dest / "assets" / "blackbone.ico"))
        sv("UninstallString", f'"{c.dest / "Disinstalla BlackBone AI.cmd"}"')
        winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(k, "NoRepair", 0, winreg.REG_DWORD, 1)
        try:
            size = sum(f.stat().st_size for f in (c.dest / "backend").rglob("*") if f.is_file()) // 1024
            winreg.SetValueEx(k, "EstimatedSize", 0, winreg.REG_DWORD, int(size))
        except OSError:
            pass


def step_selfcheck(c: Ctx):
    c.log("Controllo finale...")
    if c.opt.dry:
        return
    rc = c.run([c.venv_py, "selfcheck.py"], cwd=c.backend)
    c.selfcheck_ok = rc == 0
    if rc != 0:
        c.warn("Il controllo finale segnala problemi (vedi le righe [ERR] sopra e install.log).")


STEPS = [
    ("Copia dei file", step_copy, 3),
    ("Ambiente Python", step_venv, 4),
    ("PyTorch (scheda video)", step_torch, 30),
    ("Librerie", step_packages, 22),
    ("Demucs", step_demucs, 6),
    ("ffmpeg", step_ffmpeg, 8),
    ("Codice RVC e voci", step_import_old, 5),
    ("Modelli di base", step_models, 12),
    ("Collegamenti", step_shortcuts, 2),
    ("Disinstallazione", step_register, 2),
    ("Controllo finale", step_selfcheck, 6),
]


def run_install(opt: Options, log, progress, cancel_event=None):
    """Esegue tutti i passaggi. Ritorna (ok, warnings, ctx)."""
    c = Ctx(opt, log, progress)
    c.selfcheck_ok = True
    if cancel_event is not None:
        c.cancel = cancel_event
    total = sum(w for _, _, w in STEPS)
    done = 0
    try:
        if IS_WIN and not opt.dry:
            free = shutil.disk_usage(opt.dest.anchor or ".").free / 1e9
            if free < MIN_FREE_GB:
                raise RuntimeError(f"Spazio libero insufficiente: {free:.1f} GB, ne servono almeno {MIN_FREE_GB}.")
        for title, fn, w in STEPS:
            c.check()
            progress(done / total, title)
            c.log(f"\n=== {title} ===")
            fn(c)
            done += w
        progress(1.0, "Fatto")
        return True, c.warnings, c
    except Cancelled:
        c.log("\nInstallazione annullata.")
        return False, c.warnings + ["Installazione annullata."], c
    except Exception as e:  # noqa: BLE001
        c.log(f"\nERRORE: {e}")
        return False, c.warnings + [str(e)], c
    finally:
        if c.logfile:
            c.logfile.close()


def summary_lines(c: Ctx) -> list[str]:
    lines = []
    if c.info.get("torch"):
        lines.append(f"PyTorch: {c.info['torch']}")
    if c.info.get("gpu"):
        lines.append(f"Scheda video: {c.info['gpu']}")
    if c.info.get("cuda_ok") is True:
        lines.append("GPU: attiva e verificata")
    elif c.info.get("cuda_ok") is False:
        lines.append("GPU: non attiva (versione CPU installata, funziona ma e' piu' lenta)")
    return lines


def launch_app(dest: Path):
    if not IS_WIN:
        return
    pyw = dest / "venv" / "Scripts" / "pythonw.exe"
    subprocess.Popen([str(pyw), "app.py"], cwd=str(dest / "backend"), creationflags=0x00000008)  # DETACHED_PROCESS


# --------------------------------------------------------------------------- console
def console_main(opt: Options, assume_yes: bool):
    print(f"\n  {APP_NAME} {APP_VERSION} - installazione\n  Cartella: {opt.dest}")
    if opt.import_from is None:
        opt.import_from = find_old_project()
    if opt.import_from:
        print(f"  Importo da: {opt.import_from}")
    gpu = detect_gpu()
    flavor, reason = decide_flavor(opt.gpu, gpu)
    if gpu.get("nvidia"):
        print(f"  Scheda video: {gpu['name']} (driver {gpu['driver']:g}, compute capability {gpu['cc']:g})")
    print(f"  PyTorch previsto: {flavor[0]}+{flavor[2]} - {reason}")
    if not assume_yes and not opt.dry:
        try:
            ans = input("\n  Continuo? [s/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("s", "si", "y", "yes"):
            print("  Annullato.")
            return 1
    ok, warns, c = run_install(opt, print, lambda f, t: print(f"[{f:.0%}] {t}"))
    for ln in summary_lines(c):
        print("  " + ln)
    if warns:
        print("\n  Avvisi:")
        for w in warns:
            print("   - " + w)
    print("\n  Installazione completata." if ok else "\n  Installazione NON completata (vedi sopra).")
    if ok and opt.launch and not opt.dry:
        launch_app(opt.dest)
    return 0 if ok else 1


# --------------------------------------------------------------------------- finestra grafica
def gui_main(opt: Options):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title(f"Installazione di {APP_NAME} {APP_VERSION}")
    root.geometry("780x560")
    root.minsize(640, 440)

    main = ttk.Frame(root, padding=14)
    main.pack(fill="both", expand=True)
    main.columnconfigure(1, weight=1)

    ttk.Label(main, text=APP_NAME, font=("Segoe UI", 16, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(main, text=f"Versione {APP_VERSION} - serve internet e circa 10 GB liberi.",
              foreground="#666666").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 10))

    ttk.Label(main, text="Cartella:").grid(row=2, column=0, sticky="w")
    dest_v = tk.StringVar(value=str(opt.dest))
    ttk.Entry(main, textvariable=dest_v).grid(row=2, column=1, sticky="ew", padx=6)
    ttk.Button(main, text="Sfoglia…", command=lambda: (
        dest_v.set(filedialog.askdirectory(initialdir=str(Path(dest_v.get()).parent), mustexist=False) or dest_v.get())))\
        .grid(row=2, column=2, sticky="e")

    ttk.Label(main, text="Scheda video:").grid(row=3, column=0, sticky="w", pady=(6, 0))
    gpu_v = tk.StringVar(value="auto")
    combo = ttk.Combobox(main, textvariable=gpu_v, width=22, state="readonly",
                         values=["auto", "cuda", "cpu"])
    combo.grid(row=3, column=1, sticky="w", padx=6, pady=(6, 0))
    gpu = detect_gpu()
    gpu_txt = (f"Rilevata: {gpu['name']} (driver {gpu['driver']:g}). "
               f"Con 'auto' scelgo io la variante giusta e la verifico; "
               f"previsto ora: {decide_flavor('auto', gpu)[0][0]}+{decide_flavor('auto', gpu)[0][2]}."
               if gpu.get("nvidia") else "Nessuna scheda NVIDIA rilevata: verra' installata la versione CPU.")
    ttk.Label(main, text=gpu_txt, foreground="#666666", wraplength=560).grid(
        row=4, column=0, columnspan=3, sticky="w", pady=(0, 6))

    ttk.Label(main, text="Vecchio progetto:").grid(row=5, column=0, sticky="w")
    found_old = find_old_project()
    old_v = tk.StringVar(value=str(found_old) if found_old else "")
    ttk.Entry(main, textvariable=old_v).grid(row=5, column=1, sticky="ew", padx=6)
    ttk.Button(main, text="Sfoglia…", command=lambda: (
        old_v.set(filedialog.askdirectory() or old_v.get()))).grid(row=5, column=2, sticky="e")
    ttk.Label(main, text="Se lo trova lo uso per importare voci e codice già presenti (vuoto = non importo).",
              foreground="#666666").grid(row=6, column=0, columnspan=3, sticky="w", pady=(0, 8))

    checks = ttk.Frame(main)
    checks.grid(row=7, column=0, columnspan=3, sticky="w")
    v_desktop = tk.BooleanVar(value=True)
    v_start = tk.BooleanVar(value=True)
    v_launch = tk.BooleanVar(value=True)
    ttk.Checkbutton(checks, text="Icona sul Desktop", variable=v_desktop).pack(side="left", padx=(0, 12))
    ttk.Checkbutton(checks, text="Menu Start", variable=v_start).pack(side="left", padx=(0, 12))
    ttk.Checkbutton(checks, text="Avvia l'app alla fine", variable=v_launch).pack(side="left")

    prog = ttk.Progressbar(main, mode="determinate", maximum=100)
    prog.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(10, 4))
    status = tk.StringVar(value="Pronto.")
    ttk.Label(main, textvariable=status).grid(row=9, column=0, columnspan=3, sticky="w", pady=(0, 6))

    logbox = tk.Text(main, height=12, wrap="word", state="disabled", font=("Consolas", 9))
    logbox.grid(row=10, column=0, columnspan=3, sticky="nsew")
    main.rowconfigure(10, weight=1)

    btns = ttk.Frame(main)
    btns.grid(row=11, column=0, columnspan=3, sticky="e", pady=(10, 0))
    btn = ttk.Button(btns, text="Installa")
    btn.pack(side="left", padx=(0, 8))
    btn_cancel = ttk.Button(btns, text="Chiudi")
    btn_cancel.pack(side="left")

    import queue as _queue
    q = _queue.Queue()
    state = {"running": False, "ok": False}
    cancel = threading.Event()

    def pump():
        try:
            while True:
                kind, a, b = q.get_nowait()
                if kind == "log":
                    logbox.config(state="normal")
                    logbox.insert("end", a + "\n")
                    logbox.see("end")
                    logbox.config(state="disabled")
                elif kind == "prog":
                    prog["value"] = a * 100
                    status.set(b or "")
                elif kind == "done":
                    state["running"] = False
                    state["ok"] = a
                    btn.config(state="normal", text="Installa di nuovo")
                    btn_cancel.config(text="Chiudi")
                    if a:
                        for ln in summary_lines(b):
                            q.put(("log", ln, None))
                        messagebox.showinfo(APP_NAME, "Installazione completata.\n" + "\n".join(summary_lines(b)))
                        if v_launch.get():
                            launch_app(Path(dest_v.get()))
                    else:
                        messagebox.showerror(APP_NAME, "Installazione non completata.\nControlla il registro qui sopra\n"
                                                       "e in install.log nella cartella di installazione.")
                    return
        except _queue.Empty:
            pass
        root.after(80, pump)

    def start():
        if state["running"]:
            return
        opt.dest = Path(dest_v.get())
        opt.gpu = (gpu_v.get() or "auto").lower()
        opt.import_from = Path(old_v.get()) if old_v.get().strip() else None
        opt.desktop = v_desktop.get()
        opt.startmenu = v_start.get()
        opt.launch = v_launch.get()
        state["running"] = True
        state["ok"] = False
        cancel.clear()
        btn.config(state="disabled")
        btn_cancel.config(text="Annulla", command=lambda: (cancel.set(), btn_cancel.config(state="disabled")))

        def work():
            ok, warns, ctx = run_install(opt, lambda m: q.put(("log", m, None)),
                                         lambda f, t: q.put(("prog", f, t)), cancel)
            for w in warns:
                q.put(("log", "[avviso] " + w, None))
            q.put(("done", ok, ctx))
        threading.Thread(target=work, daemon=True).start()

    def on_exit():
        if state["running"]:
            if messagebox.askyesno(APP_NAME, "Annullare l'installazione in corso?"):
                cancel.set()
            return
        root.destroy()

    btn.config(command=start)
    btn_cancel.config(command=on_exit)
    root.protocol("WM_DELETE_WINDOW", on_exit)
    pump()
    root.mainloop()
    return 0 if state["ok"] or not state["running"] else 1


def main():
    ap = argparse.ArgumentParser(description=f"Installer di {APP_NAME}")
    ap.add_argument("--console", action="store_true", help="senza finestra grafica")
    ap.add_argument("--yes", "-y", action="store_true", help="non fare domande (solo con --console)")
    ap.add_argument("--dry-run", action="store_true", help="mostra i passaggi senza eseguirli")
    ap.add_argument("--dest", help="cartella di installazione")
    ap.add_argument("--import-from", help="cartella del vecchio progetto voicecover-ai")
    ap.add_argument("--gpu", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--no-shortcuts", action="store_true")
    a = ap.parse_args()
    opt = Options()
    opt.dry, opt.gpu = a.dry_run, a.gpu
    if a.dest:
        opt.dest = Path(a.dest)
    if a.import_from:
        opt.import_from = Path(a.import_from)
    if a.no_shortcuts:
        opt.desktop = opt.startmenu = False
    use_console = a.console or a.dry_run
    if not use_console:
        try:
            import tkinter  # noqa: F401
        except Exception:
            print("tkinter non disponibile: continuo in modalita' console.")
            use_console = True
    if use_console:
        return console_main(opt, a.yes or a.dry_run)
    return gui_main(opt)


if __name__ == "__main__":
    sys.exit(main())
