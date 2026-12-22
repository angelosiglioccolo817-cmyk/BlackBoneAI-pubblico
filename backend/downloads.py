"""
Scarica modelli: catalogo dei file di base (pitch, encoder vocale, separazione, allenamento RVC) e
installazione di voci da un link. Python puro + requests (nessuna dipendenza da torch/fastapi all'import),
quindi si puo' provare da solo.

Un download alla volta per chiave; al massimo 2 contemporanei. Lo stato di ogni download
(in coda / in corso / fatto / errore / annullato, byte scaricati) e' letto dalla UI con GET /downloads.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

from music_model import MUSIC_MODEL_DIRS, is_music_model_complete, missing_music_model_weights

HF = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main"
RVC_ZIP = "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/archive/refs/tags/2.2.231006.zip"
MAX_VOICE_BYTES = 2_000_000_000
_NAME_RE = re.compile(r"[^\w\- ]")
MUSIC_PROGRESS_PREFIX = "BLACKBONE_PROGRESS:"
MUSIC_MODEL_REPO = "ACE-Step/ACE-Step-v1-3.5B"
MUSIC_SOURCE_URL = "https://github.com/ACE-Step/ACE-Step/archive/1bee4c9f5b43e30995f8d4d33b3919197ce1bd68.zip"
YUE2_GROOVE_VERSION = "1.0.11"
# YuE2 Groove e il runtime YuE2 NON sono su PyPI: si installano dagli archivi di GitHub (niente git richiesto).
YUE2_GROOVE_ZIP = f"https://github.com/deadjoe/yue2_groove/archive/refs/tags/v{YUE2_GROOVE_VERSION}.zip"
YUE2_INFER_ZIP = "https://github.com/multimodal-art-projection/YuE/archive/refs/tags/yue2-v0.1.6.zip"
# versioni esatte dichiarate dai due pacchetti (pyproject di Groove 1.0.11 e di yue2-infer 0.1.6)
YUE2_RUNTIME_PINS = (
    "gradio==6.17.3",
    "huggingface-hub==0.36.2",
    "transformers==4.57.6",
    "numpy==2.2.6",
    "tiktoken==0.12.0",
    "accelerate==1.13.0",
    "safetensors==0.8.0",
    "soundfile==0.14.0",
    "gguf>=0.10",
)
MUSIC_DEPENDENCIES = (
    "diffusers==0.33.1",
    "transformers==4.57.6",
    "accelerate==1.6.0",
    "peft==0.15.1",
    "loguru==0.7.3",
    "spacy==3.8.4",
    "pypinyin==0.53.0",
    "py3langid==0.3.0",
    "hangul-romanize==0.1.0",
    "num2words==0.5.14",
    "sentencepiece==0.2.0",
    "pytorch_lightning==2.5.1",
    "cutlet",
    "fugashi[unidic-lite]",
    "click",
    "tensorboard",
    "tensorboardX",
)
def _prefix_search_match(name: str, query: str) -> bool:
    """Match each typed word against the beginning of a model-name word."""
    def words(value: str) -> list[str]:
        normalized = unicodedata.normalize("NFKD", value.casefold())
        normalized = "".join(char for char in normalized if not unicodedata.combining(char))
        return re.findall(r"[^\W_]+", normalized)

    terms = words(query)
    name_words = words(name)
    return not terms or all(any(word.startswith(term) for word in name_words) for term in terms)

# firme dei pesi di Demucs (nome file nella cache di torch hub) per capire se sono gia' scaricati
DEMUCS_SIGS = {"htdemucs_ft": ["f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d"], "htdemucs": ["955717e8"]}
AUDIO_SEPARATOR_MODEL_DIR = Path(
    os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "C:/tmp/audio-separator-models")
)
ROFORMER_MODELS = {
    "bs_roformer_model": (
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "model_bs_roformer_ep_317_sdr_12.9755.yaml",
    ),
    "mel_band_roformer_model": (
        "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
    ),
}
REMOVABLE_KEYS = {
    "rmvpe", "hubert", "demucs_ft", "demucs", "bs_roformer", "bs_roformer_model",
    "mel_band_roformer", "mel_band_roformer_model", "crepe", "mangio_crepe", "fcpe",
    "lead_backing_model", "speaker_diarization", "deepfilternet",
    "harvest", "yue2_groove", "rvc_code", "pre_G32k", "pre_D32k",
    "pre_G40k", "pre_D40k", "pre_G48k", "pre_D48k",
    "uvr_mdx_net_voc_ft",
}


class DownloadCancelled(Exception):
    pass


class DownloadBusyError(RuntimeError):
    pass


class _VoiceModelsParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.capture_name = False
        self.name_parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self.row = {"id": "", "name": "", "download_url": ""}
        elif self.row is not None and tag == "a":
            match = re.fullmatch(r"/model/([A-Za-z0-9_-]+)", attrs.get("href", ""))
            if match:
                self.row["id"] = match.group(1)
                self.capture_name = True
                self.name_parts = []
        elif self.row is not None and tag == "button":
            self.row["download_url"] = attrs.get("data-clipboard-text", "")

    def handle_data(self, data):
        if self.capture_name:
            self.name_parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.capture_name:
            self.row["name"] = " ".join("".join(self.name_parts).split())
            self.capture_name = False
        elif tag == "tr" and self.row is not None:
            if self.row["id"] and self.row["name"]:
                self.rows.append(self.row)
            self.row = None


def hf_url_to_direct(url: str) -> str:
    """https://huggingface.co/utente/repo/blob/main/file.zip  ->  .../resolve/main/file.zip"""
    p = urlparse(url)
    if p.netloc.endswith("huggingface.co") and "/blob/" in p.path:
        return url.replace("/blob/", "/resolve/", 1)
    return url


def check_url(url: str) -> str:
    u = (url or "").strip()
    p = urlparse(u)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ValueError("Il link deve iniziare con http:// o https://")
    if p.netloc.lower().startswith(("localhost", "127.", "0.0.0.0", "[::1]", "192.168.", "10.", "169.254.")):
        raise ValueError("Questo indirizzo non e' consentito: usa un link a un sito su Internet.")
    if "drive.google.com" in p.netloc or "docs.google.com" in p.netloc:
        raise ValueError("I link di Google Drive non sono supportati: usa Hugging Face o un link diretto al file.")
    return hf_url_to_direct(u)


def _python_exe() -> str:
    """Con pythonw.exe (avvio dal collegamento) pip va lanciato con python.exe, che ha l'output."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def _has_module(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


class DownloadManager:
    def __init__(self, base_dir: Path, models_dir: Path, rvc_dir: Path, state_path: Path | None = None,
                 validator=None, session=None):
        """
        base_dir: cartella backend; models_dir: backend/models; rvc_dir: dove va il codice di allenamento (tools/rvc).
        validator(path): solleva ValueError se un .pth scaricato non e' un modello RVC valido e sicuro.
        """
        self.base = Path(base_dir)
        self.models = Path(models_dir)
        self.rvc = Path(rvc_dir)
        self._state_path = state_path
        self._validator = validator or default_pth_validator
        self._session = session
        self._jobs: dict[str, dict] = {}
        self._order: list[str] = []
        self._cancel: dict[str, threading.Event] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.RLock()
        self._sem = threading.Semaphore(2)
        self._package_lock = threading.Lock()
        self._done = self._load_state()
        self._items = self._build_catalog()
        self._voice_models_cache: dict[tuple[str, int], dict] = {}
        self._voice_models_cached_at = 0.0
        self._voice_models_cache_lock = threading.Lock()

    # ------------------------------------------------------------------ catalogo
    def _build_catalog(self) -> list[dict]:
        pre = self.rvc / "assets" / "pretrained_v2"
        items = [
            dict(key="rmvpe", group="base", title="Pitch RMVPE", required=True, size_mb=181, kind="file",
                 desc="Il metodo di pitch piu' preciso: serve per ogni conversione.", url=f"{HF}/rmvpe.pt",
                 dest=self.models / "rmvpe.pt", min_bytes=50_000_000),
            dict(key="hubert", group="base", title="Encoder vocale (content-vec)", required=True, size_mb=380, kind="hf",
                 desc="Trasforma la voce in caratteristiche che il modello capisce: serve per ogni conversione.",
                 repo="lengyue233/content-vec-best"),
            dict(key="demucs_ft", group="separazione", title="Separazione htdemucs_ft (qualita')", size_mb=1300, kind="demucs",
                 desc="Il separatore voce/strumentale piu' accurato (4 modelli).", model="htdemucs_ft"),
            dict(key="demucs", group="separazione", title="Separazione htdemucs (veloce)", size_mb=80, kind="demucs",
                 desc="Circa 4 volte piu' veloce, un po' meno preciso.", model="htdemucs"),
            dict(key="bs_roformer", group="separazione", title="BS-Roformer (audio-separator)", size_mb=500, kind="pip",
                 desc="Separatore SOTA basato su Roformer. Richiede pacchetto audio-separator.", pkgs=["audio-separator==0.30.2"], module="audio_separator",
                 extra_pkgs=["onnxruntime"], extra_modules=["onnxruntime"]),
            dict(key="bs_roformer_model", group="separazione", title="Modello BS-Roformer (ckpt)", size_mb=230, kind="file",
                 desc="File del modello BS-Roformer per audio-separator.", url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                 dest=AUDIO_SEPARATOR_MODEL_DIR / ROFORMER_MODELS["bs_roformer_model"][0], min_bytes=200_000_000),
            dict(key="mel_band_roformer_model", group="separazione", title="Modello Mel-Band RoFormer (ckpt)", size_mb=380, kind="file",
                 desc="File del modello Mel-Band RoFormer per audio-separator.", url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
                 dest=AUDIO_SEPARATOR_MODEL_DIR / ROFORMER_MODELS["mel_band_roformer_model"][0], min_bytes=300_000_000),
dict(key="lead_backing_model", group="separazione", title="UVR BVE (voce principale / cori)", size_mb=224, kind="file",
                  desc="Separazione sperimentale che privilegia l'estrazione dei cori. Richiede anche audio-separator.",
                  url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-BVE-4B_SN-44100-1.pth",
                  dest=AUDIO_SEPARATOR_MODEL_DIR / "UVR-BVE-4B_SN-44100-1.pth", min_bytes=200_000_000),
            dict(key="uvr_mdx_net_voc_ft", group="separazione", title="UVR-MDX-NET Voc FT (audio-separator)", size_mb=180, kind="file",
                  desc="Modello ONNX per separazione vocale di alta qualità via audio-separator. Scaricato con retry e verifica integrità.",
                  url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
                  dest=AUDIO_SEPARATOR_MODEL_DIR / "UVR-MDX-NET-Voc_FT.onnx", min_bytes=150_000_000),
            dict(key="speaker_diarization", group="separazione", title="Riconoscimento automatico voci", size_mb=20, kind="pip",
                 desc="Riconosce cambi di cantante nella voce isolata (sperimentale). Richiede UVR BVE; non separa perfettamente le sovrapposizioni.",
                 pkgs=["resemblyzer==0.1.4", "webrtcvad-wheels==2.0.12"], module="resemblyzer",
                 pip_options=["--no-deps"]),
            dict(key="deepfilternet", group="componenti", title="AI locale per migliorare le cover", size_mb=8, kind="pip",
                 desc="DeepFilterNet3 ripulisce la voce convertita sul PC. Il modello (~8 MB) viene scaricato al primo uso; nessun audio viene inviato online.",
                 pkgs=["deepfilternet==0.5.6", "deepfilterlib==0.5.6"], module="df"),
            dict(key="mel_band_roformer", group="separazione", title="Mel-Band RoFormer (audio-separator)", size_mb=500, kind="pip",
                 desc="Variante di Roformer piu' pulita su voci acute. Richiede pacchetto audio-separator.", pkgs=["audio-separator==0.30.2"], module="audio_separator",
                 extra_pkgs=["onnxruntime"], extra_modules=["onnxruntime"]),
            dict(key="crepe", group="pitch", title="Pitch Crepe", size_mb=2, kind="pip", pkgs=["torchcrepe==0.0.23"],
                 desc="Alternativa a RMVPE, utile con voci molto pulite.", module="torchcrepe"),
            dict(key="mangio_crepe", group="pitch", title="Mangio-Crepe (SOTA)", size_mb=2, kind="pip", pkgs=["torchcrepe==0.0.23"],
                 desc="Variante ottimizzata di Crepe per migliore stabilita' e meno artefatti.", module="torchcrepe"),
            dict(key="fcpe", group="pitch", title="FCPE (Fast Context-aware Pitch Estimator)", size_mb=5, kind="pip", pkgs=["torchfcpe"],
                 desc="Stima del pitch veloce e precisa, ideale per passaggi rapidi.", module="torchfcpe"),
            dict(key="harvest", group="pitch", title="Pitch Harvest", size_mb=3, kind="pip", pkgs=["pyworld"],
                 desc="Metodo classico, lento ma stabile. Se non si installa serve un compilatore C++: non e' necessario.",
                 module="pyworld"),
            dict(key="music_generator", group="componenti", title="Generatore ACE-Step precedente",
                 size_mb=8300, kind="music_ai",
                 desc="Componente legacy non usato dalla generazione musicale corrente.",
                 marker=self.base / "storage" / "components" / "music_generator.json",
                 dest=self.base / "storage" / "components" / "ace-step"),
            dict(key="yue2_groove", group="componenti", title="YuE2 Groove (basi e canzoni complete)",
                 size_mb=0, kind="yue2",
                 desc="Unico generatore musicale: basi strumentali e canzoni complete. Include runtime isolato, motore GGUF e separatore per rimuovere eventuali voci dalle basi; i modelli YuE2 si scaricano al primo avvio.",
                 marker=self.base / "storage" / "components" / "yue2-groove" / "installed.json",
                 dest=self.base / "storage" / "components" / "yue2-groove"),
            dict(key="rvc_code", group="allenamento", title="Codice di allenamento RVC", size_mb=15, kind="zip",
                 desc="Il programma di allenamento ufficiale di RVC (da GitHub). Serve alla scheda Allenamento.",
                 url=RVC_ZIP, dest=self.rvc, check=self.rvc / "infer" / "modules" / "train" / "train.py"),
        ]
        for sr, g_mb, d_mb in (("40k", 72, 142), ("48k", 72, 142), ("32k", 72, 142)):
            for kind_name, letter, mb in (("generatore", "G", g_mb), ("discriminatore", "D", d_mb)):
                f = f"f0{letter}{sr}.pth"
                items.append(dict(key=f"pre_{letter}{sr}", group="allenamento", title=f"Base di allenamento {sr} ({kind_name})",
                                  size_mb=mb, kind="file", desc=f"Punto di partenza per allenare a {sr}Hz: il training e' molto piu' veloce e stabile.",
                                  url=f"{HF}/pretrained_v2/{f}", dest=pre / f, min_bytes=30_000_000))
        return items

    def _is_installed(self, it: dict) -> bool:
        from importlib.metadata import PackageNotFoundError

        k = it["kind"]
        try:
            if k == "file":
                return it["dest"].exists() and it["dest"].stat().st_size >= it.get("min_bytes", 1)
            if k == "zip":
                return Path(it["check"]).exists()
            if k == "pip":
                if not _has_module(it["module"]):
                    return False
                # audio-separator non porta onnxruntime (e' un extra opzionale): senza, la separazione non parte
                if any(not _has_module(extra) for extra in it.get("extra_modules", ())):
                    return False
                if it["key"] == "fcpe":
                    import torchfcpe
                    return callable(getattr(torchfcpe, "spawn_bundled_infer_model", None))
                return True
            if k == "feature":
                return it["marker"].is_file()
            if k == "music_ai":
                import importlib.util
                from importlib.metadata import version

                return (
                    it["marker"].is_file()
                    and is_music_model_complete(it["dest"])
                    and importlib.util.find_spec("acestep") is not None
                    and version("transformers") == "4.50.0"
                )
            if k == "yue2":
                python = it["dest"] / "venv" / (
                    Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
                )
                return it["marker"].is_file() and python.is_file()
            if k == "hf":
                try:
                    from huggingface_hub import try_to_load_from_cache
                    return isinstance(try_to_load_from_cache(it["repo"], "config.json"), str)
                except Exception:
                    return False
            if k == "demucs":
                hub = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
                if hub.exists():
                    names = [p.name for p in hub.iterdir()]
                    if all(any(n.startswith(s) for n in names) for s in DEMUCS_SIGS.get(it["model"], ["?"])):
                        return True
                return False
        except (OSError, ImportError, PackageNotFoundError):
            return False
        return False

    def _is_present(self, it: dict) -> bool:
        kind = it["kind"]
        if kind == "file":
            dest = Path(it["dest"])
            return (
                dest.exists()
                or dest.with_name(dest.name + ".part").exists()
                or it["key"] in ROFORMER_MODELS
                and any(AUDIO_SEPARATOR_MODEL_DIR.glob(f"{ROFORMER_MODELS[it['key']][0]}.*.partial"))
            )
        if kind == "zip":
            return Path(it["dest"]).exists()
        if kind == "pip":
            if _has_module(it["module"]):
                return True
            from importlib.metadata import PackageNotFoundError, distribution
            for package in it["pkgs"]:
                name = re.split(r"[<=>!\[]", package, maxsplit=1)[0]
                try:
                    distribution(name)
                    return True
                except PackageNotFoundError:
                    continue
            return False
        if kind == "hf":
            try:
                from huggingface_hub.constants import HF_HUB_CACHE
                repo_cache = Path(HF_HUB_CACHE) / f"models--{it['repo'].replace('/', '--')}"
                return repo_cache.exists()
            except (ImportError, OSError):
                return False
        if kind == "demucs":
            hub = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
            return hub.exists() and any(
                path.is_file() and any(path.name.startswith(sig) for sig in DEMUCS_SIGS.get(it["model"], ()))
                for path in hub.iterdir()
            )
        if kind == "yue2":
            return Path(it["dest"]).exists()
        return False

    def catalog(self) -> list[dict]:
        active = {}
        with self._lock:
            for j in self._jobs.values():
                if j.get("key") and j["status"] in ("queued", "running"):
                    active[j["key"]] = j["id"]
        out = []
        for it in self._items:
            out.append({
                "key": it["key"], "group": it["group"], "title": it["title"], "desc": it["desc"], "size_mb": it["size_mb"],
                "required": bool(it.get("required")), "installed": self._is_installed(it),
                "present": self._is_present(it), "removable": it["key"] in REMOVABLE_KEYS,
                "job_id": active.get(it["key"]),
            })
        return out

    def is_installed(self, key: str) -> bool:
        it = self._item(key)
        return bool(it and self._is_installed(it))

    def _item(self, key: str):
        return next((i for i in self._items if i["key"] == key), None)

    def remove(self, key: str) -> dict:
        it = self._item(key)
        if not it or key not in REMOVABLE_KEYS:
            raise KeyError("Questo elemento non puo' essere rimosso da Scarica.")

        with self._lock:
            if any(
                job.get("key") == key and job["status"] in ("queued", "running")
                for job in self._jobs.values()
            ):
                raise DownloadBusyError("Attendi la fine del download prima di rimuovere questo elemento.")

        kind = it["kind"]
        if kind == "pip":
            packages = {
                re.split(r"[<=>!\[]", package, maxsplit=1)[0]
                for item in self._items if item["kind"] == "pip" and item["key"] == key
                for package in item["pkgs"]
            }
            with self._lock:
                active = [
                    job for job in self._jobs.values()
                    if job["kind"] == "pip" and job["status"] in ("queued", "running")
                    and any(
                        re.split(r"[<=>!\[]", package, maxsplit=1)[0] in packages
                        for item in self._items if item["key"] == job.get("key")
                        for package in item.get("pkgs", ())
                    )
                ]
            if active:
                raise DownloadBusyError("Attendi la fine dell'installazione di questo pacchetto.")
            with self._package_lock:
                try:
                    result = subprocess.run(
                        [_python_exe(), "-m", "pip", "uninstall", "-y", *sorted(packages)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                        creationflags=0x08000000 if os.name == "nt" else 0,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("Tempo scaduto durante la disinstallazione del pacchetto.") from exc
                if result.returncode:
                    detail = (result.stderr or result.stdout).strip().splitlines()[-8:]
                    raise RuntimeError("Disinstallazione non riuscita:\n" + "\n".join(detail))
                import importlib
                importlib.invalidate_caches()
                if key == "deepfilternet":
                    cache = Path(
                        os.environ.get("LOCALAPPDATA")
                        or (Path.home() / "AppData" / "Local")
                    ) / "DeepFilterNet" / "Cache"
                    model_dir = cache / "DeepFilterNet3"
                    if model_dir.is_dir():
                        shutil.rmtree(model_dir)
                    (cache / "DeepFilterNet3.zip").unlink(missing_ok=True)
        elif kind == "file":
            dest = Path(it["dest"])
            paths = [dest, dest.with_name(dest.name + ".part")]
            if key in ROFORMER_MODELS:
                names = ROFORMER_MODELS[key]
                paths.extend(AUDIO_SEPARATOR_MODEL_DIR / name for name in names)
                checkpoint = names[0]
                paths.extend(AUDIO_SEPARATOR_MODEL_DIR.glob(f"{checkpoint}.*.partial"))
            for path in paths:
                if path.is_file():
                    path.unlink()
        elif kind == "hf":
            from huggingface_hub import scan_cache_dir
            cache = scan_cache_dir()
            commits = [
                revision.commit_hash
                for repo in cache.repos if repo.repo_id == it["repo"]
                for revision in repo.revisions
            ]
            if commits:
                cache.delete_revisions(*commits).execute()
        elif kind == "demucs":
            hub = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
            if hub.exists():
                signatures = DEMUCS_SIGS.get(it["model"], ())
                for path in hub.iterdir():
                    if path.is_file() and any(path.name.startswith(sig) for sig in signatures):
                        path.unlink()
        elif kind == "yue2":
            if Path(it["dest"]).exists():
                shutil.rmtree(Path(it["dest"]), ignore_errors=False)
        elif kind == "zip":
            if Path(it["dest"]).exists():
                shutil.rmtree(Path(it["dest"]), ignore_errors=False)

        self._done.discard(key)
        if self._state_path:
            try:
                Path(self._state_path).write_text(json.dumps(sorted(self._done)), encoding="utf-8")
            except OSError as exc:
                raise RuntimeError(f"Elemento rimosso, ma non riesco ad aggiornare lo stato: {exc}") from exc
        return {"key": key, "removed": True, "restart_required": kind == "pip"}

    # ------------------------------------------------------------------- stato
    def _load_state(self) -> set:
        try:
            return set(json.loads(Path(self._state_path).read_text(encoding="utf-8"))) if self._state_path else set()
        except (OSError, ValueError):
            return set()

    def _mark_done(self, key: str):
        self._done.add(key)
        if self._state_path:
            try:
                Path(self._state_path).write_text(json.dumps(sorted(self._done)), encoding="utf-8")
            except OSError:
                pass

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [dict(self._jobs[i]) for i in self._order[-30:] if i in self._jobs]

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j or j["status"] not in ("queued", "running"):
                return False
            self._cancel[job_id].set()
            p = self._procs.get(job_id)
        if p:
            try:
                p.terminate()
            except OSError:
                pass
        return True

    def _new_job(self, key, title, kind) -> dict:
        jid = uuid.uuid4().hex[:8]
        j = {"id": jid, "key": key, "title": title, "kind": kind, "status": "queued", "received": 0, "total": 0,
             "percent": None, "message": "In coda", "error": None, "started": None, "finished": None, "speed": 0.0}
        with self._lock:
            self._jobs[jid] = j
            self._order.append(jid)
            self._cancel[jid] = threading.Event()
        return j

    def _upd(self, j, **kw):
        with self._lock:
            j.update(kw)

    # ------------------------------------------------------------------ avvio
    def start(self, key: str) -> dict:
        it = self._item(key)
        if not it:
            raise KeyError("Elemento sconosciuto")
        with self._lock:
            for j in self._jobs.values():
                if j.get("key") == key and j["status"] in ("queued", "running"):
                    return dict(j)
        j = self._new_job(key, it["title"], it["kind"])
        threading.Thread(target=self._run, args=(j, lambda: self._do_item(j, it)), daemon=True).start()
        return dict(j)

    def start_voice(self, url: str, name: str, index_url: str = "", file_type: str = "auto") -> dict:
        url = check_url(url)
        if index_url.strip():
            index_url = check_url(index_url)
        file_type = (file_type or "auto").strip().lower()
        if file_type not in ("auto", "pth", "zip"):
            raise ValueError("Il formato deve essere automatico, .pth oppure .zip.")
        safe = _NAME_RE.sub("", name or "").strip()[:64]
        if not safe:
            raise ValueError("Scrivi un nome per la voce (lettere, numeri, spazi, - e _).")
        j = self._new_job(None, f"Voce: {safe}", "voice")
        threading.Thread(
            target=self._run,
            args=(j, lambda: self._do_voice(j, url, safe, index_url.strip(), file_type)),
            daemon=True,
        ).start()
        return dict(j)

    # ------------------------------------------------- catalogo online (Hugging Face)
    _REPO_RE = re.compile(r"^[\w.\-]{1,96}/[\w.\-]{1,96}$")
    HF_API = "https://huggingface.co/api/models"

    def _get_json(self, url: str, params: dict | None = None):
        r = self._http().get(url, params=params, timeout=20, headers={"User-Agent": "BlackBoneAI"})
        if r.status_code != 200:
            raise RuntimeError(f"Hugging Face ha risposto {r.status_code}")
        return r.json()

    def hf_search(self, q: str = "", sort: str = "downloads", limit: int = 24) -> list[dict]:
        """Cerca voci RVC pubbliche su Hugging Face. L'utente non vede ne' scrive nessun link."""
        q = re.sub(r"[^\w .\-]", " ", q or "").strip()[:60]
        search = f"rvc {q}".strip() if "rvc" not in q.lower() else q
        sort = sort if sort in ("downloads", "likes", "lastModified") else "downloads"
        data = self._get_json(self.HF_API, {"search": search, "sort": sort, "direction": -1,
                                            "limit": max(1, min(int(limit), 40))})
        out = []
        for m in data if isinstance(data, list) else []:
            rid = str(m.get("id", ""))
            if not self._REPO_RE.match(rid):
                continue
            tags = [str(t) for t in (m.get("tags") or [])]
            if any(t in ("text-generation", "transformers", "safetensors", "lora", "gguf") for t in tags):
                continue  # non e' una voce: e' un modello di testo
            out.append({"repo": rid, "author": rid.split("/")[0], "name": rid.split("/")[1].replace("_", " "),
                        "downloads": int(m.get("downloads") or 0), "likes": int(m.get("likes") or 0),
                        "updated": str(m.get("lastModified") or "")[:10],
                        "tags": [t for t in tags if not t.startswith(("region:", "license:", "dataset:", "base_model:"))][:5]})
        if q:
            out = [model for model in out if _prefix_search_match(
                f"{model['author']} {model['name']}", q
            )]
        return out

    def voice_models_search(self, q: str = "", limit: int = 50, page: int = 1) -> dict:
        """Search the full paginated Voice Models catalog using its public search endpoint."""
        q = re.sub(r"[^\w .\-]", " ", q or "").strip()[:60].casefold()
        page = max(1, min(int(page), 100_000))
        limit = max(1, min(int(limit), 50))
        cache_key = (q, page)
        with self._voice_models_cache_lock:
            if time.time() - self._voice_models_cached_at > 300:
                self._voice_models_cache.clear()
                self._voice_models_cached_at = time.time()
            cached = self._voice_models_cache.get(cache_key)
            if cached is None:
                response = self._http().post(
                    "https://voice-models.com/fetch_data.php",
                    data={"page": page, "search": q},
                    timeout=20,
                    headers={
                        "User-Agent": "BlackBoneAI",
                        "X-Requested-With": "XMLHttpRequest",
                        "Referer": "https://voice-models.com/",
                    },
                )
                if response.status_code != 200:
                    raise RuntimeError(f"Voice Models ha risposto {response.status_code}")
                if len(response.content) > 5_000_000:
                    raise RuntimeError("La risposta di Voice Models e' troppo grande.")
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise RuntimeError("Voice Models ha restituito una risposta non valida.") from exc
                if not isinstance(payload, dict) or not isinstance(payload.get("table"), str):
                    raise RuntimeError("Voice Models non ha restituito i risultati del catalogo.")

                parser = _VoiceModelsParser()
                parser.feed(payload["table"])
                models = []
                seen = set()
                for item in parser.rows:
                    if item["id"] in seen:
                        continue
                    seen.add(item["id"])
                    direct = urlparse(item["download_url"])
                    suffix = Path(direct.path).suffix.lower()
                    item["download_url"] = (
                        item["download_url"]
                        if direct.scheme == "https" and direct.hostname == "huggingface.co"
                        and suffix in (".zip", ".pth")
                        else ""
                    )
                    item["page_url"] = f"https://voice-models.com/model/{item['id']}"
                    models.append(item)
                page_links = re.findall(r"fetchData\(\s*(\d+)\s*,", str(payload.get("pagination") or ""))
                total_pages = max([page, *(int(value) for value in page_links)])
                cached = {
                    "results": models,
                    "page": page,
                    "total_pages": total_pages,
                    "has_more": page < total_pages,
                }
                if q:
                    # Voice Models highlights substrings; preserve this app's name-prefix search behavior.
                    cached["results"] = [
                        model for model in models
                        if _prefix_search_match(model["name"].partition("(")[0], q)
                    ]
                if len(self._voice_models_cache) >= 100:
                    self._voice_models_cache.pop(next(iter(self._voice_models_cache)))
                self._voice_models_cache[cache_key] = cached
            cached = dict(cached)
        cached["results"] = cached["results"][:limit]
        return cached

    def hf_files(self, repo: str) -> dict:
        if not self._REPO_RE.match(repo or ""):
            raise ValueError("Repository non valido")
        info = self._get_json(f"{self.HF_API}/{repo}", {"blobs": "true"})
        files = []
        for f in info.get("siblings") or []:
            n = str(f.get("rfilename", ""))
            size = int(f.get("size") or 0)
            ext = Path(n).suffix.lower()
            if ext not in (".zip", ".pth", ".index") or ".." in n or n.startswith("/"):
                continue
            files.append({"file": n, "size": size, "ext": ext})
        return {"repo": repo, "files": files, "pick": _pick_voice_files(files)}

    def start_hf_voice(self, repo: str, name: str = "", file: str = "", index: str = "") -> dict:
        info = self.hf_files(repo)
        names = {f["file"] for f in info["files"]}
        pick = info["pick"]
        if file:
            if file not in names:
                raise ValueError("File non trovato nel repository")
            pick = {"file": file, "index": index if index in names else ""}
        if not pick or not pick.get("file"):
            raise ValueError("In questo repository non c'e' nessuna voce utilizzabile (serve un .zip oppure un .pth).")
        from urllib.parse import quote
        base = f"https://huggingface.co/{repo}/resolve/main/"
        url = base + quote(pick["file"])
        idx = base + quote(pick["index"]) if pick.get("index") else ""
        label = name or repo.split("/")[1]
        return self.start_voice(url, label, idx)

    def _run(self, j, fn):
        with self._sem:
            if self._cancel[j["id"]].is_set():
                self._upd(j, status="cancelled", message="Annullato", finished=time.time())
                return
            self._upd(j, status="running", message="Avvio...", started=time.time())
            try:
                fn()
                if self._cancel[j["id"]].is_set():
                    raise DownloadCancelled()
                self._upd(j, status="done", message="Completato", percent=100.0, finished=time.time())
                if j.get("key"):
                    self._mark_done(j["key"])
            except DownloadCancelled:
                self._upd(j, status="cancelled", message="Annullato", finished=time.time())
            except Exception as e:  # noqa: BLE001 - l'errore va mostrato all'utente
                self._upd(j, status="error", message="Errore", error=f"{e}", finished=time.time())

    # ----------------------------------------------------------- implementazioni
    def _http(self):
        if self._session is not None:
            return self._session
        import requests
        return requests

    def _fetch(self, j, url: str, dest: Path, max_bytes: int | None = None):
        """Scarica con qualche nuovo tentativo (riprende da dove si e' interrotto) se la rete cade."""
        last = None
        for attempt in range(5):
            try:
                return self._fetch_once(j, url, dest, max_bytes)
            except (DownloadCancelled, RuntimeError, ValueError):
                raise
            except Exception as e:  # noqa: BLE001 - errori di rete: ConnectionError, timeout, lettura interrotta...
                last = e
                if self._cancel[j["id"]].is_set():
                    raise DownloadCancelled()
                self._upd(j, message=f"Connessione interrotta, nuovo tentativo {attempt + 1}/4...")
                time.sleep(2 + attempt * 2)
        raise RuntimeError(f"Connessione a Internet instabile o bloccata ({type(last).__name__}). Riprova tra poco; "
                           f"controlla antivirus, VPN o firewall.")

    def _fetch_once(self, j, url: str, dest: Path, max_bytes: int | None = None):
        """Scarica url in dest (via .part, con ripresa). Aggiorna byte e velocita'."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        headers["User-Agent"] = "BlackBoneAI"
        r = self._http().get(url, stream=True, headers=headers, timeout=30, allow_redirects=True)
        try:
            if r.status_code == 416:
                match = re.fullmatch(r"bytes \*/(\d+)", r.headers.get("Content-Range", ""))
                if part.is_file() and match and int(match.group(1)) == have:
                    if max_bytes and have > max_bytes:
                        raise RuntimeError(f"File troppo grande ({have // 1_000_000} MB).")
                    part.replace(dest)
                    return
                part.unlink(missing_ok=True)
                r.close()
                have = 0
                r = self._http().get(
                    url, stream=True, headers={"User-Agent": "BlackBoneAI"},
                    timeout=30, allow_redirects=True,
                )
            if r.status_code >= 400:
                raise RuntimeError(f"Il server ha risposto {r.status_code}: controlla il link.")

            resume = r.status_code == 206
            if resume:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", r.headers.get("Content-Range", ""))
                if not have or not match or int(match.group(1)) != have:
                    part.unlink(missing_ok=True)
                    raise OSError("Il server ha restituito un intervallo di download non valido.")
                total = int(match.group(3)) if match.group(3) != "*" else 0
            else:
                have = 0
                total = int(r.headers.get("Content-Length") or 0)
            if max_bytes and total and total > max_bytes:
                raise RuntimeError(f"File troppo grande ({total // 1_000_000} MB).")
            self._upd(j, total=total, received=have, message="Download in corso")
            t0, b0, last = time.time(), have, time.time()
            with open(part, "ab" if resume else "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if self._cancel[j["id"]].is_set():
                        raise DownloadCancelled()
                    if not chunk:
                        continue
                    f.write(chunk)
                    have += len(chunk)
                    if max_bytes and have > max_bytes:
                        raise RuntimeError("File troppo grande.")
                    now = time.time()
                    if now - last > .3:
                        last = now
                        self._upd(j, received=have, speed=(have - b0) / max(.1, now - t0),
                                  percent=round(have / total * 100, 1) if total else None)
            if total and have != total:
                raise OSError(f"Download incompleto: ricevuti {have} byte su {total}.")
            self._upd(j, received=have)
            part.replace(dest)
        finally:
            r.close()

    def _run_component_process(self, j, args: list[str], message: str, tail_limit: int = 8, env=None):
        self._upd(j, message=message, percent=None)
        process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        with self._lock:
            self._procs[j["id"]] = process
        tail = []
        progress_received = 0
        progress_time = time.monotonic()
        try:
            for line in process.stdout:
                if line.strip():
                    stripped = line.strip()
                    if stripped.startswith(MUSIC_PROGRESS_PREFIX):
                        progress = json.loads(stripped[len(MUSIC_PROGRESS_PREFIX):])
                        received = max(0, int(progress.get("received", 0)))
                        total = max(0, int(progress.get("total", 0)))
                        now = time.monotonic()
                        speed = max(0, received - progress_received) / max(0.1, now - progress_time)
                        progress_received, progress_time = received, now
                        self._upd(
                            j,
                            received=received,
                            total=total,
                            percent=round(received / total * 100, 1) if total else None,
                            speed=speed,
                            message=str(progress.get("message") or message)[:240],
                        )
                        continue
                    tail = (tail + [line.rstrip()])[-tail_limit:]
            process.wait()
        finally:
            with self._lock:
                self._procs.pop(j["id"], None)
        if self._cancel[j["id"]].is_set():
            raise DownloadCancelled()
        if process.returncode != 0:
            details = "\n".join(tail)
            raise RuntimeError(f"{message}: installazione non riuscita." + (f"\n{details}" if details else ""))

    def _install_music_component(self, j, it):
        python = _python_exe()
        self._run_component_process(
            j,
            [python, "-m", "pip", "install", "--upgrade", *MUSIC_DEPENDENCIES,
             "--no-warn-script-location", "--disable-pip-version-check"],
            "Installazione delle dipendenze ACE-Step",
        )
        self._run_component_process(
            j,
            [python, "-m", "pip", "install", "--no-deps", "--no-warn-script-location",
             "--disable-pip-version-check", MUSIC_SOURCE_URL],
            "Installazione del motore ACE-Step",
        )
        import importlib
        importlib.invalidate_caches()
        pipeline_module = importlib.import_module("acestep.pipeline_ace_step")
        if not callable(getattr(pipeline_module, "ACEStepPipeline", None)):
            raise RuntimeError("Il pacchetto ACE-Step non espone la pipeline prevista.")
        try:
            from importlib.metadata import PackageNotFoundError, version
            if version("transformers") != "4.50.0":
                raise RuntimeError("Versione di Transformers errata dopo l'installazione ACE-Step.")
        except PackageNotFoundError as exc:
            raise RuntimeError("Transformers non risulta installato dopo l'installazione ACE-Step.") from exc

        it["dest"].mkdir(parents=True, exist_ok=True)
        code = r'''
import json
import importlib
import sys
import threading
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
progress_module = importlib.import_module("huggingface_hub.utils.tqdm")

repo, local_dir = sys.argv[1], Path(sys.argv[2])
BaseTqdm = progress_module.tqdm
files = HfApi().model_info(repo, files_metadata=True).siblings
total = sum(int(getattr(item, "size", 0) or 0) for item in files)
completed = 0
for item in files:
    size = int(getattr(item, "size", 0) or 0)
    path = local_dir / item.rfilename
    if size and path.is_file() and path.stat().st_size == size:
        completed += size

bars = {}
lock = threading.Lock()

def publish(message):
    received = min(total, completed + sum(
        value[0] for value in bars.values() if value[1] > 1024
    ))
    print("BLACKBONE_PROGRESS:" + json.dumps({
        "received": received,
        "total": total,
        "message": message,
    }), flush=True)

class Progress(BaseTqdm):
    def __init__(self, *args, **kwargs):
        kwargs["disable"] = False
        super().__init__(*args, **kwargs)
        self._blackbone_id = id(self)
        self._blackbone_desc = str(self.desc or "File modello")
        with lock:
            bars[self._blackbone_id] = (
                max(0, int(self.n)),
                int(self.total or 0),
                self._blackbone_desc,
            )
            publish("Download ACE-Step: " + self._blackbone_desc)

    def display(self, *args, **kwargs):
        return None

    def update(self, n=1):
        result = super().update(n)
        with lock:
            bars[self._blackbone_id] = (
                max(0, int(self.n)),
                int(self.total or 0),
                self._blackbone_desc,
            )
            publish("Download ACE-Step: " + self._blackbone_desc)
        return result

progress_module.tqdm = Progress
publish("Preparazione download ACE-Step")
snapshot_download(repo_id=repo, local_dir=str(local_dir), tqdm_class=Progress)
'''
        env = os.environ.copy()
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        self._run_component_process(
            j,
            [python, "-u", "-c", code, MUSIC_MODEL_REPO, str(it["dest"])],
            "Download del modello ACE-Step (circa 8,3 GB)",
            tail_limit=12,
            env=env,
        )
        missing_dirs = [name for name in MUSIC_MODEL_DIRS if not (it["dest"] / name).is_dir()]
        missing_weights = missing_music_model_weights(it["dest"])
        if missing_dirs or missing_weights:
            missing = sorted(set(missing_dirs + missing_weights))
            raise RuntimeError(
                "Il download dei pesi ACE-Step e' incompleto: "
                + ", ".join(missing)
                + ". Avvia di nuovo il download da Scarica > Componenti."
            )
        if self._cancel[j["id"]].is_set():
            raise DownloadCancelled()
        marker = it["marker"]
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps({"enabled": True, "repo": MUSIC_MODEL_REPO, "transformers": "4.50.0"}),
            encoding="utf-8",
        )

    def _install_yue2_component(self, j, it):
        root = Path(it["dest"])
        venv = root / "venv"
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        marker = Path(it["marker"])
        root.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)

        if not python.is_file():
            self._run_component_process(
                j, [_python_exe(), "-m", "venv", str(venv)],
                "Creazione dell'ambiente isolato YuE2 Groove",
            )
        self._run_component_process(
            j, [str(python), "-m", "pip", "install", "--upgrade", "pip"],
            "Preparazione dell'ambiente YuE2 Groove",
        )
        # 1. PyTorch CUDA per primo: cosi' gli altri pacchetti lo trovano gia' soddisfatto
        self._run_component_process(
            j,
            [
                str(python), "-m", "pip", "install", "--upgrade", "--force-reinstall",
                "torch==2.10.0", "--index-url", "https://download.pytorch.org/whl/cu128",
                "--extra-index-url", "https://pypi.org/simple",
                "--disable-pip-version-check",
            ],
            "Installazione di PyTorch CUDA nell'ambiente isolato",
            tail_limit=12,
        )
        # 2. runtime YuE2 e interfaccia Groove dagli archivi di GitHub, senza dipendenze
        #    (non sono su PyPI e le loro dipendenze si installano con le versioni esatte qui sotto)
        self._run_component_process(
            j,
            [
                str(python), "-m", "pip", "install", "--no-deps", "--force-reinstall",
                YUE2_INFER_ZIP, YUE2_GROOVE_ZIP,
                "--no-warn-script-location", "--disable-pip-version-check",
            ],
            "Installazione di YuE2 Groove e del runtime YuE2",
            tail_limit=12,
        )
        # 3. dipendenze alle versioni validate dagli autori
        self._run_component_process(
            j,
            [
                str(python), "-m", "pip", "install", *YUE2_RUNTIME_PINS,
                "--no-warn-script-location", "--disable-pip-version-check",
            ],
            "Installazione delle librerie di YuE2 Groove",
            tail_limit=12,
        )
        self._run_component_process(
            j, [str(python), "-m", "yue2_groove.gguf_engine", "install"],
            "Installazione del motore GGUF per schede con 8 GB di VRAM",
            tail_limit=12,
        )
        self._run_component_process(
            j,
            [
                str(python), "-c",
                "import gradio; assert gradio.__version__ == '6.17.3', gradio.__version__; "
                "import yue2_groove; from yue2_groove.webui import main; from yue2_groove import gguf_engine; "
                "assert gguf_engine.available(), 'GGUF engine is not available'",
            ],
            "Verifica del runtime YuE2 e del motore GGUF",
            tail_limit=12,
        )
        self._run_component_process(
            j,
            [
                _python_exe(), "-c",
                "from demucs.pretrained import get_model; get_model('htdemucs')",
            ],
            "Download del separatore necessario per le basi strumentali",
            tail_limit=12,
        )
        marker.write_text(
            json.dumps({
                "enabled": True,
                "package": "yue2-groove",
                "version": YUE2_GROOVE_VERSION,
                "backend": "gguf",
            }),
            encoding="utf-8",
        )

    def _do_item(self, j, it):
        k = it["kind"]
        if k == "music_ai":
            self._install_music_component(j, it)
        elif k == "yue2":
            self._install_yue2_component(j, it)
        elif k == "feature":
            if self._cancel[j["id"]].is_set():
                raise DownloadCancelled()
            marker = it["marker"]
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"enabled": True}, ensure_ascii=False), encoding="utf-8")
            self._upd(j, received=0, total=0, percent=100.0, message="Componente attivato")
        elif k == "file":
            self._fetch(j, it["url"], it["dest"])
            if it["dest"].stat().st_size < it.get("min_bytes", 1):
                it["dest"].unlink(missing_ok=True)
                raise RuntimeError("Il file scaricato e' incompleto: riprova.")
        elif k == "zip":
            tmp = Path(it["dest"]).parent / f"_{it['key']}.zip"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            self._fetch(j, it["url"], tmp)
            self._upd(j, message="Estrazione...", percent=None)
            try:
                _extract_flat(tmp, Path(it["dest"]))
            finally:
                tmp.unlink(missing_ok=True)
        elif k == "hf":
            self._upd(j, message="Download da Hugging Face (puo' richiedere qualche minuto)", percent=None)
            from huggingface_hub import snapshot_download
            snapshot_download(it["repo"])
        elif k == "demucs":
            self._upd(j, message="Download dei pesi di Demucs...", percent=None)
            from demucs.pretrained import get_model
            get_model(it["model"])
        elif k == "pip":
            self._upd(j, message="Installazione con pip...", percent=None)
            with self._package_lock:
                p = subprocess.Popen([_python_exe(), "-m", "pip", "install", *it.get("pip_options", ()), *it["pkgs"], *it.get("extra_pkgs", ()), "--no-warn-script-location", "--disable-pip-version-check"],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     creationflags=0x08000000 if os.name == "nt" else 0)
                with self._lock:
                    self._procs[j["id"]] = p
                tail = []
                try:
                    for line in p.stdout:
                        tail = (tail + [line.rstrip()])[-6:]
                    p.wait()
                finally:
                    with self._lock:
                        self._procs.pop(j["id"], None)
            if self._cancel[j["id"]].is_set():
                raise DownloadCancelled()
            if p.returncode != 0:
                raise RuntimeError("pip non e' riuscito:\n" + "\n".join(tail))
            import importlib
            importlib.invalidate_caches()

    def _do_voice(self, j, url: str, name: str, index_url: str, file_type: str = "auto"):
        d = self.models / "rvc" / name
        tmp_dir = self.models / "rvc" / f"_dl_{j['id']}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            ext = Path(urlparse(url).path).suffix.lower()
            if file_type in ("zip", "pth"):
                ext = f".{file_type}"
            if ext not in (".zip", ".pth"):
                raise ValueError(
                    "Il link deve puntare a un file .zip oppure .pth. "
                    "Per URL senza estensione, scegli il formato nella scheda Da un link."
                )
            main_f = tmp_dir / f"download{ext}"
            self._fetch(j, url, main_f, MAX_VOICE_BYTES)
            self._upd(j, message="Controllo del file...", percent=None)
            pth = idx = None
            if ext == ".zip":
                pth, idx = _extract_voice_zip(main_f, tmp_dir)
            else:
                pth = main_f
            if index_url:
                idx_f = tmp_dir / "index_dl.index"
                self._fetch(j, index_url, idx_f, MAX_VOICE_BYTES)
                idx = idx_f
            if not pth:
                raise ValueError("Nello zip non c'e' nessun file .pth.")
            self._validator(pth)
            d.mkdir(parents=True, exist_ok=True)
            shutil.move(str(pth), str(d / "model.pth"))
            if idx:
                shutil.move(str(idx), str(d / "index.index"))
            self._upd(j, message="Voce installata")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _pick_voice_files(files: list[dict]) -> dict | None:
    """Sceglie il file piu' adatto: uno .zip (contiene pth + index) oppure un .pth di inferenza (+ .index)."""
    ok = lambda f: 0 < f["size"] <= MAX_VOICE_BYTES or f["size"] == 0
    zips = sorted([f for f in files if f["ext"] == ".zip" and ok(f)], key=lambda f: f["size"])
    pths = [f for f in files if f["ext"] == ".pth" and ok(f) and not re.match(r"^(.*/)?[GD]_\d+", f["file"]) and f["size"] < 400_000_000]
    idxs = [f for f in files if f["ext"] == ".index" and ok(f)]
    if pths:
        pths.sort(key=lambda f: (f["file"].count("/"), f["size"]))
        best = pths[0]
        stem = Path(best["file"]).stem.lower()
        same = [i for i in idxs if stem in Path(i["file"]).stem.lower() or Path(i["file"]).stem.lower() in stem]
        idx = (same or idxs or [None])[0]
        return {"file": best["file"], "index": idx["file"] if idx else ""}
    if zips:
        return {"file": zips[0]["file"], "index": ""}
    return None


# ----------------------------------------------------------------------- utilita'
def _extract_flat(zip_path: Path, dest: Path):
    """Estrae uno zip GitHub (cartella radice unica) dentro dest senza la cartella radice. Protegge da path traversal."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n]
        roots = {n.split("/", 1)[0] for n in names}
        strip = len(roots) == 1 and any("/" in n for n in names)
        for info in z.infolist():
            rel = info.filename.split("/", 1)[1] if strip and "/" in info.filename else info.filename
            if not rel or rel.endswith("/"):
                continue
            target = (dest / rel).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError("Archivio non valido (percorso sospetto).")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def _extract_voice_zip(zip_path: Path, work: Path):
    pth = idx = None
    try:
        with zipfile.ZipFile(zip_path) as z:
            pths = [n for n in z.namelist() if n.lower().endswith(".pth") and not n.endswith("/")]
            idxs = [n for n in z.namelist() if n.lower().endswith(".index") and not n.endswith("/")]
            # fra piu' .pth sceglie il piu' grande che non sembri un checkpoint di allenamento (G_/D_)
            cand = [n for n in pths if not re.match(r"(?i)(.*/)?[GD]_\d+\.pth$", n)] or pths
            cand.sort(key=lambda n: -z.getinfo(n).file_size)
            if cand:
                pth = work / "model_from_zip.pth"
                with z.open(cand[0]) as s, open(pth, "wb") as o:
                    shutil.copyfileobj(s, o)
            if idxs:
                idxs.sort(key=lambda n: -z.getinfo(n).file_size)
                idx = work / "index_from_zip.index"
                with z.open(idxs[0]) as s, open(idx, "wb") as o:
                    shutil.copyfileobj(s, o)
    except zipfile.BadZipFile:
        raise ValueError("Il file scaricato non e' uno zip valido (forse il link porta a una pagina web).")
    return pth, idx


def default_pth_validator(path: Path):
    """
    Un modello scaricato da Internet viene aperto SOLO in modalita' sicura (weights_only): un .pth puo' contenere
    codice che parte appena lo apri. Un checkpoint RVC regolare contiene solo numeri, testi e tensori.
    """
    try:
        import torch
    except Exception:
        raise ValueError("PyTorch non e' disponibile: non posso controllare il modello.")
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        raise ValueError("Il file non e' un modello RVC valido oppure contiene codice non sicuro: non e' stato installato.")
    if not isinstance(ck, dict) or "weight" not in ck or "config" not in ck:
        raise ValueError("Il file non sembra un modello RVC (mancano i pesi o la configurazione).")
    if str(ck.get("version", "v2")) != "v2" or int(ck.get("f0", 1)) != 1:
        raise ValueError(f"Supportati solo modelli RVC v2 con pitch (questo e' version={ck.get('version')}, f0={ck.get('f0')}).")
