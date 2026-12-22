"""
Configurazione di BlackBone AI. Tutti i percorsi sono relativi alla cartella backend,
quindi il progetto funziona ovunque lo si copi (anche su un altro PC).
Le variabili RVC_* sono solo i DEFAULT: ogni conversione puo' sovrascriverli dalla UI.
"""
import os
from pathlib import Path

# torch (libomp) e numpy (libiomp5md) possono caricare due runtime OpenMP diversi nella stessa
# processo: su Windows questo termina il processo con "OMP: Error #15". La variabile qui sotto
# e' l'unico workaround supportato (la documentazione Intel la cita esplicitamente).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent
VERSION = "7.11"          # versione dell'app (mostrata nelle Impostazioni e nella Cronologia)
BUILD = "2026.12"
# cache di Hugging Face e di torch (Demucs) dentro la cartella dell'app: sono le stesse usate dall'installer,
# cosi' i modelli scaricati all'installazione vengono trovati anche quando l'app e' avviata dal collegamento.
os.environ.setdefault("HF_HOME", str(BASE_DIR.parent / "cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(BASE_DIR.parent / "cache" / "torch"))
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
SEPARATED_DIR = STORAGE_DIR / "separated"
CONVERTED_DIR = STORAGE_DIR / "converted"
OUTPUT_DIR = STORAGE_DIR / "output"
CACHE_DIR = STORAGE_DIR / "cache"          # stem Demucs riusabili (stessa canzone, altro modello)
MUSIC_MODEL_DIR = STORAGE_DIR / "components" / "ace-step"
MODELS_DIR = BASE_DIR / "models"
SEED_VC_DIR = BASE_DIR / "seed-vc"
RVC_TRAIN_DIR = BASE_DIR.parent / "tools" / "rvc"      # codice di allenamento RVC (scaricato dalla scheda "Scarica modelli")
TRAIN_DIR = STORAGE_DIR / "training"
SEP_TRAIN_DIR = STORAGE_DIR / "separation_training"
MUSICDL_DIR = STORAGE_DIR / "musicdl"        # scheda Music: canzoni scaricate da un link
STUDIO_DIR = STORAGE_DIR / "studio"          # scheda Studio: effetti voce sui file
OVERLAY_VIDEOS_DIR = STORAGE_DIR / "overlay-videos"  # video di sfondo dell'overlay (pulsante Video)
FRONTEND_DIR = BASE_DIR.parent / "frontend"

for _d in (UPLOADS_DIR, SEPARATED_DIR, CONVERTED_DIR, OUTPUT_DIR, CACHE_DIR, MODELS_DIR / "rvc", TRAIN_DIR, SEP_TRAIN_DIR, MUSICDL_DIR, STUDIO_DIR, OVERLAY_VIDEOS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- app -------------------------------------------------------------------
# Accesso dal telefono (Tailscale): se attivato in Impostazioni, al prossimo avvio il server ascolta su tutte le
# interfacce (poi remote.py/main.py lasciano passare solo Tailscale e rete locale, con PIN).
try:
    from remote import read_enabled as _remote_enabled
    REMOTE_ACTIVE = _remote_enabled(STORAGE_DIR / "remote.json")
except Exception:
    REMOTE_ACTIVE = False
APP_HOST = "0.0.0.0" if REMOTE_ACTIVE else "127.0.0.1"
APP_PORT = int(os.environ.get("BLACKBONE_PORT", "8766"))

# Quanti secondi aspettare prima di precaricare un modello in background.
# Nell'app desktop la finestra (WebView2) si avvia nello stesso momento in cui torch/CUDA
# verrebbero caricati: il conflitto termina il processo con un access violation in msvcp140.
# Con il ritardo la finestra e' gia' pronta e il warmup e' sicuro.
WARMUP_DELAY = float(os.environ.get("BLACKBONE_WARMUP_DELAY", "25"))

# --- hardware ---------------------------------------------------------------
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:  # torch non ancora installato (es. durante l'installer)
    DEVICE = "cpu"
IS_HALF = DEVICE == "cuda"                 # fp16 solo su GPU

# --- modelli ------------------------------------------------------------------
DEMUCS_MODEL = "htdemucs_ft"
PITCH_METHOD = "rmvpe"
RMVPE_MODEL_PATH = MODELS_DIR / "rmvpe.pt"
HUBERT_MODEL_PATH = MODELS_DIR / "hubert_base.pt"

# --- default di conversione -----------------------------------------------------
RVC_INDEX_RATE = 0.75
RVC_PROTECT = 0.33
RVC_RESAMPLE_SR = 0
RVC_F0_UP_KEY = 0
TARGET_LUFS = -14.0

# quanti modelli RVC tenere in RAM/VRAM contemporaneamente
MODEL_CACHE_SIZE = 2
# quanti stem separati tenere in cache su disco (i piu' vecchi vengono cancellati)
STEM_CACHE_MAX = 20
