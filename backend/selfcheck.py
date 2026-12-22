"""
Diagnostica: controlla che tutto sia installato correttamente. Usata dall'installer e dal launcher di debug.
    python selfcheck.py          -> controlli rapidi (import, file dei modelli, GPU)
    python selfcheck.py --api    -> in piu' prova l'API in-process (richiede fastapi + httpx)
Esce con codice 0 se non ci sono errori bloccanti.
"""
import importlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ok = True


def line(flag, msg):
    print(("[OK]   " if flag else "[ERR]  ") + msg)
    return flag


def warn(msg):
    print("[avv.] " + msg)


for mod, required in [("fastapi", 1), ("uvicorn", 1), ("multipart", 1), ("numpy", 1), ("scipy", 1),
                      ("soundfile", 1), ("pyloudnorm", 1), ("torch", 1), ("demucs", 1), ("faiss", 0),
                      ("fairseq", 0), ("transformers", 0), ("webview", 0), ("torchcrepe", 0), ("pyworld", 0),
                      ("onnxruntime", 0)]:
    try:
        importlib.import_module(mod)
        line(True, f"modulo {mod}")
    except Exception as e:
        if required:
            ok = line(False, f"modulo {mod} mancante ({type(e).__name__})") and ok
        else:
            warn(f"modulo opzionale {mod} non disponibile")

try:
    import torch
    if torch.cuda.is_available():
        line(True, f"GPU: {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    else:
        warn("nessuna GPU CUDA: si usera' la CPU (funziona, ma e' molto piu' lento)")
except Exception:
    pass

import config  # noqa: E402

if config.RMVPE_MODEL_PATH.exists():
    line(True, f"file rmvpe.pt ({config.RMVPE_MODEL_PATH.stat().st_size // 1_000_000} MB)")
else:
    ok = line(False, f"manca {config.RMVPE_MODEL_PATH}") and ok
try:
    import fairseq  # noqa
    have_fairseq = True
except Exception:
    have_fairseq = False
if config.HUBERT_MODEL_PATH.exists():
    line(True, "file hubert_base.pt")
elif have_fairseq:
    ok = line(False, f"manca {config.HUBERT_MODEL_PATH}") and ok
else:
    try:
        import transformers  # noqa
        line(True, "encoder HuBERT: uso transformers (content-vec), niente hubert_base.pt necessario")
    except Exception:
        ok = line(False, "serve fairseq+hubert_base.pt oppure transformers") and ok

from pipeline.mix import find_ffmpeg  # noqa: E402
ff = find_ffmpeg()
if ff:
    line(True, f"ffmpeg: {ff}")
else:
    warn("ffmpeg non trovato: l'export MP3 non sara' disponibile (WAV e FLAC si')")

if not (Path(__file__).resolve().parent / "pipeline" / "infer_module" / "models.py").exists():
    ok = line(False, "manca pipeline/infer_module (il codice RVC)") and ok
else:
    line(True, "pipeline/infer_module presente")

models = [d.name for d in (config.MODELS_DIR / "rvc").iterdir() if (d / "model.pth").exists()]
if models:
    line(True, "modelli vocali: " + ", ".join(models))
else:
    warn("nessun modello vocale: aggiungine uno dalla scheda 'Modelli'")

try:
    import onnxruntime  # noqa: F401
except Exception:
    warn("onnxruntime manca: i separatori Roformer / MDX23C / audio-separator non partono finche' non c'e'. "
         "BlackBone lo installa da solo al primo uso (serve Internet); l'installer dovrebbe includerlo: "
         "python -m pip install onnxruntime")

if "--api" in sys.argv:
    try:
        from fastapi.testclient import TestClient
        import main
        c = TestClient(main.app)
        line(c.get("/health").json() == {"ok": True}, "API /health")
        caps = c.get("/capabilities").json()
        line(len(caps["params"]) > 5, "API /capabilities")
        line(isinstance(c.get("/models").json()["models"], list), "API /models")
        line(c.get("/queue").json()["jobs"] is not None, "API /queue")
        line(c.get("/").status_code == 200, "interfaccia servita su /")
    except Exception as e:
        ok = line(False, f"test API fallito: {type(e).__name__}: {e}") and ok

print("\nRISULTATO:", "tutto a posto" if ok else "ci sono problemi bloccanti (vedi [ERR] sopra)")
sys.exit(0 if ok else 1)
