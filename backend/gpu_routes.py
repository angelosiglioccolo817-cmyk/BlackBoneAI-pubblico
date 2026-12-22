"""gpu_routes.py - supporto "Più GPU" per BlackBone AI.

DEVE essere il PRIMO import di app.py (prima di config e di torch): imposta l'ordine PCI
delle GPU, cosi' gli indici di torch coincidono con quelli di nvidia-smi.

Regole:
- la scelta fatta nelle Impostazioni vale dal prossimo AVVIO dell'app (i modelli gia' caricati
  restano sulla loro scheda, quindi la configurazione viene "congelata" alla prima lettura);
- "automatica": la conversione usa la GPU con più VRAM totale, la separazione l'altra;
- con "dividi la conversione" entrambe le GPU convertono pezzi diversi della stessa canzone.
"""
import json
import os
import subprocess
import threading
from pathlib import Path

from fastapi import APIRouter  # noqa: E402
from pydantic import BaseModel  # noqa: E402

router = APIRouter()

CFG_PATH = Path(os.environ.get("BB_DATA_DIR", ".")) / "gpu_config.json"
DEFAULT = {"enabled": False, "convert_gpu": "auto", "separate_gpu": "auto", "split_convert": True, "song_both": True}


class GpuConfig(BaseModel):
    enabled: bool = False
    convert_gpu: str = "auto"
    separate_gpu: str = "auto"
    split_convert: bool = True
    song_both: bool = True


def list_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        i, name, total, free = [x.strip() for x in line.split(",", 3)]
        gpus.append({"index": int(i), "name": name,
                     "total_gb": round(int(total) / 1024, 1),
                     "free_gb": round(int(free) / 1024, 1)})
    return gpus


def load_cfg():
    try:
        return {**DEFAULT, **json.loads(CFG_PATH.read_text(encoding="utf-8"))}
    except Exception:
        return dict(DEFAULT)


# L'ordine PCI delle GPU si imposta solo se "Più GPU" e' attivo: da spento nulla cambia
# (torch ordina da solo le schede dalla piu' veloce e tutto resta come prima).
if load_cfg().get("enabled"):
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


# ------------------------------------------------------------- piano (congelato)
_PLAN = "unset"
_plan_lock = threading.Lock()


def _pick(choice, gpus, exclude=None, biggest=True):
    if str(choice) != "auto" and any(str(g["index"]) == str(choice) for g in gpus):
        return int(choice)
    pool = [g for g in gpus if g["index"] != exclude] or gpus
    key = (lambda g: g["total_gb"])
    return (max if biggest else min)(pool, key=key)["index"]


def _plan():
    """{'convert': idx, 'separate': idx} oppure None se "Più GPU" non e' attivo/utilizzabile."""
    global _PLAN
    with _plan_lock:
        if _PLAN != "unset":
            return _PLAN
        _PLAN = None
        cfg = load_cfg()
        if not cfg["enabled"]:
            return None
        try:
            import torch
            gpus = list_gpus()
            if len(gpus) < 2 or torch.cuda.device_count() < 2:
                return None
            conv = _pick(cfg["convert_gpu"], gpus, biggest=True)
            sep = _pick(cfg["separate_gpu"], gpus, exclude=conv, biggest=False)
            names = {g["index"]: g["name"].lower() for g in gpus}
            for idx in (conv, sep):  # controllo: gli indici di torch devono coincidere con nvidia-smi
                if idx >= torch.cuda.device_count() or \
                        torch.cuda.get_device_name(idx).lower() not in names[idx] + " " + names[idx]:
                    print(f"[gpu] indici GPU non coerenti con nvidia-smi (idx {idx}): Più GPU disattivato. "
                          "Importa gpu_routes come PRIMO import di app.py.")
                    return None
            _PLAN = {"convert": conv, "separate": sep, "split": bool(cfg.get("split_convert", True)),
                     "song_both": bool(cfg.get("song_both", True))}
            print(f"[gpu] Più GPU attivo: conversione su cuda:{conv}, separazione su cuda:{sep}")
        except Exception as e:  # noqa: BLE001
            print("[gpu] Più GPU non disponibile:", e)
            _PLAN = None
        return _PLAN


def gpu_workers():
    """GPU che dividono la conversione di una stessa canzone ([] = "Più GPU" spento)."""
    plan = _plan()
    if not plan:
        return []
    devs = [f"cuda:{plan['convert']}"]
    if plan.get("split") and plan["separate"] != plan["convert"]:
        devs.append(f"cuda:{plan['separate']}")
    return devs


def gpu_song_env():
    """Variabili d'ambiente per YuE2 (generazione delle canzoni): la GPU con piu' VRAM.
    Con "Più GPU" spento ritorna {} e YuE2 si comporta come prima."""
    plan = _plan()
    if not plan:
        return {}
    visible = str(plan["convert"])
    if plan.get("song_both") and plan["separate"] != plan["convert"]:
        visible += f",{plan['separate']}"   # la GPU grande per prima: e' la cuda:0 di YuE2
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": visible}


def gpu_device(role):
    """'cuda:N' per la fase ('convert' | 'separate'), oppure None se "Più GPU" e' spento."""
    plan = _plan()
    return f"cuda:{plan[role]}" if plan else None


_default_dev = {}


def use_gpu(role):
    """Imposta la GPU corrente del thread (per il codice che usa il generico "cuda").
    role: 'convert' | 'separate' | None (ripristina quella di partenza)."""
    try:
        import torch
        tid = threading.get_ident()
        if role is None:
            if tid in _default_dev:
                torch.cuda.set_device(_default_dev.pop(tid))
            return
        plan = _plan()
        if not plan:
            return
        _default_dev.setdefault(tid, torch.cuda.current_device())
        torch.cuda.set_device(plan[role])
    except Exception as e:  # noqa: BLE001
        print("[gpu] impossibile cambiare GPU:", e)


# ------------------------------------------------------------------------ API
@router.get("/system/gpus")
def api_gpus():
    return {"gpus": list_gpus()}


@router.get("/system/gpu-config")
def api_get_cfg():
    return load_cfg()


@router.post("/system/gpu-config")
def api_set_cfg(c: GpuConfig):
    CFG_PATH.write_text(json.dumps(c.dict(), indent=2), encoding="utf-8")
    return c.dict()
