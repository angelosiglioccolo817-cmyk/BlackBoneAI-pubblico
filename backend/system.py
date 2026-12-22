"""
Stato del sistema: GPU, memoria, disco, carico e tempi medi.
Usato dalla pagina "Stato del sistema" e dai consigli automatici (stima dei tempi).
"""
import os
import shutil
import time
from pathlib import Path


def _ram_info() -> dict:
    """Memoria RAM: totale, usata, percentuale. psutil se c'è, altrimenti la API di Windows."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / 1e9, 1), "used_gb": round(vm.used / 1e9, 1),
                "percent": int(vm.percent)}
    except Exception:
        pass
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        total = st.ullTotalPhys / 1e9
        used = total - st.ullAvailPhys / 1e9
        return {"total_gb": round(total, 1), "used_gb": round(used, 1),
                "percent": int(st.dwMemoryLoad)}
    except Exception:
        return {"total_gb": 0.0, "used_gb": 0.0, "percent": 0}


def _gpu_info() -> dict:
    """Scheda video: nome, memoria usata/totale, carico. Vuoto se non c'è GPU (o torch assente)."""
    info = {"name": None, "total_gb": 0.0, "used_gb": 0.0, "percent": 0, "available": False}
    try:
        import torch
        if not torch.cuda.is_available():
            return info
        info["available"] = True
        info["name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        info["total_gb"] = round(total / 1e9, 1)
        info["used_gb"] = round((total - free) / 1e9, 1)
        info["percent"] = int(round((total - free) / max(total, 1) * 100))
    except Exception:
        pass
    if not info["available"]:
        # fallback: nvidia-smi senza torch
        try:
            import subprocess
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                                "--format=csv,noheader,nounits"], capture_output=True, timeout=6)
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.decode(errors="replace").splitlines()[0].split(",")]
                info.update(available=True, name=parts[0],
                            total_gb=round(float(parts[1]) / 1024, 1),
                            used_gb=round(float(parts[2]) / 1024, 1),
                            percent=int(float(parts[2]) / max(float(parts[1]), 1) * 100))
        except Exception:
            pass
    return info


def disk_info(path: Path) -> dict:
    try:
        u = shutil.disk_usage(str(path))
        return {"total_gb": round(u.total / 1e9, 1), "used_gb": round(u.used / 1e9, 1),
                "free_gb": round(u.free / 1e9, 1), "percent": int(round(u.used / max(u.total, 1) * 100))}
    except OSError:
        return {"total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "percent": 0}


def cpu_info() -> dict:
    info = {"cores": os.cpu_count() or 1, "load_percent": 0}
    try:
        import psutil
        info["load_percent"] = int(psutil.cpu_percent(interval=0.1))
    except Exception:
        pass
    return info


def timing_stats(jobs: list) -> dict:
    """Tempi medi dai job completati: per canzone e per singolo brano (in base alla durata)."""
    done = [j for j in jobs if j.get("status") == "done" and j.get("started") and j.get("finished")]
    if not done:
        return {"jobs": 0, "avg_s": None, "total_s": 0, "last_s": None, "by_model": {}}
    secs = [j["finished"] - j["started"] for j in done]
    by_model: dict[str, list[float]] = {}
    for j in done:
        by_model.setdefault(j.get("model") or "?", []).append(j["finished"] - j["started"])
    return {
        "jobs": len(done),
        "avg_s": round(sum(secs) / len(secs)),
        "total_s": round(sum(secs)),
        "last_s": round(secs[-1]),
        "by_model": {k: round(sum(v) / len(v)) for k, v in sorted(by_model.items(), key=lambda kv: -len(kv[1]))[:8]},
    }


def estimate_seconds(duration_s: float, device: str = "cpu", shifts: int = 1) -> int:
    """Stima grossolana del tempo di elaborazione di una canzone (per il consiglio in coda).

    I valori sono tarati su una RTX 5050: con GPU la separazione e' veloce, la conversione e' il collo di bottiglia.
    """
    d = max(1.0, float(duration_s))
    if device == "cuda":
        sep = 0.35 * d * (1 + 0.8 * shifts)
        conv = 0.55 * d
    else:
        sep = 1.6 * d * (1 + 0.8 * shifts)
        conv = 2.2 * d
    return int(sep + conv + 3)


def system_status(jobs: list | None = None, paths: dict | None = None) -> dict:
    paths = paths or {}
    base = Path(paths.get("base", Path.cwd()))
    return {
        "gpu": _gpu_info(),
        "ram": _ram_info(),
        "disk": disk_info(base),
        "cpu": cpu_info(),
        "timing": timing_stats(jobs or []),
        "python": os.sys.version.split()[0],
        "time": time.time(),
    }
