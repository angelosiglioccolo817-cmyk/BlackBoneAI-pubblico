"""
gpu_check.py - controllo delle due schede video di BlackBone AI.

Si lancia con il Python dell'app, dalla cartella backend:

    cd C:\\Users\\Angelo\\Downloads\\BlackBoneAi\\backend
    ..\\venv\\Scripts\\python.exe gpu_check.py

Dice: quali schede vede il sistema, se la versione di PyTorch installata sa far lavorare
ciascuna scheda (prova un calcolo vero su ognuna), cosa ha deciso "Più GPU" e perche'.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))


def titolo(t):
    print("\n=== " + t)


titolo("1. Schede viste da Windows (nvidia-smi)")
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version",
         "--format=csv,noheader"], text=True, timeout=15)
    print(out.strip())
except Exception as e:  # noqa: BLE001
    print("nvidia-smi non funziona:", e)

titolo("2. Impostazioni 'Più GPU' (gpu_config.json)")
cfg_path = HERE / "gpu_config.json"
print(cfg_path, "->", cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else "NON ESISTE (Più GPU mai attivato)")

try:
    import gpu_routes  # imposta l'ordine PCI se "Più GPU" e' attivo: deve essere PRIMA di torch
    plan_ok = True
except Exception as e:  # noqa: BLE001
    plan_ok = False
    print("gpu_routes non si importa:", type(e).__name__, e)

titolo("3. PyTorch")
import torch  # noqa: E402

print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| schede viste da torch:", torch.cuda.device_count())
arch = torch.cuda.get_arch_list()
print("architetture supportate da questa build:", " ".join(arch))
print("CUDA_DEVICE_ORDER =", os.environ.get("CUDA_DEVICE_ORDER"))

titolo("4. Prova di calcolo su ogni scheda")
ok_dev = []
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    cap = torch.cuda.get_device_capability(i)
    mem = torch.cuda.get_device_properties(i).total_memory / 2**30
    tag = f"sm_{cap[0]}{cap[1]}"
    sup = tag in arch or any(a.startswith(f"sm_{cap[0]}") and int(a[3:]) <= int(tag[3:]) for a in arch)
    try:
        x = torch.randn(1500, 1500, device=f"cuda:{i}")
        y = (x @ x).sum().item()
        torch.cuda.synchronize(i)
        res = "FUNZIONA"
        ok_dev.append(i)
    except Exception as e:  # noqa: BLE001
        res = "NON FUNZIONA -> " + str(e).splitlines()[0][:120]
    print(f"cuda:{i}  {name}  ({mem:.1f} GB, {tag})  build compatibile: {'si' if sup else 'NO'}  |  calcolo: {res}")

if plan_ok:
    titolo("5. Cosa decide 'Più GPU'")
    try:
        cfg = gpu_routes.load_cfg()
        print("attivo:", cfg["enabled"], "| dividi conversione:", cfg.get("split_convert"),
              "| YuE2 entrambe:", cfg.get("song_both"))
        plan = gpu_routes._plan()
        if plan:
            print("conversione su cuda:%s | separazione su cuda:%s | schede che aiutano: %s"
                  % (plan["convert"], plan["separate"], plan.get("others")))
            print("schede che lavorano insieme sulla conversione:", gpu_routes.gpu_workers())
            print("YuE2 (CUDA_VISIBLE_DEVICES):", gpu_routes.gpu_song_env().get("CUDA_VISIBLE_DEVICES"))
        else:
            print("Piano NON attivo: 'Più GPU' e' spento, oppure torch vede meno di 2 schede,")
            print("oppure gli indici non coincidono con nvidia-smi (guarda i messaggi [gpu] qui sopra).")
    except Exception as e:  # noqa: BLE001
        print("errore:", type(e).__name__, e)

titolo("6. Verdetto")
n = torch.cuda.device_count()
if n < 2:
    print("PyTorch vede una sola scheda: controlla driver e CUDA_VISIBLE_DEVICES.")
elif len(ok_dev) < 2:
    bad = [i for i in range(n) if i not in ok_dev]
    print(f"Le schede {bad} NON riescono a calcolare con questa PyTorch: per questo non vengono usate.")
    print("Serve una build di PyTorch che includa l'architettura di TUTTE le schede (vedi riga 'architetture').")
else:
    print("Entrambe le schede calcolano con questa PyTorch.")
    print("Se non lavorano insieme, il motivo e' nelle impostazioni (punto 5) o nel tipo di lavoro:")
    print(" - la divisione vale per la CONVERSIONE RVC di voci lunghe (> ~30 s), non per Seed-VC;")
    print(" - la generazione di canzoni (YuE2) usa sempre UNA scheda sola.")

titolo("7. Ultime righe [gpu] del registro dell'app")
log = HERE / "storage" / "app.log"
if log.exists():
    righe = [l.rstrip() for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if "[gpu]" in l]
    print("\n".join(righe[-12:]) or "(nessuna riga [gpu])")
else:
    print("storage\\app.log non trovato (se l'app e' stata avviata da terminale, i messaggi sono li')")
