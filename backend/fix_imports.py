"""
Sistema in automatico gli import rotti nei file vendorizzati di RVC.
Eseguilo dalla cartella backend:   venv\\Scripts\\python fix_imports.py
Fa un backup .bak di ogni file che modifica.
"""
import re
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
PIPE = BASE / "pipeline"
INFER = PIPE / "infer_module"

# 1) infer_module deve essere un pacchetto
if INFER.exists():
    init = INFER / "__init__.py"
    if not init.exists():
        init.write_text("", encoding="utf-8")
        print("creato", init)
else:
    print("ATTENZIONE: manca la cartella", INFER)

# 2) import relativi dentro infer_module
REPLACEMENTS = [
    (r"from\s+infer\.lib\.infer_pack\.(\w+)\s+import", r"from .\1 import"),
    (r"from\s+infer\.module\.(\w+)\s+import", r"from .\1 import"),
    (r"from\s+infer\.lib\.infer_pack\s+import", "from . import"),
    (r"from\s+infer\.module\s+import", "from . import"),
]
if INFER.exists():
    for f in sorted(INFER.glob("*.py")):
        text = f.read_text(encoding="utf-8")
        new = text
        for pat, rep in REPLACEMENTS:
            new = re.sub(pat, rep, new)
        if new != text:
            shutil.copy(f, f.with_suffix(".py.bak"))
            f.write_text(new, encoding="utf-8")
            print("corretto", f.name)

# 3) rmvpe.py: via la dipendenza da configs.config
rm = PIPE / "rmvpe.py"
if rm.exists():
    text = rm.read_text(encoding="utf-8")
    pat = re.compile(
        r"        if device is None:\n            from configs\.config import infer_device, infer_dtype.*?"
        r"        else:\n            is_half = False\n",
        re.DOTALL,
    )
    repl = (
        "        if device is None:\n"
        "            device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n"
        "        if not str(device).startswith(\"cuda\"):\n"
        "            is_half = False\n"
    )
    new, n = pat.subn(repl, text)
    if n:
        shutil.copy(rm, rm.with_suffix(".py.bak"))
        rm.write_text(new, encoding="utf-8")
        print("corretto rmvpe.py")
    else:
        print("rmvpe.py: blocco configs.config non trovato (forse già corretto)")

# 4) cosa resta da sistemare a mano
print("\nImport sospetti rimasti:")
left = 0
for f in sorted(INFER.glob("*.py")) if INFER.exists() else []:
    for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"\s*(from|import)\s+(infer|lib|configs|rvc)\b", line):
            print(f"  {f.name}:{i}: {line.strip()}")
            left += 1
if not left:
    print("  nessuno")
