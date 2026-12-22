import os
import sys
import json
from pathlib import Path

if len(sys.argv) < 5:
    sys.exit(1)

input_path = sys.argv[1]
out_dir = sys.argv[2]
kind = sys.argv[3]
gpu_id = sys.argv[4]

os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

BACKEND_DIR = Path(__file__).resolve().parent.parent
# Usa venv principale
MAIN_VENV_LIB_WIN = BACKEND_DIR.parent / "venv" / "Lib" / "site-packages"
MAIN_VENV_LIB = BACKEND_DIR.parent / "venv" / "lib" / "site-packages"
BACK_VENV_LIB = BACKEND_DIR / "venv" / "Lib" / "site-packages"
# Metti venv principale PRIMA
for p in [MAIN_VENV_LIB_WIN, MAIN_VENV_LIB]:
    if p.exists():
        if str(p) in sys.path:
            sys.path.remove(str(p))
        sys.path.insert(0, str(p))
sys.path.insert(0, str(BACKEND_DIR))
for p in [BACK_VENV_LIB]:
    if p.exists():
        if str(p) in sys.path:
            sys.path.remove(str(p))
        sys.path.append(str(p))

import torch

try:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass

from audio_separator.separator import Separator
from pipeline.model_cache import audio_separator_model_dir

out_p = Path(out_dir)
out_p.mkdir(parents=True, exist_ok=True)

if kind == "bs":
    model_name = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
elif kind == "mel":
    model_name = "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"
else:
    sys.exit(2)

sep = Separator(model_file_dir=str(audio_separator_model_dir()), output_dir=str(out_p))

try:
    sep.load_model(model_filename=model_name)
except Exception:
    models = sep.list_supported_model_files()
    cand = None
    for m in models:
        name = m.get("filename") if isinstance(m, dict) else getattr(m, "filename", "")
        if not name:
            continue
        nl = str(name).lower()
        mf = model_name.lower()
        if "bs" in mf and "bs" in nl and "roform" in nl:
            cand = name
            break
        if "mel" in mf and "mel" in nl and "roform" in nl:
            cand = name
            break
        if "roform" in nl and cand is None:
            cand = name
    if cand:
        sep.load_model(model_filename=cand)
    else:
        raise

files = sep.separate(str(input_path))

res = []
for f in files or []:
    p = Path(f)
    if not p.is_absolute():
        p = out_p / p.name
    if p.suffix.lower() == ".wav" and p.exists():
        res.append(str(p))

if len(res) < 2:
    res = [str(x) for x in out_p.glob("*.wav") if x.is_file()]

done = out_p / "_done.json"
done.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res))
