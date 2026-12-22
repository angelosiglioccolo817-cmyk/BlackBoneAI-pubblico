"""Logo BlackBone bruciato nei video MP4 scaricati (Conversione AI e Musica).

Stesso marchio dell'overlay OBS: anello di 56 barre radiali, cerchio sottile
e 7 barre centrali, monocromatico. A differenza del PNG fermo, qui il logo
e' ANIMATO a tempo di musica: si misura il livello dell'audio del video
frame per frame e le barre si allungano e rimbalzano col ritmo, come
nell'overlay dal vivo. Il logo animato viene generato come MOV con alfa
(qtrle: un WebM/VP9 perderebbe il canale alfa e lascerebbe un riquadro
nero dietro il logo) e incollato in basso a destra con ffmpeg. Se l'audio
manca o la generazione fallisce si ricade sul logo statico (il download
non deve mai fallire).
"""
import math
import shutil
import subprocess
import uuid
from pathlib import Path

try:
    from config import OVERLAY_VIDEOS_DIR
except Exception:  # noqa: BLE001
    OVERLAY_VIDEOS_DIR = Path(__file__).resolve().parent / "storage" / "overlay-videos"

LOGO_H = [11, 19, 27, 33, 23, 16, 9]
_PATTERN = [abs(math.sin(i * 0.55) * math.sin(i * 0.13 + 1.7)) * 0.7 + 0.3 for i in range(56)]


def _rgb(color: str):
    return (20, 20, 28) if color == "black" else (255, 255, 255)


def logo_png(size: int = 180, color: str = "white") -> Path:
    """PNG trasparente del logo fermo (cache su disco, sovracampionato 2x)."""
    from PIL import Image, ImageDraw
    OVERLAY_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    p = OVERLAY_VIDEOS_DIR / f"logo-{size}-{color}.png"
    if p.exists():
        return p
    D = size * 2  # sovracampiona: resta nitido anche su video grandi
    img = Image.new("RGBA", (D, D), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    rgb = _rgb(color)
    cx = cy = D / 2
    base_r = D * 0.345
    for i in range(56):
        ang = (i / 56) * 2 * math.pi - math.pi / 2
        lvl = _PATTERN[i]
        ln = D * (0.02 + 0.115 * lvl * 0.8)
        r0 = base_r + D * 0.027
        dr.line([cx + math.cos(ang) * r0, cy + math.sin(ang) * r0,
                 cx + math.cos(ang) * (r0 + ln), cy + math.sin(ang) * (r0 + ln)],
                fill=rgb + (int(255 * (0.4 + 0.55 * lvl)),), width=max(2, int(D * 0.012)))
    dr.ellipse([cx - base_r, cy - base_r, cx + base_r, cy + base_r],
               outline=rgb + (235,), width=max(2, int(D * 0.008)))
    box_w, box_h = D * 0.40, D * 0.27
    slot = box_w / 7
    bar_w = slot * 0.58
    for i in range(7):
        h = box_h * (LOGO_H[i] / 33)
        x0 = cx - box_w / 2 + i * slot + (slot - bar_w) / 2
        dr.rounded_rectangle([x0, cy - h / 2, x0 + bar_w, cy + h / 2],
                             radius=bar_w / 2, fill=rgb + (242,))
    img.save(p)
    return p


def _find_ffmpeg():
    try:
        from pipeline.mix import find_ffmpeg
        ff = find_ffmpeg()
        if ff:
            return ff
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg")


def _probe_info(probe: Path, src: Path) -> dict:
    info = {"height": 1080, "fps": 25.0, "duration": 0.0}
    try:
        r = subprocess.run([str(probe), "-v", "error", "-show_streams", "-show_format",
                            "-of", "json", str(src)],
                           capture_output=True, text=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        import json
        d = json.loads(r.stdout or "{}")
        v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
        if v.get("height"):
            info["height"] = int(v["height"])
        for key in ("avg_frame_rate", "r_frame_rate"):
            raw = str(v.get(key) or "")
            if "/" in raw:
                num, den = raw.split("/", 1)
                if float(den or 0) > 0:
                    info["fps"] = float(num) / float(den)
                    break
        dur = float(d.get("format", {}).get("duration") or v.get("duration") or 0)
        info["duration"] = dur if dur > 0 else 0.0
    except Exception:  # noqa: BLE001
        pass
    return info


def _audio_levels(src: Path, ff, fps: float) -> list[float] | None:
    """Livello RMS per frame dell'audio del video, normalizzato e ammorbidito
    (attacco veloce, rilascio lento): e' il "tempo" che muove le barre."""
    import numpy as np
    OVERLAY_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    wav = OVERLAY_VIDEOS_DIR / f".anim-{uuid.uuid4().hex[:10]}.wav"
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
    try:
        r = subprocess.run([str(ff), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                            "-vn", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(wav)],
                           capture_output=True, timeout=600, **kw)
        if r.returncode != 0 or not wav.exists() or wav.stat().st_size <= 1024:
            return None
        import soundfile as sf
        data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        x = np.asarray(data, dtype=np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if len(x) == 0:
            return None
        hop = max(1, int(round(sr / max(1.0, fps))))
        n = int(math.ceil(len(x) / hop))
        rms = np.empty(n, dtype=np.float64)
        for f in range(n):
            seg = x[f * hop:(f + 1) * hop]
            rms[f] = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        ref = float(np.percentile(rms, 97)) if n else 0.0
        if ref <= 1e-6:  # silenzio totale: barre ferme al minimo, ma il video ha comunque l'audio
            return None
        norm = np.clip(rms / ref, 0.0, 1.0)
        out: list[float] = []
        env = 0.0
        for v in norm:
            env = env + (float(v) - env) * 0.7 if float(v) > env else env * 0.85
            out.append(env)
        return out
    except Exception:  # noqa: BLE001
        return None
    finally:
        wav.unlink(missing_ok=True)


def _base_logo(D: int, color: str):
    """Cerchio statico: le barre (esterne e centrali) si ridisegnano a ogni frame."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (D, D), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    rgb = _rgb(color)
    cx = cy = D / 2
    base_r = D * 0.345
    dr.ellipse([cx - base_r, cy - base_r, cx + base_r, cy + base_r],
               outline=rgb + (235,), width=max(2, int(D * 0.008)))
    return img


def _draw_frame(base, level: float, t: float, color: str):
    from PIL import ImageDraw
    D = base.size[0]
    img = base.copy()
    dr = ImageDraw.Draw(img)
    rgb = _rgb(color)
    cx = cy = D / 2
    base_r = D * 0.345
    r0 = base_r + D * 0.027
    width = max(2, int(D * 0.012))
    eff = 0.15 + 0.85 * float(level)
    for i in range(56):
        ang = (i / 56) * 2 * math.pi - math.pi / 2
        lvl = min(1.25, _PATTERN[i] * eff * (0.85 + 0.15 * math.sin(t * 3.0 + i * 0.7)))
        ln = D * (0.02 + 0.115 * lvl * 0.8)
        alpha = int(max(0, min(255, 255 * (0.4 + 0.55 * lvl))))
        ca, sa = math.cos(ang), math.sin(ang)
        dr.line([cx + ca * r0, cy + sa * r0, cx + ca * (r0 + ln), cy + sa * (r0 + ln)],
                fill=rgb + (alpha,), width=width)
    box_w, box_h = D * 0.40, D * 0.27
    slot = box_w / 7
    bar_w = slot * 0.58
    bounce = 0.55 + 0.6 * float(level)
    for i in range(7):
        h = box_h * (LOGO_H[i] / 33) * bounce * (0.92 + 0.08 * math.sin(t * 4.0 + i * 1.3))
        h = min(h, box_h * 1.18)
        x0 = cx - box_w / 2 + i * slot + (slot - bar_w) / 2
        dr.rounded_rectangle([x0, cy - h / 2, x0 + bar_w, cy + h / 2],
                             radius=bar_w / 2, fill=rgb + (242,))
    return img


def _animated_logo(src: Path, ff, size: int, color: str, fps: float) -> Path | None:
    """MOV con alfa (qtrle) del logo che pulsa coi livelli audio di `src` (o None)."""
    levels = _audio_levels(src, ff, fps)
    if not levels:
        return None
    OVERLAY_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    dest = OVERLAY_VIDEOS_DIR / f"anim-{uuid.uuid4().hex[:10]}-{size}-{color}.mov"
    D = size * 2
    base = _base_logo(D, color)
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
    try:
        proc = subprocess.Popen(
            [str(ff), "-hide_banner", "-loglevel", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{D}x{D}", "-r", str(fps), "-i", "-",
             "-an", "-c:v", "qtrle", "-pix_fmt", "argb", str(dest)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
        assert proc.stdin is not None
        for idx, lev in enumerate(levels):
            proc.stdin.write(_draw_frame(base, lev, idx / fps, color).tobytes())
        proc.stdin.close()
        if proc.wait() != 0 or not dest.exists() or dest.stat().st_size <= 1024:
            dest.unlink(missing_ok=True)
            return None
        return dest
    except Exception:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        return None


def burn_logo(src, out, size: int = 240, pos: str = "br", color: str = "white",
              ff=None, timeout: int = 1800) -> bool:
    """Scrive in `out` (MP4/H.264) una copia di `src` col logo ANIMATO a tempo
    in basso (se l'audio esiste; altrimenti logo fermo).

    Ritorna False se ffmpeg o il PIL mancano o la codifica fallisce:
    il chiamante tiene il video senza logo, il download non deve fallire."""
    src, out = Path(src), Path(out)
    if not src.exists():
        return False
    ff = ff or _find_ffmpeg()
    if not ff:
        return False
    try:
        size = max(80, min(420, int(size)))
    except (TypeError, ValueError):
        size = 240
    color = "black" if color == "black" else "white"
    pos = pos if pos in ("br", "bl", "tr", "tl") else "br"
    probe = Path(ff).with_name("ffprobe.exe" if Path(ff).name.lower().endswith(".exe") else "ffprobe")
    if not probe.exists():
        probe = Path(shutil.which("ffprobe") or "")
    info = _probe_info(probe, src) if str(probe) and probe.exists() else {"height": 1080, "fps": 25.0}
    out_h = int(info.get("height") or 1080)
    fps = min(30.0, max(12.0, float(info.get("fps") or 25.0)))
    logo_d = max(48, min(out_h // 2, round(size * out_h / 1080)))
    m = max(6, round(24 * out_h / 1080))
    x = m if pos in ("bl", "tl") else f"W-w-{m}"
    y = m if pos in ("tr", "tl") else f"H-h-{m}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    fc = f"[1:v]scale={logo_d}:{logo_d}[logo];[0:v:0][logo]overlay={x}:{y}:format=auto[v]"
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}

    def run(logo_path, audio_args):
        try:
            r = subprocess.run([str(ff), "-hide_banner", "-loglevel", "error", "-y",
                                "-i", str(src), "-i", str(logo_path),
                                "-filter_complex", fc, "-map", "[v]", "-map", "0:a?",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                                "-pix_fmt", "yuv420p", "-tag:v", "avc1",
                                *audio_args, "-movflags", "+faststart", str(out)],
                               capture_output=True, timeout=timeout, **kw)
            return r.returncode == 0 and out.exists() and out.stat().st_size > 4096
        except Exception:  # noqa: BLE001
            return False

    anim = None
    try:
        try:
            anim = _animated_logo(src, ff, size, color, fps)
        except Exception:  # noqa: BLE001
            anim = None
        logo = anim if anim is not None else logo_png(size, color)
        if run(logo, ["-c:a", "copy"]):
            return True
        out.unlink(missing_ok=True)
        return run(logo, ["-c:a", "aac", "-b:a", "160k"])
    except Exception:  # noqa: BLE001
        return False
    finally:
        if anim is not None:
            Path(anim).unlink(missing_ok=True)
