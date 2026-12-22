"""
Copertine dei brani: artwork generato e inserito dentro il file esportato.

L'app disegna la copertina (gradiente unico, iniziali, vinile, onda) partendo
dal nome del brano: la stessa immagine che si vede nella lista finisce anche
dentro l'MP3/WAV/FLAC esportato, cosi' Esplora File e i lettori musicali la
mostrano. Se il formato non riesce a incastrare l'immagine, la copertina
viene comunque salvata a fianco del brano come file .jpg.

Nessuna operazione di questo modulo blocca mai l'esportazione: se qualcosa
fallisce, il brano resta valido e senza immagine.
"""
from __future__ import annotations

import base64
import io
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path


class CoverCancelled(Exception):
    pass


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CoverCancelled()


def _write_bytes_cancellable(path: Path, data: bytes, cancel_event=None) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as temp:
            temp_path = Path(temp.name)
            for start in range(0, len(data), 1024 * 1024):
                _check_cancel(cancel_event)
                temp.write(data[start:start + 1024 * 1024])
        _check_cancel(cancel_event)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _copy_file_cancellable(source: Path, destination: Path, cancel_event=None) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            with source.open("rb") as src:
                while True:
                    _check_cancel(cancel_event)
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    temp.write(chunk)
        _check_cancel(cancel_event)
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


# --------------------------------------------------------------- hash (identico a quello del frontend)
def hash32(s: str) -> int:
    """Stesso calcolo della funzione hash() del frontend: cosi' la copertina
    mostrata nella lista e quella dentro il file hanno gli stessi colori."""
    h = 0
    for ch in str(s):
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h


def palette(seed: str):
    """Tre colori (h, s, l) e l'angolo di rotazione del vinile."""
    s = str(seed or "bb")
    h = hash32(s) % 360
    h2 = (h + 34 + (hash32(s + "x") % 76)) % 360
    h3 = (h + 190 + (hash32(s + "y") % 40)) % 360
    rot = (hash32(s + "z") % 60) - 30
    return (h, 78, 58), (h2, 84, 47), (h3, 62, 22), rot


def initials(text: str) -> str:
    words = [w for w in str(text or "").strip().split() if w]
    if not words:
        return "♪"
    return "".join(w[0] for w in words)[:2].upper()


def _hsl_to_rgb(h: float, s: float, l: float):
    import colorsys

    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, l / 100.0, s / 100.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size: int):
    """Un carattere scuro e tondo; se manca, si usa quello di sistema."""
    from PIL import ImageFont

    for name in ("seguibl.ttf", "segoeuib.ttf", "seguisb.ttf", "arialbd.ttf", "verdanab.ttf"):
        for folder in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu"):
            p = Path(folder) / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except Exception:  # noqa: BLE001
                    pass
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def render(seed: str, text: str, size: int = 512) -> bytes:
    """Disegna la copertina e restituisce un PNG (byte)."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    c1, c2, c3, rot = palette(seed)
    col1, col2, col3 = (_hsl_to_rgb(*c) for c in (c1, c2, c3))

    # sfondo: gradiente diagonale a tre toni
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    t = ((xx + yy) / (2.0 * size)).clip(0, 1)
    a1 = np.array(col1, dtype=np.float32)
    a2 = np.array(col2, dtype=np.float32)
    a3 = np.array(col3, dtype=np.float32)
    mid = (t <= 0.48)
    k = np.where(mid, t / 0.48, (t - 0.48) / 0.52)
    base = np.where(mid[..., None], a1 + (a2 - a1) * k[..., None], a2 + (a3 - a2) * k[..., None])

    # bagliore radiale in alto a sinistra
    cx, cy, r = 0.24 * size, 0.16 * size, 0.95 * size
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)
    glow = np.clip(1.0 - dist, 0, 1) ** 1.6 * 0.48
    img_arr = base + (255.0 - base) * glow[..., None]
    img = Image.fromarray(img_arr.clip(0, 255).astype("uint8"), "RGB").convert("RGBA")

    # disco in basso a destra: richiama un vinile
    over = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    vx, vy, vr = 0.76 * size, 0.78 * size, 0.30 * size
    d.ellipse([vx - vr, vy - vr, vx + vr, vy + vr], fill=(0, 0, 0, 40))
    d.ellipse([vx - vr * 0.8, vy - vr * 0.8, vx + vr * 0.8, vy + vr * 0.8], outline=(255, 255, 255, 40), width=max(2, int(size * 0.016)))
    d.ellipse([vx - vr * 0.57, vy - vr * 0.57, vx + vr * 0.57, vy + vr * 0.57], outline=(255, 255, 255, 30), width=max(1, int(size * 0.011)))
    d.ellipse([vx - vr * 0.2, vy - vr * 0.2, vx + vr * 0.2, vy + vr * 0.2], fill=(255, 255, 255, 40))
    over = over.rotate(rot, resample=Image.BICUBIC, center=(vx, vy))
    img = Image.alpha_composite(img, over)

    # onda stilizzata in basso a sinistra
    over = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    heights = [8, 16, 8, 16, 8]
    lw = max(2, int(size * 0.022))
    for i, hh in enumerate(heights):
        x0 = 0.08 * size + i * 0.08 * size
        h = hh / 100.0 * size
        d.line([(x0, 0.74 * size), (x0, 0.74 * size - h)], fill=(255, 255, 255, 56), width=lw)
        d.ellipse([x0 - lw / 2, 0.74 * size - h - lw / 2, x0 + lw / 2, 0.74 * size - h + lw / 2], fill=(255, 255, 255, 56))
    img = Image.alpha_composite(img, over)

    # bagliore diagonale
    over = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    d.polygon([(-0.1 * size, 0.7 * size), (0.6 * size, -0.1 * size), (0.92 * size, -0.1 * size), (0.22 * size, 1.1 * size)],
              fill=(255, 255, 255, 34))
    img = Image.alpha_composite(img, over)

    # bordo arrotondato
    over = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    d.rounded_rectangle([1, 1, size - 2, size - 2], radius=int(size * 0.06), outline=(255, 255, 255, 46), width=max(1, int(size * 0.014)))
    img = Image.alpha_composite(img, over)

    # iniziali
    txt = initials(text)
    font = _font(int(size * 0.34))
    d = ImageDraw.Draw(img)
    try:
        bbox = d.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text((size / 2 - tw / 2 - bbox[0], size * 0.47 - th / 2 - bbox[1]), txt, font=font, fill=(255, 255, 255, 245),
               stroke_width=max(1, int(size * 0.008)), stroke_fill=(0, 0, 0, 90))
    except Exception:  # noqa: BLE001
        pass

    out = io.BytesIO()
    img.convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue()


# --------------------------------------------------------------- inserimento nei file
def _syncsafe(n: int) -> bytes:
    return bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])


def _id3v2(png: bytes, title: str, artist: str) -> bytes:
    """Tag ID3v2.3 con la copertina (APIC), il titolo e l'artista."""

    def frame(fid: bytes, body: bytes) -> bytes:
        return fid + struct.pack(">I", len(body)) + b"\x00\x00" + body

    apic = frame(b"APIC", b"image/png\x00\x03" + (title or "Cover").encode("latin-1", "replace") + b"\x00" + png)
    frames = apic
    if title:
        frames += frame(b"TIT2", b"\x00" + title.encode("latin-1", "replace"))
    if artist:
        frames += frame(b"TPE1", b"\x00" + artist.encode("latin-1", "replace"))
    pad = b"\x00" * 512
    body = frames + pad
    return b"ID3" + b"\x03\x00" + b"\x00" + _syncsafe(len(body)) + body


def _riff_chunk(cid: bytes, payload: bytes) -> bytes:
    """Un chunk RIFF: nome di 4 caratteri + dimensione + dati (allineati a 2 byte)."""
    if len(payload) % 2:
        payload += b"\x00"
    return cid + struct.pack("<I", len(payload)) + payload


def _riff_info(title: str, artist: str) -> bytes:
    """Chunk LIST/INFO: e' quello che legge Esplora File per titolo e artista."""

    def sub(fid: bytes, text: str) -> bytes:
        b = text.encode("utf-8", "replace") + b"\x00"
        if len(b) % 2:
            b += b"\x00"
        return fid + struct.pack("<I", len(b)) + b

    return _riff_chunk(b"LIST", b"INFO" + sub(b"INAM", title) + sub(b"IART", artist))


def _embed_wav(path: Path, png: bytes, title: str, artist: str, cancel_event=None) -> bool:
    _check_cancel(cancel_event)
    data = path.read_bytes()
    _check_cancel(cancel_event)
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False
    # si inserisce dopo il chunk 'fmt ' (i parser vogliono il formato per primo)
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        try:
            csize = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        except Exception:  # noqa: BLE001
            break
        end = pos + 8 + csize + (csize % 2)
        if cid == b"fmt ":
            pos = end
            break
        pos = end
    tag = _riff_chunk(b"id3 ", _id3v2(png, title, artist))
    info = _riff_info(title, artist)
    new = data[:pos] + tag + info + data[pos:]
    # la dimensione RIFF va aggiornata
    new = new[:4] + struct.pack("<I", len(new) - 8) + new[8:]
    _write_bytes_cancellable(path, new, cancel_event)
    return True


def _embed_mp3(path: Path, png: bytes, title: str, artist: str, cancel_event=None) -> bool:
    from pipeline.mix import find_ffmpeg

    ff = find_ffmpeg()
    if not ff:
        return False
    _check_cancel(cancel_event)
    with tempfile.TemporaryDirectory() as td:
        img = Path(td) / "cover.png"
        img.write_bytes(png)
        out = Path(td) / "out.mp3"
        cmd = [ff, "-y", "-loglevel", "error", "-i", str(path), "-i", str(img),
               "-map", "0:a", "-map", "1:v", "-c:v", "copy", "-id3v2_version", "3",
               "-metadata", f"title={title}", "-metadata", f"artist={artist}",
               "-metadata:s:v", "title=Album cover", "-metadata:s:v", "comment=Cover (front)",
               str(out)]
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        with tempfile.TemporaryFile() as error_log:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=error_log, **kw)
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise CoverCancelled()
                time.sleep(0.1)
            error_log.seek(0)
            stderr = error_log.read()
        if proc.returncode != 0 or not out.exists():
            if stderr:
                print("[coverart] ffmpeg non ha incorporato la copertina:", stderr.decode("utf-8", errors="replace")[-500:])
            return False
        _check_cancel(cancel_event)
        _copy_file_cancellable(out, path, cancel_event)
    return True


def _embed_flac(path: Path, png: bytes, title: str, artist: str, cancel_event=None) -> bool:
    """Inserisce un blocco PICTURE (e i commenti) nel FLAC."""
    from PIL import Image

    _check_cancel(cancel_event)
    try:
        with Image.open(io.BytesIO(png)) as im:
            w, h = im.size
            mime = "image/png"
    except Exception:  # noqa: BLE001
        w = h = 0
        mime = "image/png"
    desc = (title or "Cover").encode("utf-8", "replace")
    pic = struct.pack(">I", 3)                      # tipo: copertina frontale
    pic += struct.pack(">I", len(mime)) + mime.encode()
    pic += struct.pack(">I", len(desc)) + desc
    pic += struct.pack(">IIII", w, h, 24, 0)        # larghezza, altezza, profondita', colori
    pic += struct.pack(">I", len(png)) + png
    b64 = base64.b64encode(pic).decode()

    vendor = b"BlackBone AI"
    comments = [f"TITLE={title}", f"ARTIST={artist}", f"METADATA_BLOCK_PICTURE={b64}"]
    vlen = len(vendor)
    clen = 0
    body = b""
    for c in comments:
        cb = c.encode("utf-8", "replace")
        body += struct.pack("<I", len(cb)) + cb
        clen += len(cb)
    vorbis = struct.pack("<I", vlen) + vendor + struct.pack("<I", 4) + struct.pack("<I", clen) + body

    blocks = b"\x04" + struct.pack(">I", len(vorbis))[1:] + vorbis   # tipo 4 = VORBIS_COMMENT
    picblock = b"\x06" + struct.pack(">I", len(pic))[1:] + pic       # tipo 6 = PICTURE
    # i blocchi metadata devono stare prima dei frame audio; il primo deve essere STREAMINFO
    data = path.read_bytes()
    if data[:4] != b"fLaC":
        return False
    pos = 4
    first = True
    out = bytearray(data[:4])
    while pos + 4 <= len(data):
        head = data[pos]
        last = head & 0x80
        btype = head & 0x7F
        blen = int.from_bytes(data[pos + 1:pos + 4], "big")
        body_bytes = data[pos + 4:pos + 4 + blen]
        out += bytes([head]) + data[pos + 1:pos + 4] + body_bytes
        pos += 4 + blen
        if first and btype == 0:
            out += blocks + picblock
        first = False
        if last:
            break
    out += data[pos:]
    _write_bytes_cancellable(path, bytes(out), cancel_event)
    return True


def sidecar(path: Path, png: bytes) -> Path | None:
    """Salva la copertina a fianco del brano (nome.jpg)."""
    try:
        from PIL import Image

        jpg = path.with_suffix(".jpg")
        with Image.open(io.BytesIO(png)) as im:
            im.convert("RGB").save(jpg, format="JPEG", quality=92)
        return jpg
    except Exception:  # noqa: BLE001
        return None


def decorate(
    path: Path | str,
    seed: str,
    text: str,
    title: str = "",
    artist: str = "BlackBone AI",
    cancel_event=None,
    png: bytes | None = None,
) -> dict:
    """Mette la copertina dentro il file esportato (e, se non si puo', a fianco).

    png: immagine gia' pronta (copertina vera da Spotify ecc.); se manca la disegna render().
    """
    _check_cancel(cancel_event)
    p = Path(path)
    res = {"ok": False, "embedded": False, "sidecar": ""}
    if not p.exists():
        return res
    try:
        if png is None:  # senza copertina vera si disegna quella generata
            png = render(seed, text, 512)
        _check_cancel(cancel_event)
    except CoverCancelled:
        raise
    except Exception:  # noqa: BLE001
        return res
    ttl = (title or text or p.stem).strip()
    ext = p.suffix.lower()
    try:
        if ext == ".mp3":
            res["embedded"] = _embed_mp3(p, png, ttl, artist, cancel_event)
        elif ext == ".wav":
            _check_cancel(cancel_event)
            res["embedded"] = _embed_wav(p, png, ttl, artist, cancel_event)
        elif ext == ".flac":
            _check_cancel(cancel_event)
            res["embedded"] = _embed_flac(p, png, ttl, artist, cancel_event)
        _check_cancel(cancel_event)
    except CoverCancelled:
        raise
    except Exception:  # noqa: BLE001
        res["embedded"] = False
    if not res["embedded"]:
        try:
            _check_cancel(cancel_event)
            jpg = sidecar(p, png)
            _check_cancel(cancel_event)
            res["sidecar"] = str(jpg) if jpg else ""
        except CoverCancelled:
            raise
        except Exception:  # noqa: BLE001
            pass
    res["ok"] = True
    return res
