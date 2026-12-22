"""
Funzioni di sicurezza di BlackBone AI (nessuna licenza).

* Ed25519 puro (RFC 8032): firma/verifica del manifest di integrita'.
* DPAPI di Windows: cifra i dati riservati (token, snapshot) legandoli all'utente.
* device_id(): codice del computer.
"""
from __future__ import annotations

import ctypes
import hashlib
import hmac
import os
import socket
import struct
from ctypes import wintypes
from pathlib import Path

# chiavi pubbliche fidate per il manifest di integrita'
TRUSTED_KEYS = [
    "7914e6d1a22aad95bd1846fb236f46664b8042df7d04b9cd590f89a1cd939248",
]

# Ed25519 puro (RFC 8032): serve solo per firmare/verificare le licenze.
# --------------------------------------------------------------------------- #
_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)


def _x_recover(y: int) -> int:
    xx = (y * y - 1) * _inv(_D * y * y + 1)
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_BY = 4 * _inv(5) % _P
_BX = _x_recover(_BY)
_B = (_BX % _P, _BY % _P, 1, (_BX * _BY) % _P)


def _point_add(pt1, pt2):
    x1, y1, z1, t1 = pt1
    x2, y2, z2, t2 = pt2
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = t1 * 2 * _D * t2 % _P
    dd = z1 * 2 * z2 % _P
    e = b - a
    f = dd - c
    g = dd + c
    h = b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _point_double(pt):
    x1, y1, z1, _t1 = pt
    a = x1 * x1 % _P
    b = y1 * y1 % _P
    c = 2 * z1 * z1 % _P
    h = a + b
    e = (h - (x1 + y1) * (x1 + y1)) % _P
    g = a - b
    f = c + g
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _scalar_mult(pt, e: int):
    if e == 0:
        return (0, 1, 1, 0)
    q = _scalar_mult(pt, e // 2)
    q = _point_double(q)
    if e & 1:
        q = _point_add(q, pt)
    return q


def _encode_int(y: int) -> bytes:
    return y.to_bytes(32, "little")


def _encode_point(pt) -> bytes:
    x, y, z, _t = pt
    zi = _inv(z)
    x = x * zi % _P
    y = y * zi % _P
    enc = y | ((x & 1) << 255)
    return enc.to_bytes(32, "little")


def _decode_point(data: bytes):
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little")
    sign = (y >> 255) & 1
    y &= (1 << 255) - 1
    if y >= _P:
        return None
    x = _x_recover(y)
    if x & 1 != sign:
        x = _P - x
    pt = (x, y, 1, x * y % _P)
    if not _is_on_curve(pt):
        return None
    return pt


def _is_on_curve(pt) -> bool:
    x, y, z, t = pt
    return (
        (-x * x + y * y - z * z - _D * t * t) % _P == 0
        and (x * y) % _P == (z * t) % _P
    )


def _clamp(h: bytes) -> int:
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a


def ed25519_public_key(seed: bytes) -> bytes:
    """Chiave pubblica (32 byte) dalla chiave privata (32 byte casuali)."""
    h = _sha512(seed)
    a = _clamp(h)
    return _encode_point(_scalar_mult(_B, a))


def ed25519_sign(message: bytes, seed: bytes) -> bytes:
    """Firma (64 byte) del messaggio con la chiave privata (32 byte)."""
    h = _sha512(seed)
    a = _clamp(h)
    prefix = h[32:]
    r = int.from_bytes(_sha512(prefix + message), "little") % _L
    rp = _encode_point(_scalar_mult(_B, r))
    pub = ed25519_public_key(seed)
    k = int.from_bytes(_sha512(rp + pub + message), "little") % _L
    s = (r + k * a) % _L
    return rp + _encode_int(s)


def ed25519_verify(message: bytes, signature: bytes, public_key: bytes) -> bool:
    """Verifica la firma: True solo se il messaggio e' stato firmato dalla chiave."""
    if len(signature) != 64 or len(public_key) != 32:
        return False
    rp = _decode_point(signature[:32])
    if rp is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    a = _decode_point(public_key)
    if a is None:
        return False
    k = int.from_bytes(_sha512(signature[:32] + public_key + message), "little") % _L
    lhs = _scalar_mult(_B, s)
    rhs = _point_add(rp, _scalar_mult(a, k))
    # confronto per coordinate affini
    x1, y1, z1, _ = lhs
    x2, y2, z2, _ = rhs
    return (x1 * z2 - x2 * z1) % _P == 0 and (y1 * z2 - y2 * z1) % _P == 0


def ed25519_selftest() -> bool:
    """Controllo con il vettore di prova della RFC 8032 (appendice A.1)."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    return ed25519_public_key(seed) == pub and ed25519_sign(b"", seed) == sig and ed25519_verify(b"", sig, pub)


# --------------------------------------------------------------------------- #

# codice macchina: serve a legare la licenza a un computer
# --------------------------------------------------------------------------- #
def machine_guid() -> str:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as k:
            return str(winreg.QueryValueEx(k, "MachineGuid")[0])
    except Exception:  # noqa: BLE001
        return ""


def device_id() -> str:
    """Identificatore del computer (16 caratteri hex)."""
    raw = "|".join([
        machine_guid(),
        socket.gethostname(),
        os.environ.get("USERNAME", ""),
        str(Path.home()),
    ])
    return hashlib.sha256(raw.encode("utf-8", "ignore")).hexdigest()[:16]


def device_label() -> str:
    """Nome leggibile del computer, per il registro delle licenze."""
    try:
        return socket.gethostname() or "PC"
    except Exception:  # noqa: BLE001
        return "PC"


# --------------------------------------------------------------------------- #
# DPAPI di Windows: cifratura legata all'utente e al computer
# --------------------------------------------------------------------------- #
class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes):
    buf = ctypes.create_string_buffer(data, max(1, len(data)))
    blob = _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def dpapi_protect(data: bytes, entropy: bytes = b"") -> bytes:
    """Cifra con DPAPI (scope utente + computer)."""
    if os.name != "nt":
        return b"RAW:" + data
    in_blob, in_buf = _blob(data)
    ent_blob = None
    ent_buf = None
    if entropy:
        ent_blob, ent_buf = _blob(entropy)
    out_blob = _DATA_BLOB()
    ok = ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(in_blob), "BlackBone AI",
        ctypes.byref(ent_blob) if ent_blob else None, None, None, 0x01, ctypes.byref(out_blob)
    )
    if not ok:
        raise OSError(f"CryptProtectData non riuscito (codice {ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(data: bytes, entropy: bytes = b"") -> bytes:
    """Decifra un blocco DPAPI."""
    if data[:4] == b"RAW:":
        return data[4:]
    if os.name != "nt":
        raise OSError("DPAPI disponibile solo su Windows")
    in_blob, in_buf = _blob(data)
    ent_blob = None
    ent_buf = None
    if entropy:
        ent_blob, ent_buf = _blob(entropy)
    out_blob = _DATA_BLOB()
    ok = ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(in_blob), None,
        ctypes.byref(ent_blob) if ent_blob else None, None, None, 0x01, ctypes.byref(out_blob)
    )
    if not ok:
        raise OSError(f"CryptUnprotectData non riuscito (codice {ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out_blob.pbData)


# --------------------------------------------------------------------------- #
# codifica e decodifica della licenza
