"""
Accesso dal telefono (o da un altro dispositivo) tramite Tailscale / rete di casa.

- Disattivato di default: il server ascolta solo su 127.0.0.1.
- Se attivato (e l'app riavviata) ascolta su tutte le interfacce, ma accetta SOLO indirizzi Tailscale (100.64.0.0/10,
  fd7a:115c:a1e0::/48) e della rete locale; qualunque altro indirizzo e' rifiutato.
- Chi non sta sul PC deve inserire un PIN (generato qui e mostrato solo nell'app sul PC). Dopo il PIN riceve un cookie.
- I tentativi di PIN sono limitati (blocco temporaneo), il PIN e il cookie si invalidano rigenerando il PIN.
Modulo di Python puro, senza dipendenze: si prova da solo.
"""
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path

TAILSCALE_V4 = ipaddress.ip_network("100.64.0.0/10")
TAILSCALE_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
COOKIE = "bb_auth"
_LAN_V4 = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")]
_ULA_V6 = ipaddress.ip_network("fc00::/7")
MAX_FAILS = 5            # tentativi sbagliati per indirizzo...
WINDOW_S = 600           # ...in questa finestra, poi blocco per LOCK_S
LOCK_S = 600
GLOBAL_MAX_FAILS = 25


def read_enabled(path: Path) -> bool:
    """Lettura veloce all'avvio (config.py), prima di creare il server."""
    try:
        return bool(json.loads(Path(path).read_text(encoding="utf-8")).get("enabled"))
    except (OSError, ValueError):
        return False


def _norm(ip: str) -> str:
    ip = (ip or "").strip()
    if ip.startswith("::ffff:"):
        ip = ip[7:]
    return ip.split("%")[0]


def is_loopback(ip: str) -> bool:
    ip = _norm(ip)
    if ip in ("testclient", "localhost", ""):
        return True
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False


def is_tailscale(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(_norm(ip))
    except ValueError:
        return False
    return a in TAILSCALE_V4 if a.version == 4 else a in TAILSCALE_V6


def is_lan(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(_norm(ip))
    except ValueError:
        return False
    if a.version == 4:
        return any(a in n for n in _LAN_V4)
    return a.is_link_local or a in _ULA_V6


def local_addresses() -> list[str]:
    """Indirizzi IPv4 di questo PC (Tailscale compreso)."""
    found: list[str] = []
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            found.append(ip)
    except OSError:
        pass
    try:  # trucco UDP: nessun pacchetto parte, serve solo a sapere quale interfaccia esce
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        found.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    ts = tailscale_ip()
    if ts:
        found.insert(0, ts)
    out = []
    for ip in found:
        if ip and ip not in out and not ip.startswith("127.") and not ip.startswith("169.254."):
            out.append(ip)
    return out


def tailscale_ip() -> str | None:
    exes = ["tailscale"]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if base:
            exes.insert(0, str(Path(base) / "Tailscale" / "tailscale.exe"))
    for exe in exes:
        try:
            r = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=4,
                               creationflags=0x08000000 if os.name == "nt" else 0)
            ip = (r.stdout or "").strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""
            if ip and is_tailscale(ip):
                return ip
        except (OSError, subprocess.SubprocessError, IndexError):
            continue
    return None


class RemoteAccess:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._fails: dict[str, list[float]] = {}
        self._locked: dict[str, float] = {}
        self._all_fails: list[float] = []
        self._d = {"enabled": False, "pin": "", "secret": ""}
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                self._d.update({k: d[k] for k in ("enabled", "pin", "secret") if k in d})
        except (OSError, ValueError):
            pass
        changed = False
        if not self._d["secret"]:
            self._d["secret"] = secrets.token_hex(32); changed = True
        if not self._d["pin"]:
            self._d["pin"] = self._new_pin(); changed = True
        if changed:
            self._save()

    @staticmethod
    def _new_pin() -> str:
        return f"{secrets.randbelow(10**6):06d}"

    def _save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._d), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    # ------------------------------------------------------------- stato
    @property
    def enabled(self) -> bool:
        return bool(self._d["enabled"])

    @property
    def pin(self) -> str:
        return self._d["pin"]

    def set_enabled(self, on: bool):
        with self._lock:
            self._d["enabled"] = bool(on)
            self._save()

    def regenerate_pin(self) -> str:
        with self._lock:
            self._d["pin"] = self._new_pin()
            self._save()
            return self._d["pin"]

    def client_allowed(self, ip: str) -> bool:
        return is_loopback(ip) or is_tailscale(ip) or is_lan(ip)

    # ------------------------------------------------------------ autenticazione
    def token(self) -> str:
        return hmac.new(self._d["secret"].encode(), ("bb|" + self._d["pin"]).encode(), hashlib.sha256).hexdigest()

    def check_token(self, tok: str | None) -> bool:
        return bool(tok) and hmac.compare_digest(str(tok), self.token())

    def verify_pin(self, ip: str, pin: str) -> str | None:
        """Ritorna il token se il PIN e' giusto. Solleva PermissionError se l'indirizzo e' bloccato."""
        ip = _norm(ip)
        now = time.time()
        with self._lock:
            if self._locked.get(ip, 0) > now:
                raise PermissionError(f"Troppi tentativi: riprova tra {int(self._locked[ip] - now) // 60 + 1} minuti.")
            self._all_fails = [t for t in self._all_fails if now - t < WINDOW_S]
            if len(self._all_fails) >= GLOBAL_MAX_FAILS:
                raise PermissionError("Troppi tentativi: riprova tra qualche minuto.")
            ok = hmac.compare_digest(str(pin or "").strip(), self._d["pin"])
            if ok:
                self._fails.pop(ip, None)
                return self.token()
            fl = [t for t in self._fails.get(ip, []) if now - t < WINDOW_S] + [now]
            self._fails[ip] = fl
            self._all_fails.append(now)
            if len(fl) >= MAX_FAILS:
                self._locked[ip] = now + LOCK_S
                self._fails.pop(ip, None)
            return None


LOGIN_HTML = """<!doctype html><html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>BlackBone AI</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0a0a0d;color:#efe9e0;font:16px system-ui,sans-serif;padding:20px}
.c{width:min(380px,100%);background:#121118;border:1px solid #292633;border-radius:24px;padding:28px;text-align:center}
h1{margin:0 0 6px;font-size:22px;background:linear-gradient(90deg,#8b5cf6,#ec4899,#fb923c);-webkit-background-clip:text;background-clip:text;color:transparent}
p{color:#9692a0;margin:0 0 20px;font-size:14px;line-height:1.5}
input{width:100%;padding:16px;border-radius:14px;border:1px solid #3a3646;background:#0a0a0d;color:#efe9e0;font-size:26px;letter-spacing:.35em;text-align:center}
button{margin-top:14px;width:100%;padding:15px;border:0;border-radius:14px;background:#efe9e0;color:#17131b;font-size:16px;font-weight:700}
#e{color:#f87171;min-height:22px;margin-top:12px;font-size:14px}
</style></head><body><div class="c"><h1>BlackBone AI</h1>
<p>Inserisci il PIN che trovi nell'app sul computer, in Impostazioni &rarr; Accesso dal telefono.</p>
<form id="f"><input id="p" inputmode="numeric" autocomplete="one-time-code" maxlength="6" placeholder="------" autofocus>
<button>Entra</button><div id="e"></div></form></div>
<script>
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const b=document.querySelector('button');b.disabled=true;
try{const r=await fetch('/remote/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pin:document.getElementById('p').value})});
const j=await r.json().catch(()=>({}));if(r.ok){location.reload();return}document.getElementById('e').textContent=j.detail||'PIN non valido'}
catch(x){document.getElementById('e').textContent='Non riesco a raggiungere il computer'}b.disabled=false};
</script></body></html>"""
