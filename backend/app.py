"""
BlackBone AI - avvio come applicazione desktop.

Apre una finestra nativa (WebView2 via pywebview): nessun browser, nessuna scheda.
Il server FastAPI gira in un thread nascosto su 127.0.0.1:8766.
Se pywebview non funziona, ripiega su una finestra "app" di Microsoft Edge; in ultima istanza sul browser.
"""
import json
import logging
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.chdir(BASE)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

STORAGE_DIR = BASE / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
# porta propria del Cover AI: BlackBone Live usa la 8765 e le due app non devono mai incrociarsi
APP_PORT = int(os.environ.get("BLACKBONE_PORT", "8766"))
URL = f"http://127.0.0.1:{APP_PORT}/"
STARTUP_HTML = f"""<!doctype html>
<html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BlackBone AI</title>
<style>
  * {{ box-sizing: border-box }}
  body {{ margin: 0; min-height: 100vh; display: grid; place-items: center; background: #0a0a0d; color: #f4f0fa; font: 16px system-ui, sans-serif }}
  main {{ text-align: center; padding: 32px }}
  h1 {{ font-size: 24px; margin: 0 0 10px }}
  p {{ color: #aaa5b5; margin: 0 }}
  .dot {{ width: 9px; height: 9px; margin: 24px auto 0; border-radius: 50%; background: #a78bfa; animation: pulse 1s infinite alternate }}
  @keyframes pulse {{ to {{ opacity: .25; transform: scale(.7) }} }}
</style>
<main><h1>BlackBone AI</h1><p id="status">Avvio del motore…</p><div class="dot"></div></main>
<script>
const target = {json.dumps(URL)};
let attempts = 0;
async function waitForEngine() {{
  try {{
    await fetch(target + 'health', {{ mode: 'no-cors', cache: 'no-store' }});
    location.replace(target);
  }} catch {{}}
  if (++attempts >= 180) {{
    document.querySelector('#status').textContent = 'Il motore non si è avviato. Controlla storage\\\\app.log.';
    return;
  }}
  setTimeout(waitForEngine, 500);
}}
waitForEngine();
</script></html>"""

# ffmpeg portatile installato dall'installer (serve a Demucs e all'export MP3)
for _ff in (BASE.parent / "tools" / "ffmpeg" / "bin", BASE / "tools" / "ffmpeg" / "bin"):
    if (_ff / "ffmpeg.exe").exists():
        os.environ["PATH"] = str(_ff) + os.pathsep + os.environ.get("PATH", "")
        os.environ["BLACKBONE_FFMPEG"] = str(_ff / "ffmpeg.exe")
        break

LOG_PATH = STORAGE_DIR / "app.log"


# Discord Rich Presence: si avvia in background e non rallenta l'apertura dell'app.
DISCORD_CLIENT_ID = "1567923637232450435"
DISCORD_IMAGE_KEY = "blackbone"


class _DiscordPresence:
    def __init__(self):
        self._stop = threading.Event()
        self._thread = None
        self._rpc = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name="blackbone-discord-presence", daemon=True
        )
        self._thread.start()

    def _run(self):
        # Se Discord non e' aperto, riprova senza bloccare BlackBone AI.
        while not self._stop.is_set():
            rpc = None
            try:
                from pypresence import Presence
                rpc = Presence(DISCORD_CLIENT_ID)
                rpc.connect()
                self._rpc = rpc
                rpc.update(
                    details="Using BlackBone AI",
                    state="AI Music Studio",
                    large_image=DISCORD_IMAGE_KEY,
                    large_text="BlackBone AI",
                    start=int(time.time()),
                )
                print("[discord] Rich Presence attiva")
                while not self._stop.wait(15):
                    # Mantiene viva la connessione RPC.
                    rpc.update(
                        details="Using BlackBone AI",
                        state="AI Music Studio",
                        large_image=DISCORD_IMAGE_KEY,
                        large_text="BlackBone AI",
                    )
            except Exception as e:
                print(f"[discord] Rich Presence non disponibile, nuovo tentativo: {type(e).__name__}: {e}")
            finally:
                self._rpc = None
                if rpc is not None:
                    try:
                        rpc.close()
                    except Exception:
                        pass
            if not self._stop.wait(15):
                continue

    def stop(self):
        self._stop.set()
        rpc = self._rpc
        if rpc is not None:
            try:
                rpc.close()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)


_DISCORD_PRESENCE = _DiscordPresence()


def _setup_logging():
    """Con pythonw.exe stdout/stderr non esistono: li mandiamo su file."""
    try:
        if sys.stdout is None or sys.stderr is None or os.environ.get("BLACKBONE_LOG_TO_FILE"):
            f = open(LOG_PATH, "a", buffering=1, encoding="utf-8", errors="replace")
            sys.stdout = sys.stderr = f
        print(f"\n===== avvio {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    except OSError:
        pass


def _alive(timeout=1.0) -> bool:
    """True solo se sulla porta risponde PROPRIO il Cover AI (non un'altra app BlackBone)."""
    try:
        with urllib.request.urlopen(URL + "health", timeout=timeout) as r:
            if r.status != 200:
                return False
            return json.loads(r.read().decode("utf-8", "replace")).get("app") == "blackbone-cover-ai"
    except Exception:
        return False


def _port_busy() -> bool:
    import socket
    s = socket.socket()
    s.settimeout(0.5)
    try:
        s.connect(("127.0.0.1", APP_PORT))
        return True
    except OSError:
        return False
    finally:
        s.close()



def _start_server():
    import uvicorn
    try:
        remote_enabled = bool(json.loads((STORAGE_DIR / "remote.json").read_text(encoding="utf-8")).get("enabled"))
    except (OSError, ValueError):
        remote_enabled = False
    cfg = uvicorn.Config("main:app", host="0.0.0.0" if remote_enabled else "127.0.0.1", port=APP_PORT,
                         log_level="warning", access_log=False)
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, name="uvicorn", daemon=True)
    t.start()
    return server, t


def _wait_ready(server_thread, seconds=90) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if _alive(0.5):
            return True
        if not server_thread.is_alive():
            return False
        time.sleep(0.25)
    return False


def _edge_path():
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LocalAppData")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.exists():
                return str(p)
    return None


def _open_with_edge() -> bool:
    import subprocess
    edge = _edge_path()
    if not edge:
        return False
    profile = STORAGE_DIR / "edge-profile"
    print("[app] uso Edge in modalita' app")
    subprocess.call([edge, f"--app={URL}", f"--user-data-dir={profile}", "--window-size=1280,820",
                     "--no-first-run", "--disable-features=Translate"])
    return True


ICON_CANDIDATES = (BASE.parent / "assets" / "blackbone.ico", BASE.parent / "blackbone.ico")
ICON_PATH = next((p for p in ICON_CANDIDATES if p.exists()), ICON_CANDIDATES[-1])


def _set_app_identity():
    """Identita' propria per Windows: la barra delle applicazioni non raggruppa l'app sotto Python."""
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BlackBoneAI.Studio")
    except Exception:
        pass


def _app_window():
    """Finestra di questa app ( cercata per PID: non quella di un'altra app con lo stesso titolo)."""
    import ctypes
    u = ctypes.windll.user32
    u.EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    mine = os.getpid()
    found = []

    def cb(hwnd, lparam):
        pid = ctypes.c_ulong()
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value != mine or not u.IsWindowVisible(hwnd):
            return True
        n = u.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        if "BlackBone" in buf.value:
            found.append(hwnd)
        return True

    u.EnumWindows(u.EnumWindowsProc(cb), 0)
    return found[0] if found else None


def _apply_window_icon(hwnd) -> bool:
    """WM_SETICON sulla finestra: mette il logo di BlackBone AI al posto di quello di Python."""
    import ctypes
    u = ctypes.windll.user32
    u.LoadImageW.restype = ctypes.c_void_p
    u.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    ok = False
    for which, cx_idx in ((1, 11), (0, 49)):  # ICON_BIG / SM_CXICON, ICON_SMALL / SM_CXSMICON
        size = u.GetSystemMetrics(cx_idx)
        h = u.LoadImageW(None, str(ICON_PATH), 1, size, size, 0x10)  # IMAGE_ICON, LR_LOADFROMFILE
        if h:
            u.SendMessageW(hwnd, 0x80, which, h)  # WM_SETICON
            ok = True
    return ok


def _set_window_icon():
    """Logo di BlackBone AI nella barra del titolo (al posto di quello di Python).
    Il webview puo' ricreare la finestra: per questo l'icona viene riapplicata per un po'."""
    if os.name != "nt" or not ICON_PATH.exists():
        return
    try:
        for _ in range(120):  # ~2 minuti, copre la ricreazione della finestra
            hwnd = _app_window()
            if hwnd:
                _apply_window_icon(hwnd)
            time.sleep(1.0)
    except Exception as e:
        print(f"[app] icona finestra non impostata: {e}")


def _open_window(startup=False, server_thread=None) -> None:
    try:
        import webview
        webview.settings["ALLOW_DOWNLOADS"] = True
        window_options = {"html": STARTUP_HTML} if startup else {"url": URL}
        webview.create_window("BlackBone AI", width=1280, height=820, min_size=(980, 640),
                              background_color="#0a0a0d", text_select=True, **window_options)
        webview.start(_set_window_icon, private_mode=False, storage_path=str(STORAGE_DIR / "webview"))
        return
    except Exception as e:
        print(f"[app] pywebview non disponibile: {type(e).__name__}: {e}")
    if startup and server_thread is not None and not _wait_ready(server_thread):
        print("[app] il server non e' partito")
        _fatal("BlackBone AI non e' riuscito ad avviare il server.\nControlla il file storage\\app.log")
        return
    if _open_with_edge():
        return
    import webbrowser
    webbrowser.open(URL)
    try:
        import tkinter as tk
        root = tk.Tk()
        root.title("BlackBone AI")
        tk.Label(root, text="BlackBone AI e' aperto nel browser.\nChiudi questa finestra per uscire.",
                 padx=30, pady=20).pack()
        root.mainloop()
    except Exception:
        while True:
            time.sleep(3600)


class _QuietReset(logging.Filter):
    """Windows: quando la finestra chiude una connessione asyncio scrive un errore innocuo (WinError 10054)."""
    def filter(self, record):
        ei = record.exc_info
        return not (ei and isinstance(ei[1], ConnectionResetError))


def main():
    _setup_logging()
    logging.getLogger("asyncio").addFilter(_QuietReset())
    _set_app_identity()
    _DISCORD_PRESENCE.start()
    server = None
    server_thread = None
    startup = False
    try:
        if _alive():
            print("[app] server gia' attivo: apro solo la finestra")
        elif _port_busy():
            _fatal(f"La porta {APP_PORT} e' occupata da un'altra app (BlackBone Live?).\\nChiudila oppure imposta BLACKBONE_PORT con un'altra porta.")
            return
        else:
            server, server_thread = _start_server()
            startup = True
        _open_window(startup=startup, server_thread=server_thread)
    finally:
        _DISCORD_PRESENCE.stop()
        if server is not None:
            server.should_exit = True
            time.sleep(0.5)
    os._exit(0)  # chiude anche eventuali thread/processi figli rimasti


def _fatal(msg: str):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, msg, "BlackBone AI", 0x10)
    except Exception:
        print(msg)


if __name__ == "__main__":
    sys.exit(main())
