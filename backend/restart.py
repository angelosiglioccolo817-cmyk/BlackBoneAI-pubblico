"""
Riavvia l'app dopo un aggiornamento.

Aspetta che la porta del server si liberi (l'app vecchia deve chiudersi del
tutto), poi riapre la finestra. Viene avviato in background dall'endpoint
/update/restart e poi il processo vecchio esce.

Con --update <installer.exe> invece riavvia l'app cosi':
    1. aspetta che l'app vecchia si chiuda,
    2. lancia l'installer scaricato (che sostituisce i file dell'app),
    3. l'installer riapre l'app quando ha finito.
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PORT = int(os.environ.get("BLACKBONE_PORT", "8766"))


def _port_free() -> bool:
    s = socket.socket()
    s.settimeout(0.5)
    try:
        s.connect(("127.0.0.1", PORT))
        return False
    except OSError:
        return True
    finally:
        try:
            s.close()
        except OSError:
            pass


def _wait_port_free(seconds: float = 40.0) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if _port_free():
            break
        time.sleep(0.5)
    time.sleep(0.7)


def _launch_app() -> int:
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    run = str(pythonw if pythonw.exists() else exe)
    try:
        subprocess.Popen([run, str(BASE / "app.py")], cwd=str(BASE), close_fds=True)
    except Exception as e:  # noqa: BLE001
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, f"Non riesco a riavviare l'app:\n{e}", "BlackBone AI", 0x10)
        except Exception:  # noqa: BLE001
            print("riavvio non riuscito:", e)
        return 1
    return 0


def _run_installer(installer: Path) -> int:
    """Lancia l'installer: copia i file nuovi sopra l'app e la riapre."""
    cmd = [str(installer), "--update", "--console", "--yes"]
    try:
        p = subprocess.Popen(cmd, cwd=str(installer.parent), close_fds=True)
    except Exception as e:  # noqa: BLE001
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                0, f"Non riesco a lanciare l'aggiornamento:\n{e}", "BlackBone AI", 0x10)
        except Exception:  # noqa: BLE001
            print("aggiornamento non riuscito:", e)
        return 1
    try:
        rc = p.wait(timeout=1800)
    except Exception:  # noqa: BLE001
        rc = -1
    if rc != 0:
        # l'installer potrebbe aver fallito: l'app riapre comunque, con i file vecchi
        _launch_app()
        return int(rc or 1)
    # l'installer riapre l'app da solo, ma se non l'ha fatto lo facciamo noi
    time.sleep(3.0)
    if _port_free():
        _launch_app()
    return 0


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args and args[0]:
        _wait_port_free()
        return _run_installer(Path(args[0]).resolve())
    _wait_port_free()
    return _launch_app()


if __name__ == "__main__":
    sys.exit(main())
