"""
Aggiunge a un main.py la riparazione automatica dei componenti mancanti (deps.py).

Uso (dalla cartella backend, sul TUO main.py originale, quello con il pannello proprietario):
    python apply_deps_patch.py            # modifica main.py (copia di sicurezza: main.py.bak)
    python apply_deps_patch.py altro.py   # su un altro file

E' sicuro rilanciarlo: se la modifica c'e' gia' non fa niente. Non tocca nient'altro del file.
"""
import re
import shutil
import sys
from pathlib import Path

HELPERS = '''def _prepare_separation(report) -> None:
    """Se manca un componente leggero (es. onnxruntime) la separazione lo installa da sola e riprova."""
    deps.status_hook = lambda message: report(0, 0.1, message)
    try:
        deps.patch_pipeline()
    except Exception as exc:  # noqa: BLE001 - al peggio resta il comportamento di prima
        print(f"[deps] riparazione automatica non attiva: {exc}")


def _run_job(job: dict, report, cancel_event) -> dict:
    try:
        return _run_job_inner(job, report, cancel_event)
    finally:
        deps.status_hook = None        # il messaggio di stato appartiene solo al lavoro in corso


def _run_job_inner(job: dict, report, cancel_event) -> dict:
    if job.get("mode") != "enhance" and not (job.get("_spec") or {}).get("_song_options"):
        _prepare_separation(report)    # la canzone completa e il miglioramento non separano nulla
'''
DEF = "def _run_job(job: dict, report, cancel_event) -> dict:\n"


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "main.py")
    with open(path, encoding="utf-8", newline="") as handle:
        raw = handle.read()
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if "import deps\n" in text and "_run_job_inner" in text:
        print("Gia' applicato: nessuna modifica.")
        return 0
    if text.count(DEF) != 1:
        print(f"Non trovo '{DEF.strip()}' una sola volta: file diverso dal previsto, non tocco niente.")
        return 1
    imp = re.search(r"^import config\n", text, flags=re.M)
    if not imp:
        print("Non trovo la riga 'import config': non tocco niente.")
        return 1
    if "import deps\n" not in text:
        text = text[:imp.end()] + "import deps\n" + text[imp.end():]
    text = text.replace(DEF, HELPERS, 1)
    # il corpo originale di _run_job continua subito dopo: ora appartiene a _run_job_inner
    shutil.copyfile(path, str(path) + ".bak")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text.replace("\n", "\r\n") if crlf else text)
    print(f"Fatto. Copia di sicurezza: {path}.bak")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
