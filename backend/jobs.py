"""
Coda di lavori. Python puro (nessuna dipendenza da torch/fastapi) -> testabile da solo.

Un solo worker esegue un job alla volta (la GPU e' una). La UI puo' aggiungere, annullare, rimuovere,
riordinare e riprovare i job; i job finiti vengono salvati su disco e sopravvivono al riavvio.
"""
import json
import threading
import time
import traceback
import uuid
from pathlib import Path

# stati
QUEUED, RUNNING, DONE, ERROR, CANCELLED = "queued", "running", "done", "error", "cancelled"
FINISHED = (DONE, ERROR, CANCELLED)

# fasce della barra: 0 separazione, 1 conversione, 2 mix
STAGE_RANGES = {0: (0.0, 40.0), 1: (40.0, 85.0), 2: (85.0, 100.0)}


class JobCancelled(Exception):
    pass


class JobManager:
    def __init__(self, runner, history_path: Path | None = None, max_history: int = 200):
        """runner(job: dict, report, cancel_event) -> dict di campi da aggiungere al job (es. download_url)."""
        self._runner = runner
        self._jobs: dict[str, dict] = {}
        self._order: list[str] = []          # ordine di visualizzazione = ordine di arrivo
        self._events: dict[str, threading.Event] = {}
        self._confirmation_events: dict[str, threading.Event] = {}
        self._confirmation_responses: dict[str, bool] = {}
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._paused = False
        self._history_path = history_path
        self._max_history = max_history
        self._stop = False
        self._load_history()
        self._thread = threading.Thread(target=self._worker, name="job-worker", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ API pubblica
    def submit(self, spec: dict) -> str:
        job_id = uuid.uuid4().hex[:8]
        job = {
            "id": job_id, "status": QUEUED, "stage": 0, "percent": 0.0,
            "message": "In coda", "error": None, "download_url": None, "vocals_url": None,
            "confirmation": None,
            "created": time.time(), "started": None, "finished": None, "eta_s": None,
            "cached": False, **spec, "_spec": dict(spec),
        }
        with self._wake:
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._events[job_id] = threading.Event()
            self._wake.notify_all()
        return job_id

    @staticmethod
    def _public(j: dict) -> dict:
        return {k: v for k, v in j.items() if not k.startswith("_")}

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return self._public(j) if j else None

    def get_private(self, job_id: str) -> dict | None:
        """Copia completa (con i campi privati, es. percorsi dei file). Solo uso interno."""
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def annotate(self, job_id: str, **fields) -> dict | None:
        """Aggiunge dei campi al job memorizzato (es. le regole di coda che hanno scattato)."""
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            j.update(fields)
            return self._public(j)

    def list_jobs(self) -> "list[dict]":
        with self._lock:
            return [self._public(self._jobs[i]) for i in self._order if i in self._jobs]

    def cancel(self, job_id: str) -> bool:
        """Annulla un job in coda o in corso. Ritorna False se non esiste o e' gia' finito."""
        with self._wake:
            j = self._jobs.get(job_id)
            if not j or j["status"] in FINISHED:
                return False
            self._events[job_id].set()
            confirmation_event = self._confirmation_events.get(job_id)
            if confirmation_event is not None:
                confirmation_event.set()
            if j["status"] == QUEUED:
                self._cleanup_music_inputs(j)
                self._finish(j, CANCELLED, message="Annullato")
            else:
                j["message"] = "Annullamento..."
            self._wake.notify_all()
            return True

    def request_confirmation(self, job_id: str, prompt: dict, cancel_event) -> bool | None:
        """Pause the active runner until the UI confirms or declines a prompt."""
        event = threading.Event()
        with self._wake:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != RUNNING or cancel_event.is_set():
                return None
            if job_id in self._confirmation_events:
                raise RuntimeError("Questo lavoro ha gia' una conferma in attesa.")
            self._confirmation_events[job_id] = event
            self._confirmation_responses.pop(job_id, None)
            job["confirmation"] = dict(prompt)
            job["message"] = prompt.get("message", "Attendo una conferma")
            self._save_history()

        while not event.wait(0.25):
            if cancel_event.is_set() or self._stop:
                break

        with self._wake:
            job = self._jobs.get(job_id)
            response = self._confirmation_responses.pop(job_id, None)
            self._confirmation_events.pop(job_id, None)
            if job is not None:
                job["confirmation"] = None
                if response is not None and not cancel_event.is_set():
                    job["message"] = "Riprendo l'elaborazione"
            self._wake.notify_all()
        return response if not cancel_event.is_set() else None

    def respond_confirmation(
        self, job_id: str, accepted: bool, model_name2: str | None = None
    ) -> bool:
        """Resolve a pending UI confirmation; return False if none is waiting."""
        with self._wake:
            job = self._jobs.get(job_id)
            event = self._confirmation_events.get(job_id)
            if job is None or job["status"] != RUNNING or event is None or not job.get("confirmation"):
                return False
            if accepted and not model_name2:
                return False
            spec = job.get("_spec")
            if spec is not None:
                spec["model2"] = model_name2 if accepted else None
                params = dict(spec.get("params") or {})
                params["voice_source_split"] = bool(accepted)
                spec["params"] = params
            job["model2"] = model_name2 if accepted else None
            job["params"] = dict(spec.get("params") or {}) if spec is not None else job.get("params")
            self._confirmation_responses[job_id] = bool(accepted)
            job["confirmation"] = None
            job["message"] = "Riprendo l'elaborazione"
            self._save_history()
            event.set()
            return True

    def remove(self, job_id: str) -> bool:
        """Toglie un job dalla lista (se e' in corso lo annulla prima). Non cancella i file di output."""
        with self._wake:
            j = self._jobs.get(job_id)
            if not j:
                return False
            if j["status"] in (QUEUED, RUNNING):
                self.cancel(job_id)
                if j["status"] == RUNNING:
                    return False  # verra' rimosso con una seconda chiamata quando e' davvero fermo
            self._jobs.pop(job_id, None)
            self._events.pop(job_id, None)
            self._confirmation_events.pop(job_id, None)
            self._confirmation_responses.pop(job_id, None)
            if job_id in self._order:
                self._order.remove(job_id)
            self._save_history()
            return True

    def retry(self, job_id: str) -> str | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j or j.get("music_generation") or j["status"] not in (ERROR, CANCELLED):
                return None
            spec = dict(j.get("_spec") or {})
        return self.submit(spec) if spec else None

    @staticmethod
    def _cleanup_music_inputs(job: dict) -> None:
        if not job.get("music_generation"):
            return
        spec = job.get("_spec") or {}
        for key in ("_music_vocal_path", "_music_reference_path"):
            raw_path = spec.get(key)
            if raw_path:
                try:
                    Path(raw_path).unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[jobs] input musicale non eliminato ({raw_path}): {exc}")

    def reorder(self, ids: list[str]) -> None:
        """Riordina i job IN CODA secondo `ids` (gli altri restano dove sono)."""
        with self._wake:
            queued = [i for i in self._order if self._jobs[i]["status"] == QUEUED]
            wanted = [i for i in ids if i in queued]
            wanted += [i for i in queued if i not in wanted]
            it = iter(wanted)
            self._order = [next(it) if (i in queued) else i for i in self._order]
            self._wake.notify_all()

    def clear_finished(self) -> int:
        with self._wake:
            gone = [i for i in self._order if self._jobs[i]["status"] in FINISHED]
            for i in gone:
                self._jobs.pop(i, None)
                self._events.pop(i, None)
                self._confirmation_events.pop(i, None)
                self._confirmation_responses.pop(i, None)
            self._order = [i for i in self._order if i not in gone]
            self._save_history()
            return len(gone)

    def set_paused(self, paused: bool):
        with self._wake:
            self._paused = bool(paused)
            self._wake.notify_all()

    @property
    def paused(self) -> bool:
        return self._paused

    def shutdown(self):
        with self._wake:
            self._stop = True
            for e in self._events.values():
                e.set()
            for e in self._confirmation_events.values():
                e.set()
            self._wake.notify_all()

    # --------------------------------------------------------------- interno
    def _next_queued(self):
        for i in self._order:
            if self._jobs[i]["status"] == QUEUED:
                return i
        return None

    def _finish(self, job: dict, status: str, **fields):
        job.update(status=status, finished=time.time(), eta_s=None, **fields)
        job["confirmation"] = None
        job_id = job.get("id")
        self._confirmation_events.pop(job_id, None)
        self._confirmation_responses.pop(job_id, None)
        if status == DONE:
            job.update(stage=3, percent=100.0)
        self._save_history()

    def _worker(self):
        while True:
            with self._wake:
                while not self._stop and (self._paused or self._next_queued() is None):
                    self._wake.wait(timeout=1.0)
                if self._stop:
                    return
                job_id = self._next_queued()
                job = self._jobs[job_id]
                job.update(status=RUNNING, started=time.time(), message="Avvio...")
                cancel_event = self._events[job_id]
            self._run_one(job_id, job, cancel_event)

    def _run_one(self, job_id, job, cancel_event):
        def report(stage: int, fraction: float, message: str = ""):
            try:
                lo, hi = STAGE_RANGES[stage]
                fraction = max(0.0, min(1.0, float(fraction)))
                pct = round(lo + (hi - lo) * fraction, 1)
                with self._lock:
                    old_pct = job.get("percent", 0.0)
                    pct_clamped = max(pct, old_pct) if job.get("status") == RUNNING else old_pct
                    upd = {"stage": stage, "percent": pct_clamped}
                    if message is not None and str(message).strip():
                        upd["message"] = str(message).strip()
                    job.update(upd)
                    el = time.time() - (job.get("started") or time.time())
                    if not job.get("music_generation") and pct_clamped >= 5 and el > 3 and pct_clamped > 0:
                        try:
                            job["eta_s"] = round(el * (100 - pct_clamped) / pct_clamped)
                        except Exception:
                            job["eta_s"] = None
                    else:
                        job["eta_s"] = None
            except Exception:
                pass

        try:
            extra = self._runner(job, report, cancel_event) or {}
            if cancel_event.is_set():
                raise JobCancelled()
            with self._lock:
                self._finish(job, DONE, message="Completato", **extra)
        except JobCancelled:
            with self._lock:
                self._finish(job, CANCELLED, message="Annullato")
        except Exception as e:
            if type(e).__name__ == "Cancelled" or cancel_event.is_set():
                with self._lock:
                    self._finish(job, CANCELLED, message="Annullato")
            else:
                traceback.print_exc()
                with self._lock:
                    self._finish(job, ERROR, error=f"{type(e).__name__}: {e}", message="Errore durante l'elaborazione")

    # ------------------------------------------------------------ persistenza
    # I job conclusi vengono salvati su disco e sopravvivono al riavvio.
    # I job in coda o in corso vengono salvati anche loro: se il PC si spegne, al riavvio
    # tornano in coda e riprendono (le stem separate sono gia' in cache).
    def _save_history(self):
        if not self._history_path:
            return
        try:
            keep = [j for i in self._order if (j := self._jobs.get(i))]
            done = [j for j in keep if j["status"] in FINISHED][-self._max_history:]
            pending = [j for j in keep if j["status"] in (QUEUED, RUNNING)]
            out = done + pending
            tmp = Path(str(self._history_path) + ".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._history_path)
        except OSError as e:
            print(f"[jobs] cronologia non salvata: {e}")

    def _load_history(self):
        if not self._history_path or not Path(self._history_path).exists():
            return
        try:
            for j in json.loads(Path(self._history_path).read_text(encoding="utf-8")):
                if j.get("status") in (RUNNING,):
                    # interrotto dall'arresto: torna in coda e riparte da capo quello che manca
                    j["status"] = QUEUED
                    j["message"] = "Ripreso dopo l'arresto"
                    j["stage"] = 0
                    j["percent"] = 0.0
                    j["started"] = None
                    j["resumed"] = True
                j["confirmation"] = None
                self._jobs[j["id"]] = j
                self._order.append(j["id"])
                self._events[j["id"]] = threading.Event()
        except (OSError, ValueError, KeyError) as e:
            print(f"[jobs] cronologia illeggibile, ignorata: {e}")
