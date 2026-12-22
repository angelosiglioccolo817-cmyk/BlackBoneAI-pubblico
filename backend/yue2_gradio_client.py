"""Invoke YuE2 Groove's native Generate action from the BlackBone queue."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Posizione degli input dell'azione /generate di YuE2 Groove (layout.py -> gen_common).
# Gli indici da 8 a 21 sono i 14 slider di campionamento: sette per la fase ABC e sette per
# quella semantica, sempre nello stesso ordine.
SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "repetition_penalty",
    "penalty_window", "min_tokens", "max_tokens",
)
ABC_FIRST, SEM_FIRST = 8, 15
# Etichette attese per i controlli che vengono modificati dalla canzone completa.
# Se la versione installata di YuE2 Groove riordina i controlli, meglio fermarsi che
# generare con parametri finiti nel posto sbagliato.
EXPECTED_LABELS = {
    0: "style", 1: "lyrics", 2: "plan", 3: "seed", 4: "cfg", 5: "abc", 6: "output",
}
# Azione plan_only: stessi primi controlli, ma al posto dello spartito c'e' subito l'id di output.
PLAN_LABELS = {0: "style", 1: "lyrics", 2: "plan", 3: "seed", 4: "cfg", 5: "output"}
INT_KEYS = {"top_k", "penalty_window", "min_tokens", "max_tokens"}


def _label(props: dict) -> str:
    return str(props.get("label") or "").strip().lower()


def _check_layout(inputs_meta: list[dict], sampling_starts=(ABC_FIRST, SEM_FIRST),
                  expected=EXPECTED_LABELS) -> None:
    problems = []
    for index, keyword in expected.items():
        label = _label(inputs_meta[index])
        if keyword not in label:
            problems.append(f"#{index}: atteso '{keyword}', trovato '{label or '?'}'")
    for first in sampling_starts:
        for offset, key in enumerate(SAMPLING_KEYS):
            label = _label(inputs_meta[first + offset])
            if label and label != key:
                problems.append(f"#{first + offset}: atteso '{key}', trovato '{label}'")
    if problems:
        raise RuntimeError(
            "La versione installata di YuE2 Groove ha un ordine dei controlli diverso da quello "
            "previsto; per sicurezza la generazione e' stata fermata. " + "; ".join(problems[:4])
        )


def _apply_params(inputs: list, params: dict, inputs_meta: list[dict]) -> None:
    """Imposta i controlli scelti dall'interfaccia nativa; gli altri restano al default."""
    _check_layout(inputs_meta)
    if params.get("cot") in ("full", "melody", "off"):
        inputs[2] = params["cot"]
    cfg = params.get("cfg_scale")
    if cfg:
        inputs[4] = float(cfg)
    abc = (params.get("abc") or "").strip()
    inputs[5] = abc
    for first, name in ((ABC_FIRST, "abc_sampling"), (SEM_FIRST, "semantic_sampling")):
        values = params.get(name) or {}
        for offset, key in enumerate(SAMPLING_KEYS):
            value = values.get(key)
            if value is None:
                continue
            inputs[first + offset] = int(value) if key in INT_KEYS else float(value)


def _write_progress(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _report_progress(job, progress_file: Path | None, last: dict | None) -> dict | None:
    """Scrive su file l'avanzamento che Gradio comunica per questa generazione."""
    if progress_file is None:
        return last
    try:
        units = getattr(job.status(), "progress_data", None) or []
        if not units:
            return last
        unit = units[-1]
        fraction = getattr(unit, "progress", None)
        if fraction is None and getattr(unit, "length", None):
            fraction = (getattr(unit, "index", 0) or 0) / unit.length
        payload = {
            "fraction": max(0.0, min(1.0, float(fraction or 0.0))),
            "desc": str(getattr(unit, "desc", "") or ""),
        }
        if payload != last:
            _write_progress(progress_file, payload)
        return payload
    except Exception:  # l'avanzamento e' solo informativo: non deve mai fermare la generazione
        return last


def _connect(request: dict, api_name: str):
    """Collega il client e ritorna (client, metadati degli input, valori predefiniti)."""
    from gradio_client import Client

    client = Client(request["url"], auth=tuple(request["auth"]), verbose=False)
    config = client.config
    components = {
        component["id"]: component.get("props", {})
        for component in config.get("components", [])
        if isinstance(component, dict) and "id" in component
    }
    endpoint = next(
        (
            dependency
            for dependency in config.get("dependencies", [])
            if str(dependency.get("api_name", "")).lstrip("/") == api_name
        ),
        None,
    )
    if endpoint is None:
        raise RuntimeError(f"YuE2 Groove non espone l'azione {api_name} prevista.")
    inputs_meta = [components.get(component_id, {}) for component_id in endpoint["inputs"]]
    return client, inputs_meta, [meta.get("value") for meta in inputs_meta]


def _wait(job, request: dict) -> None:
    """Attende la fine del job, inoltra l'avanzamento e rispetta l'annullamento."""
    progress_raw = request.get("progress_file")
    progress_file = Path(progress_raw) if progress_raw else None
    last = None
    while not job.done():
        if Path(request["cancel_file"]).exists():
            job.cancel()
            raise InterruptedError("Generazione annullata.")
        last = _report_progress(job, progress_file, last)
        time.sleep(0.25)


def _plan(request: dict) -> str:
    """Solo il piano: YuE2 scrive lo spartito ABC dallo stile e dal testo (azione plan_only)."""
    client, inputs_meta, inputs = _connect(request, "plan_only")
    if len(inputs) != 27:
        raise RuntimeError("L'API di YuE2 Groove e' cambiata: impossibile creare lo spartito in sicurezza.")
    _check_layout(inputs_meta, sampling_starts=(6,), expected=PLAN_LABELS)
    params = request.get("params") or {}
    inputs[0] = request["style"]
    inputs[1] = request["lyrics"]
    inputs[2] = params.get("cot") if params.get("cot") in ("full", "melody") else "full"
    inputs[3] = request["seed"]
    if params.get("cfg_scale"):
        inputs[4] = float(params["cfg_scale"])
    inputs[5] = request["job_id"]
    values = params.get("abc_sampling") or {}
    for offset, key in enumerate(SAMPLING_KEYS):
        if values.get(key) is not None:
            inputs[6 + offset] = int(values[key]) if key in INT_KEYS else float(values[key])
    job = client.submit(*inputs, api_name="/plan_only")
    _wait(job, request)
    result = job.result()
    abc = result[0] if isinstance(result, (list, tuple)) else result
    if not isinstance(abc, str) or not abc.strip():
        raise RuntimeError("YuE2 Groove non ha restituito nessuno spartito (potrebbe essere occupato).")
    return abc


def _generate(request: dict) -> str:
    client, inputs_meta, inputs = _connect(request, "generate")
    if len(inputs) != 36:
        raise RuntimeError(
            "L'API di YuE2 Groove e' cambiata: impossibile impostare in sicurezza "
            "la richiesta strumentale."
        )

    inputs[0] = request["style"]
    inputs[1] = request["lyrics"]
    inputs[2] = "full"
    inputs[3] = request["seed"]
    inputs[5] = ""
    inputs[6] = request["job_id"]
    params = request.get("params") or {}
    if params:
        _apply_params(inputs, params, inputs_meta)

    job = client.submit(*inputs, api_name="/generate")
    _wait(job, request)

    result = job.result()
    audio = result[0] if isinstance(result, (list, tuple)) else result
    if isinstance(audio, dict):
        audio = audio.get("path") or audio.get("url")
    if not isinstance(audio, str) or not Path(audio).is_file():
        raise RuntimeError("YuE2 Groove non ha restituito un file audio disponibile.")
    return audio


def main() -> int:
    request_path, result_path = map(Path, sys.argv[1:3])
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if request.get("action") == "plan":
            payload = {"abc": _plan(request)}
        else:
            payload = {"audio_path": _generate(request)}
        result_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return 0
    except InterruptedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
