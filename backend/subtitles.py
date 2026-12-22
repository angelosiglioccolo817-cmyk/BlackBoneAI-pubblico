"""Sottotitoli automatici per i video dei lavori: trascrizione Whisper
(transformers, lazy) della voce convertita con timestamp PAROLA per parola
(highlight karaoke in anteprima e nel file bruciato), generazione di un file
ASS stilato e personalizzabile (font, colori, posizione, sfondo scuro dietro
al testo) da bruciare con ffmpeg/libass o mostrare come overlay nel player.

Il modello (openai/whisper-medium) viene scaricato la prima volta che si
attivano i sottotitoli: le trascrizioni sono poi in cache su disco per job
(formato v2: {cues, words, style}; le cache v1 a sola lista vengono
aggiornate automaticamente alla prima richiesta)."""
import json
import re
import threading

from config import OUTPUT_DIR

MODEL_ID = "openai/whisper-medium"
_lock = threading.Lock()
_pipe = None


class SubsError(RuntimeError):
    """Errore di trascrizione con chiave di localizzazione per la UI:
    il messaggio resta italiano (riserva), la chiave permette al frontend
    di mostrare il testo nella lingua dell'interfaccia."""

    def __init__(self, message, key=""):
        super().__init__(message)
        self.key = key

WRAP_CHARS = 42
MAX_LINES = 3

ALLOWED_FONTS = ("Segoe UI", "Arial", "Calibri", "Verdana", "Georgia", "Trebuchet MS", "Comic Sans MS")
DEFAULT_STYLE = {
    "font": "Arial",
    "size": 54,
    "color": "#ffffff",
    "highlight": "#ffd9a0",
    "outline": 4,
    "bg": 45,        # 0-100: intensita' dello scurimento dietro al testo (ombra ASS)
    "align": 2,      # 2 = sotto, 5 = centro, 8 = sopra
    "bold": 1,
}


def cues_path(job_id):
    return OUTPUT_DIR / f"{job_id}_subs.json"


def ass_path(job_id):
    return OUTPUT_DIR / f"{job_id}_subs.ass"


def sanitize_style(raw):
    """Valida e limita uno stile sottotitolimap {font,size,color,highlight,outline,bg,align,bold}."""
    st = dict(DEFAULT_STYLE)
    if not isinstance(raw, dict):
        return st
    font = str(raw.get("font") or "").strip()
    if font in ALLOWED_FONTS:
        st["font"] = font
    for key, lo, hi in (("size", 28, 110), ("outline", 0, 10), ("bg", 0, 100)):
        try:
            st[key] = max(lo, min(hi, int(round(float(raw.get(key, st[key]))))))
        except (TypeError, ValueError):
            pass
    for key in ("color", "highlight"):
        val = str(raw.get(key) or "").strip().lower()
        if re.fullmatch(r"#[0-9a-f]{6}", val):
            st[key] = val
    try:
        align = int(raw.get("align", 2))
        if align in (2, 5, 8):
            st["align"] = align
    except (TypeError, ValueError):
        pass
    if "bold" in raw:
        st["bold"] = 1 if raw.get("bold") in (1, True, "1", "true") else 0
    return st


def load_data(job_id):
    """Dati sottotitoli in cache {cues, words, style} (gestisce il vecchio
    formato v1: sola lista di cue, words vuote), None se assenti."""
    p = cues_path(job_id)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if isinstance(data, list):
        return {"v": 2, "cues": data, "words": [], "style": dict(DEFAULT_STYLE), "source": "whisper"}
    if isinstance(data, dict) and isinstance(data.get("cues"), list):
        return {
            "v": 2,
            "cues": data.get("cues") or [],
            "words": data.get("words") or [],
            "style": sanitize_style(data.get("style")),
            "source": str(data.get("source") or "whisper"),
        }
    return None


def save_data(job_id, data):
    data = {"v": 2, "cues": data.get("cues") or [], "words": data.get("words") or [],
            "style": sanitize_style(data.get("style")), "source": str(data.get("source") or "whisper")}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cues_path(job_id).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def load_cues(job_id):
    data = load_data(job_id)
    return data["cues"] if data else None


def load_words(job_id):
    data = load_data(job_id)
    return data["words"] if data else []


def load_style(job_id):
    data = load_data(job_id)
    return data["style"] if data else dict(DEFAULT_STYLE)


def _get_pipe():
    global _pipe
    if _pipe is not None:
        return _pipe
    with _lock:
        if _pipe is not None:
            return _pipe
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise SubsError("Il componente per i sottotitoli automatici (transformers) non e' disponibile.", "subs_err_unavailable") from exc
        try:
            device = 0 if torch.cuda.is_available() else -1
            dtype = torch.float16 if device == 0 else torch.float32
        except Exception:  # noqa: BLE001
            device, dtype = -1, None
        kwargs = {}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        try:
            _pipe = pipeline("automatic-speech-recognition", model=MODEL_ID, device=device, **kwargs)
        except TypeError:
            kwargs.pop("torch_dtype", None)
            if dtype is not None:
                kwargs["dtype"] = dtype
            _pipe = pipeline("automatic-speech-recognition", model=MODEL_ID, device=device, **kwargs)
        return _pipe


def _load_audio_16k(path):
    import numpy as np
    try:
        import librosa
        audio, _sr = librosa.load(str(path), sr=16000, mono=True)
        return np.asarray(audio, dtype=np.float32)
    except Exception:  # noqa: BLE001
        import soundfile as sf
        from scipy.signal import resample_poly
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1).astype(np.float32)
        if int(sr) != 16000 and int(sr) % 16000 == 0:
            mono = resample_poly(mono, 16000, int(sr)).astype(np.float32)
        elif int(sr) != 16000:
            import librosa
            mono = librosa.resample(mono, orig_sr=int(sr), target_sr=16000).astype(np.float32)
        return mono


def _clean_text(text):
    return " ".join(str(text or "").split()).strip()


def _group_words(words):
    """Raggruppa le parole in righe/cue leggibili: nuova cue dopo pausa
    lunga (>0,7 s), oltre ~8 parole o ~42 caratteri."""
    cues, cur, cur_start, cur_end = [], [], None, None
    for w in words:
        if cur and (w["start"] - cur_end > 0.7 or len(cur) >= 8
                    or sum(len(x["text"]) + 1 for x in cur) + len(w["text"]) > WRAP_CHARS):
            cues.append({"start": round(cur_start, 3), "end": round(max(cur_end, cur_start + 0.4), 3),
                         "text": " ".join(x["text"] for x in cur)})
            cur = []
        if not cur:
            cur_start = w["start"]
        cur.append(w)
        cur_end = w["end"]
    if cur:
        cues.append({"start": round(cur_start, 3), "end": round(max(cur_end, cur_start + 0.4), 3),
                     "text": " ".join(x["text"] for x in cur)})
    return cues


def _wnorm(text):
    return re.sub(r"[^\w']", "", str(text or "").lower(), flags=re.UNICODE)


def _dedupe_words(words):
    """Taglia le raffica-ripetizioni da allucinazione: stessa parola ripetuta
    a raffica (gap < 0.4 s) oltre 2 volte viene troncata. Le ripetizioni
    cantate vere hanno pause piu' lunghe e restano intatte."""
    out, run_word, run_count, prev_end = [], None, 0, None
    for w in words:
        nw = _wnorm(w.get("text"))
        gap = (w["start"] - prev_end) if prev_end is not None else 9.9
        prev_end = w["end"]
        if nw and nw == run_word and gap < 0.4:
            run_count += 1
        else:
            run_word, run_count = nw, 1
        if nw and run_count > 2:
            continue
        out.append(w)
    return out


def _cut_phrase_loops(words):
    """Taglia i cicli-allucinazione: una frase corta (3-8 parole) ripetuta
    identica subito per 3+ volte viene ridotta alle prime 2 ripetizioni.
    Un ritornello vero ripetuto a distanza di secondi non viene toccato
    (il ciclo deve ripartire entro 5 s dalla prima frase)."""
    seq = [_wnorm(w.get("text")) for w in words]
    n = len(words)
    keep, i = [], 0
    while i < n:
        cut = False
        for k in (3, 4, 5, 6, 8):
            if (i + 3 * k <= n and seq[i:i + k] == seq[i + k:i + 2 * k] == seq[i + 2 * k:i + 3 * k]
                    and words[i + k]["start"] - words[i]["start"] < 5.0):
                j = i + 2 * k
                while j + k <= n and seq[j:j + k] == seq[i:i + k]:
                    j += k
                keep.extend(range(i, i + 2 * k))
                i = j
                cut = True
                break
        if not cut:
            keep.append(i)
            i += 1
    return [words[i] for i in keep]


def _norm_text(text):
    return " ".join(_wnorm(t) for t in str(text or "").split() if _wnorm(t))


def _dedupe_cues(cues, words):
    """Elimina le cue-fotocopia consecutive (stesso testo a <1.2 s dalla
    precedente: firma tipica del loop di Whisper) tenendo allineate le parole.
    I ritornelli ripetuti a distanza restano intatti."""
    kept = []
    for c in cues or []:
        if (kept and _norm_text(c.get("text")) and _norm_text(c.get("text")) == _norm_text(kept[-1].get("text"))
                and float(c.get("start", 0)) - float(kept[-1].get("end", 0)) < 1.2):
            continue
        kept.append(c)
    if len(kept) != len(cues or []):
        words = [w for w in (words or [])
                 if any(float(k["start"]) - 0.06 <= float(w["start"]) < float(k["end"]) + 0.06 for k in kept)]
    return kept, words


def _hms_to_seconds(h, m, s):
    return int(h) * 3600 + int(m) * 60 + float(s)


def _estimate_words(cues):
    """Parole con tempi stimati proporzionalmente alla lunghezza dentro ogni
    cue (per i sottotitoli trovati online, che non hanno tempi per-parola)."""
    words = []
    for c in cues:
        toks = _clean_text(c.get("text")).split()
        if not toks:
            continue
        total = sum(len(tk) + 1 for tk in toks) or 1
        t = float(c["start"])
        span = max(0.05, float(c["end"]) - float(c["start"]))
        for tk in toks:
            dur = span * (len(tk) + 1) / total
            words.append({"start": round(t, 3), "end": round(t + dur, 3), "text": tk})
            t += dur
    return words


def parse_srt_text(text):
    cues = []
    for block in re.split(r"\n\s*\n", str(text or "").replace("\r\n", "\n")):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        tm = None
        for ln in lines:
            m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})", ln)
            if m:
                tm = m
                tline = ln
                break
        if not tm:
            continue
        txt_lines = lines[lines.index(tline) + 1:] if tline in lines else []
        txt = _clean_text(" ".join(txt_lines))
        if not txt:
            continue
        start = _hms_to_seconds(tm.group(1), tm.group(2), tm.group(3) + "." + tm.group(4).ljust(3, "0"))
        end = _hms_to_seconds(tm.group(5), tm.group(6), tm.group(7) + "." + tm.group(8).ljust(3, "0"))
        if end > start:
            cues.append({"start": round(start, 3), "end": round(end, 3), "text": txt})
    return cues


def parse_vtt_text(text):
    """WebVTT (anche con timestamp parola-per-parola inline stile YouTube:
    <00:00:01.500><c>parola</c>) -> (cues, words)."""
    cues, words = [], []
    raw = str(text or "").replace("\r\n", "\n")
    for block in re.split(r"\n\s*\n", raw):
        lines = block.split("\n")
        tm_idx = None
        mstart = mend = None
        for idx, ln in enumerate(lines):
            m = re.search(r"(\d{1,2}:)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{1,2}:)?(\d{2}):(\d{2})\.(\d{3})", ln)
            if m:
                tm_idx = idx
                h1 = int(m.group(1)[:-1]) if m.group(1) else 0
                h2 = int(m.group(5)[:-1]) if m.group(5) else 0
                mstart = h1 * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
                mend = h2 * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
                break
        if tm_idx is None:
            continue
        payload = "\n".join(lines[tm_idx + 1:])
        # parole con timestamp inline?
        inline = re.findall(r"<((?:\d{1,2}:)?\d{2}:\d{2}\.\d{3})>(?:<[^>]+>)*([^<]+)", payload)
        clean_payload = re.sub(r"<[^>]+>", " ", payload)
        txt = _clean_text(clean_payload)
        if not txt or mend <= mstart:
            continue
        cues.append({"start": round(mstart, 3), "end": round(mend, 3), "text": txt})
        if inline:
            for ts_txt, wtxt in inline:
                parts = ts_txt.split(":")
                if len(parts) == 3:
                    wt = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                else:
                    wt = int(parts[0]) * 60 + float(parts[1])
                wclean = _clean_text(wtxt)
                if wclean and mstart - 0.5 <= wt < mend + 0.5:
                    words.append({"start": round(wt, 3), "end": round(wt + 0.3, 3), "text": wclean})
    if words:
        # chiudi la fine di ogni parola all'inizio della successiva nella stessa cue
        words.sort(key=lambda w: w["start"])
        for i in range(len(words) - 1):
            if words[i + 1]["start"] > words[i]["start"]:
                words[i]["end"] = round(words[i + 1]["start"], 3)
        return cues, words
    return cues, _estimate_words(cues)


def parse_ass_text(text):
    cues = []
    state = 0
    for ln in str(text or "").splitlines():
        s = ln.strip()
        if s.lower().startswith("[events]"):
            state = 1
            continue
        if not state or not s.lower().startswith("dialogue:"):
            continue
        parts = s.split(",", 9)
        if len(parts) < 10:
            continue
        def _t(v):
            m = re.match(r"\s*(\d+):(\d{2}):(\d{2})\.(\d{1,2})", v or "")
            return _hms_to_seconds(m.group(1), m.group(2), m.group(3) + "." + m.group(4).ljust(2, "0")) if m else None
        start, end = _t(parts[1]), _t(parts[2])
        body = parts[9]
        body = re.sub(r"\{[^}]*\}", " ", body).replace("\\N", " ").replace("\\h", " ")
        txt = _clean_text(body)
        if start is not None and end is not None and end > start and txt:
            cues.append({"start": round(start, 3), "end": round(end, 3), "text": txt})
    return cues


def parse_subtitle_text(text, ext=""):
    """Rileva il formato dal contenuto/estensione e restituisce (cues, words)."""
    raw = str(text or "")
    head = raw.lstrip()[:200]
    if head.startswith("WEBVTT") or ext.lower() in (".vtt",) or "-->" in raw[:4000]:
        if head.startswith("WEBVTT") or ext.lower() == ".vtt":
            return parse_vtt_text(raw)
    if "[Events]" in raw or ext.lower() in (".ass", ".ssa"):
        cues = parse_ass_text(raw)
        return cues, _estimate_words(cues)
    if "-->" in raw:
        cues = parse_srt_text(raw)
        if cues:
            return cues, _estimate_words(cues)
        cues, words = parse_vtt_text(raw)
        return cues, words
    cues = parse_srt_text(raw)
    return cues, _estimate_words(cues)


def transcribe(audio_path, progress_cb=None, language=None, task="transcribe"):
    """Trascrive l'audio a chunk da 30 s (progresso reale per chunk) e
    restituisce (cues, words) con timestamp per parola. progress_cb(frazione,
    chiave_messaggio) viene chiamato a ogni tappa se fornito: la chiave e'
    nel formato subs_* e la UI la traduce nella sua lingua.
    Se task == "translate" traduce in inglese (Whisper supporta solo en come
    destinazione). Solleva SubsError (con chiave) in caso di errore."""
    def _prog(frac, msg):
        if progress_cb is not None:
            try:
                progress_cb(float(frac), msg)
            except Exception:  # noqa: BLE001
                pass

    _prog(0.02, "subs_loading")
    pipe = _get_pipe()
    _prog(0.08, "subs_reading")
    audio = _load_audio_16k(audio_path)
    if len(audio) < 1600:
        raise SubsError("Audio troppo corto per i sottotitoli.", "subs_err_short")
    _prog(0.12, "subs_transcribing")
    import numpy as _np
    # anti-loop in generazione: penalita' per ripetizioni e divieto di
    # n-grammi ripetuti (le "frasi allucinate ripetute" spariscono alla radice)
    gen_kwargs = {"repetition_penalty": 1.15, "no_repeat_ngram_size": 3}
    # task="translate" (-> inglese) richiede che Whisper auto-detetti la lingua
    # sorgente: non si puo' forzare language insieme a translate.
    if task == "translate":
        gen_kwargs["task"] = "translate"
    elif language:
        gen_kwargs["language"] = language
    seg_n = 16000 * 30
    nseg = max(1, (len(audio) + seg_n - 1) // seg_n)
    words = []
    for i in range(nseg):
        seg = audio[i * seg_n:(i + 1) * seg_n]
        if len(seg) < 1600:
            break
        offset = i * seg_n / 16000.0
        # gate silenzi: su intro/pause strumentali Whisper spesso inventa
        # frasi ripetute; sotto soglia il segmento viene saltato
        rms = float(_np.sqrt(_np.mean(seg.astype(_np.float64) ** 2))) if len(seg) else 0.0
        if rms < 0.004:
            _prog(0.12 + 0.86 * (i + 1) / nseg, "subs_transcribing")
            continue
        try:
            out = pipe({"array": seg, "sampling_rate": 16000},
                       return_timestamps="word", chunk_length_s=30, generate_kwargs=gen_kwargs)
        except Exception:  # noqa: BLE001 - chunk problematico: si va avanti
            _prog(0.12 + 0.86 * (i + 1) / nseg, "subs_transcribing")
            continue
        for chunk in out.get("chunks") or []:
            ts = chunk.get("timestamp") or (None, None)
            try:
                start = float(ts[0]) if ts[0] is not None else None
                end = float(ts[1]) if len(ts) > 1 and ts[1] is not None else None
            except (TypeError, ValueError, IndexError):
                continue
            text = _clean_text(chunk.get("text"))
            if start is None or not text:
                continue
            if end is None or end <= start:
                end = start + 0.35
            words.append({"start": round(offset + start, 3), "end": round(offset + end, 3), "text": text})
        _prog(0.12 + 0.86 * (i + 1) / nseg, "subs_transcribing")
    if words:
        _prog(0.99, "subs_preparing")
        words = _cut_phrase_loops(_dedupe_words(words))
        cues, words = _dedupe_cues(_group_words(words), words)
        return cues, words
    # ripiego: modalita' a segmenti sull'intero audio
    cues = []
    try:
        out = pipe({"array": audio, "sampling_rate": 16000},
                   return_timestamps=True, chunk_length_s=30, generate_kwargs=gen_kwargs)
    except Exception as exc:  # noqa: BLE001
        raise SubsError(f"Trascrizione non riuscita: {exc}", "subs_err_failed") from exc
    for chunk in out.get("chunks") or []:
        ts = chunk.get("timestamp") or (None, None)
        try:
            start = float(ts[0]) if ts[0] is not None else None
            end = float(ts[1]) if len(ts) > 1 and ts[1] is not None else None
        except (TypeError, ValueError, IndexError):
            continue
        text = _clean_text(chunk.get("text"))
        if start is None or not text:
            continue
        if end is None or end <= start:
            end = start + 1.2
        cues.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    if not cues and _clean_text(out.get("text")):
        cues = [{"start": 0.0, "end": round(len(audio) / 16000.0, 3), "text": _clean_text(out.get("text"))}]
    cues, _ = _dedupe_cues(cues, [])
    _prog(0.99, "subs_preparing")
    return cues, []


def get_data(job_id, audio_path, force=False):
    """Dati in cache se presenti (con parole); se mancano le parole (cache v1)
    ritrascrive una sola volta per aggiornarla."""
    if not force:
        cached = load_data(job_id)
        if cached is not None and cached.get("words"):
            return cached
    cues, words = transcribe(audio_path)
    return save_data(job_id, {"cues": cues, "words": words})


def get_cues(job_id, audio_path, force=False):
    return get_data(job_id, audio_path, force=force)["cues"]


def _ass_time(seconds):
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s - h * 3600) // 60)
    sec = s - h * 3600 - m * 60
    return f"{h}:{m:02d}:{sec:05.2f}"


def _escape(text):
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _ass_color(hex_color, alpha=0):
    h = str(hex_color or "#ffffff").lstrip("#")
    if len(h) != 6:
        h = "ffffff"
    rr, gg, bb = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{bb}{gg}{rr}".upper()


def _wrap(text, width=WRAP_CHARS, max_lines=MAX_LINES):
    words = text.split()
    if not words:
        return ""
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        head = lines[:max_lines - 1]
        tail = " ".join(lines[max_lines - 1:])
        if len(tail) > width:
            tail = tail[:width - 1].rstrip() + "…"
        lines = head + [tail]
    return "\\N".join(_escape(ln) for ln in lines)


def _karaoke_text(cue_words, cue_start):
    """Testo ASS con highlight parola per parola (\\kf, durata in centesimi):
    la parola si 'accende' nel colore secondario mentre viene cantata.
    Le parole sono impacchettate in righe come _wrap."""
    lines, cur, cur_len = [], [], 0
    for w in cue_words:
        wl = len(w["text"]) + (1 if cur else 0)
        if cur and cur_len + wl > WRAP_CHARS:
            lines.append(cur)
            cur, cur_len = [], 0
            wl = len(w["text"])
        cur.append(w)
        cur_len += wl
    if cur:
        lines.append(cur)
    if len(lines) > MAX_LINES:
        lines = lines[:MAX_LINES]
    out_lines = []
    for li, line in enumerate(lines):
        parts = []
        for wi, w in enumerate(line):
            dur = max(2, int(round((w["end"] - w["start"]) * 100)))
            parts.append("{\\kf%d}%s" % (dur, _escape(w["text"])))
        out_lines.append(" ".join(parts))
    return "\\N".join(out_lines)


def build_ass(cues, style=None, words=None):
    """File ASS stilato e personalizzabile: font/colore/highlight/posizione
    da `style`; scurimento dietro al testo via ombra (BackColour, alpha da
    bg%) e contorno scuro. Con `words` usa l'highlight karaoke \\kf per
    parola. Risoluzione di riferimento 1280x720: ffmpeg/libass scala."""
    st = sanitize_style(style)
    align = st["align"]
    margin_v = 42 if align == 2 else 60
    style_line = (
        f"Style: Default,{st['font']},{st['size']},{_ass_color(st['color'])},{_ass_color(st['highlight'])},"
        f"&HAA000000,&H{round((100 - st['bg']) * 255 / 100):02X}000000,{st['bold']},0,0,0,100,100,0,0,1,"
        f"{st['outline']},2,{align},60,60,{margin_v},1"
    )
    header = (
        "[Script Info]\n"
        "Title: BlackBoneAI subtitles\n"
        "ScriptType: v4.00+\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "PlayResX: 1280\n"
        "PlayResY: 720\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"{style_line}\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    words = words or []
    events = []
    for c in cues or []:
        try:
            start = float(c.get("start", 0.0))
            end = float(c.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        text = _clean_text(c.get("text"))
        if not text or end <= start:
            continue
        cue_words = [w for w in words
                     if isinstance(w, dict) and start - 0.05 <= float(w.get("start", -1)) < end + 0.05
                     and _clean_text(w.get("text"))]
        body = _karaoke_text(cue_words, start) if cue_words else _wrap(text)
        events.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{body}")
    return header + "\n".join(events) + ("\n" if events else "")


def ensure_ass(job_id, audio_path, force=False, style=None):
    """Garantisce cues+parole (trascrivendo/aggiornando se serve), applica
    l'eventuale stile e (ri)genera l'ASS. Restituisce (data, percorso ASS)."""
    data = get_data(job_id, audio_path, force=force)
    if style is not None:
        data = save_data(job_id, {**data, "style": sanitize_style(style)})
    p = ass_path(job_id)
    p.write_text(build_ass(data["cues"], data["style"], data["words"]), encoding="utf-8")
    return data, p


def apply_style(job_id, style):
    """Aggiorna solo lo stile dei sottotitoli gia' trascritti e rigenera
    l'ASS (nessuna nuova trascrizione). None se il job non ha cache."""
    data = load_data(job_id)
    if data is None:
        return None
    data = save_data(job_id, {**data, "style": sanitize_style(style)})
    p = ass_path(job_id)
    p.write_text(build_ass(data["cues"], data["style"], data["words"]), encoding="utf-8")
    return data
