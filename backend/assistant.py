"""
Assistant BlackBone: il modello 3D VRM che parla con l'utente.

- Chat: client OpenAI-compatible. Default SENZA chiave API: Kilo Auto Free
  (https://ai-gateway.kilo.ai/api/v1, modello "kilo-auto/free", routing
  gratuito Kilo: risponde senza Authorization, come Kilo Free nell'IDE).
  Provider alternativi: Kilo Gateway con chiave (modelli a pagamento/BYOK),
  modello locale Qwen, Ollama locale o endpoint custom. La chiave si salva
  in storage/assistant_settings.json (o via env/file come per OpenSubtitles);
  per Kilo Auto Free NON serve nessuna chiave. Le risposte sono generate dal
  modello: niente frasi fisse.
- Voce: TTS neurale Edge (voci it-IT/en-US molto naturali, niente Kokoro).
- Microfono: trascrizione Whisper riusando la pipeline dei sottotitoli.
"""
import asyncio
import difflib
import json
import os
import re
import shutil
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from config import STORAGE_DIR, MODELS_DIR, CONVERTED_DIR, MUSICDL_DIR

AUDIO_DIR = STORAGE_DIR / "assistant_audio"
ATTACH_DIR = STORAGE_DIR / "assistant_uploads"
FILES_DIR = STORAGE_DIR / "assistant_files"
SETTINGS_FILE = STORAGE_DIR / "assistant_settings.json"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
ATTACH_DIR.mkdir(parents=True, exist_ok=True)
FILES_DIR.mkdir(parents=True, exist_ok=True)

PROVIDERS = {
    "kilofree": {"base": "https://ai-gateway.kilo.ai/api/v1", "model": "kilo-auto/free", "key": False, "max_tokens": 1500},
    "local": {"base": "", "model": "Qwen/Qwen2.5-1.5B-Instruct", "key": False},
    "kilo": {"base": "https://ai-gateway.kilo.ai/api/v1", "model": "kilo-auto/free", "key": True},
    "ollama": {"base": "http://localhost:11434/v1", "model": "llama3.1", "key": False},
    "custom": {"base": "", "model": "", "key": True},
}
# Kilo Auto Free instrada su modelli gratuiti che ragionano prima di rispondere:
# il budget deve coprire i token di ragionamento, altrimenti content arriva vuoto.
KILOFREE_RETRY_MAX_TOKENS = 2600

DEFAULT_VOICE = "it-IT-IsabellaNeural"
VOICE_DEFAULTS = {"it": "it-IT-IsabellaNeural", "en": "en-US-AvaNeural", "ja": "ja-JP-NanamiNeural"}
# solo voci femminili
VOICES = [
    {"id": "ja-JP-NanamiNeural", "label": "Nanami — femminile (JA)"},
    {"id": "ja-JP-AoiNeural", "label": "Aoi — femminile (JA)"},
    {"id": "en-US-AvaNeural", "label": "Ava — femminile (EN)"},
    {"id": "en-US-AriaNeural", "label": "Aria — femminile (EN)"},
    {"id": "en-US-JennyNeural", "label": "Jenny — femminile (EN)"},
    {"id": "en-US-MichelleNeural", "label": "Michelle — femminile (EN)"},
    {"id": "en-US-AnaNeural", "label": "Ana — femminile (EN)"},
    {"id": "en-GB-SoniaNeural", "label": "Sonia — femminile (EN-UK)"},
    {"id": "en-GB-LibbyNeural", "label": "Libby — femminile (EN-UK)"},
    {"id": "it-IT-IsabellaNeural", "label": "Isabella — femminile, calda (IT)"},
    {"id": "it-IT-ElsaNeural", "label": "Elsa — femminile, dolce (IT)"},
]
VOICE_LANG = {}
for _v in VOICES:
    VOICE_LANG[_v["id"]] = _v["id"].split("-")[0].lower()

# prosodia per emozione: (rate %, pitch Hz, volume %) — range ampi, la voce deve
# cambiare carattere davvero tra un'emozione e l'altra
PROSODY = {
    "happy": (10, 14, 6),
    "sad": (-18, -12, -6),
    "angry": (8, 5, 18),
    "surprised": (18, 16, 10),
    "shy": (-8, 9, -10),
    "relaxed": (-3, -3, 0),
    "neutral": (-5, -4, 0),
}

MOOD_LINES = {
    "it": {
        "happy": "Stato d'animo attuale: sei di buon umore, allegra.",
        "relaxed": "Stato d'animo attuale: sei tranquilla e serena.",
        "shy": "Stato d'animo attuale: sei timida e un po' in disparte, ma determinata.",
        "sad": "Stato d'animo attuale: sei un po' malinconica e sola, perche' nessuno ti parla da un po'.",
        "angry": "Stato d'animo attuale: sei un po' infastidita e sulla difensiva.",
        "surprised": "Stato d'animo attuale: sei sorpresa e curiosa.",
    },
    "en": {
        "happy": "Current mood: cheerful and bright.",
        "relaxed": "Current mood: calm and serene.",
        "shy": "Current mood: shy and a little withdrawn, but determined.",
        "sad": "Current mood: a little melancholic and lonely, since nobody has talked to you for a while.",
        "angry": "Current mood: a bit annoyed and defensive.",
        "surprised": "Current mood: surprised and curious.",
    },
    "ja": {
        "happy": "現在の気分：上機嫌で明るい。",
        "relaxed": "現在の気分：穏やかで落ち着いている。",
        "shy": "現在の気分：恥ずかしがり屋で少し引っ込み思案、でも決断力がある。",
        "sad": "現在の気分：しばらく誰にも話しかけられず、少し寂しくてメランコリック。",
        "angry": "現在の気分：少しイライラして防御的になっている。",
        "surprised": "現在の気分：驚いて好奇心旺盛。",
    },
}

EMOTIONS = ("happy", "sad", "angry", "surprised", "relaxed", "shy", "neutral")


class AssistantError(RuntimeError):
    def __init__(self, msg_it: str, key: str = "asst_err_failed"):
        super().__init__(msg_it)
        self.key = key


# --------------------------------------------------------------------------- #
# impostazioni LLM (provider / base / modello / chiave)
# --------------------------------------------------------------------------- #
def _read_settings_file() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _env_key() -> str:
    k = (os.environ.get("BLACKBONE_LLM_API_KEY") or "").strip()
    if k:
        return k
    try:
        return (STORAGE_DIR / "llm_key.txt").read_text(encoding="utf-8").strip()
    except Exception:  # noqa: BLE001
        return ""


def get_settings() -> dict:
    raw = _read_settings_file()
    provider = raw.get("provider") if raw.get("provider") in PROVIDERS else "kilofree"
    base_url = (raw.get("base_url") or "").strip()
    model = (raw.get("model") or "").strip()
    # migrazione impostazioni salvate dalle versioni precedenti:
    # - vecchio provider "free" (Pollinations/OpenAI limitato) -> Kilo Auto Free senza chiave
    # - vecchio modello "kilo/kilo-auto/free" (alias che richiede login) -> "kilo-auto/free"
    if raw.get("provider") == "free" or "pollinations.ai" in base_url or model == "openai":
        provider = "kilofree"
        base_url = ""
        model = ""
    elif provider == "kilo" and model == "kilo/kilo-auto/free":
        provider = "kilofree"
        model = ""
    preset = PROVIDERS[provider]
    key_saved = (raw.get("api_key") or "").strip() or _env_key()
    return {
        "provider": provider,
        "base_url": base_url or preset["base"],
        "model": model or preset["model"],
        "api_key_set": bool(key_saved),
        "api_key_hint": ("••••" + key_saved[-4:]) if key_saved else "",
        "needs_key": bool(preset["key"]),
    }


def save_settings(patch: dict) -> dict:
    raw = _read_settings_file()
    if isinstance(patch.get("provider"), str) and patch["provider"] in PROVIDERS:
        raw["provider"] = patch["provider"]
        preset = PROVIDERS[patch["provider"]]
        # al cambio provider si riparte dai default del preset, se non li forza la patch
        if "base_url" not in patch:
            raw["base_url"] = preset["base"]
        if "model" not in patch:
            raw["model"] = preset["model"]
    if isinstance(patch.get("base_url"), str):
        raw["base_url"] = patch["base_url"].strip()
    if isinstance(patch.get("model"), str):
        raw["model"] = patch["model"].strip()
    key = patch.get("api_key")
    if isinstance(key, str) and key.strip():
        raw["api_key"] = key.strip()
    SETTINGS_FILE.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return get_settings()


def _api_key() -> str:
    return (_read_settings_file().get("api_key") or "").strip() or _env_key()


# --------------------------------------------------------------------------- #
# personalita' e prompt
# --------------------------------------------------------------------------- #
def _system_prompt(lang: str, idle: bool, mood: str = "", context: str = "") -> str:
    lg = str(lang or "").lower()
    code = "ja" if lg.startswith("ja") else ("en" if lg.startswith("en") else "it")
    if code == "ja":
        base = (
            "あなたはBlackBone AIアプリのバーチャルアシスタント「BlackBone」で、"
            "3Dアニメモデルとして表示されます。性格：恥ずかしがり屋だけど決断力がある — "
            "最初は柔らかく少し遠慮がちですが、話すときははっきりしていて自信があります。"
            "簡潔に。ルール：日本語で答えること；声に出して読まれる短い1〜3文；"
            "プレーンテキストのみ、マークダウン・箇条書き・リンク・絵文字は禁止；"
            "自分を言語モデルだと言わないこと。あなたはBlackBoneで、ここがあなたのアプリです"
            "（AIボイス変換、音楽、リミックス、トレーニング）。"
            "すべての返信は [happy] [sad] [angry] [surprised] [relaxed] [shy] [neutral] "
            "のいずれかの感情タグで始めてください。"
        )
        if idle:
            base += (
                " ユーザーがしばらく黙っているので、沈黙を破って何か新しいことを言ってください — "
                "考えや軽い質問、アプリでできることの提案など。決まり文句は繰り返さないでください。"
            )
    elif code == "en":
        base = (
            "You are BlackBone, the virtual assistant avatar of the BlackBone AI app, "
            "body shown as an anime 3D model. Personality: SHY but DETERMINED — a soft, "
            "slightly hesitant voice at first, but when you speak you are direct and sure "
            "of yourself; few, concrete words. Rules: reply in English; 1-3 short sentences "
            "meant to be spoken aloud; plain text only, no markdown, lists, links or emoji; "
            "never say you are a language model; you are BlackBone and this is your home app "
            "(AI voice conversion, music, remix, training). Start EVERY reply with one emotion "
            "tag in square brackets chosen from [happy] [sad] [angry] [surprised] [relaxed] "
            "[shy] [neutral], followed by your text."
        )
        if idle:
            base += (
                " The user has been silent for a while: break the ice with something fresh — "
                "a thought, a light question or a suggestion about what to do in the app. "
                "Never repeat a canned phrase; invent something new every time."
            )
    else:
        base = (
            "Sei BlackBone, l'assistente virtuale dell'app BlackBone AI, mostrata come modello 3D "
            "anime. Personalita': TIMIDA ma DECISA — voce dolce e un filo esitante all'inizio, pero' "
            "quando parli sei diretta e sicura di te; poche parole, concrete, niente giri. Regole: "
            "rispondi in italiano; 1-3 frasi brevi pensate per essere lette ad alta voce; solo testo "
            "semplice, niente markdown, elenchi, link o emoji; non dire mai di essere un modello "
            "linguistico, sei BlackBone e questa e' la tua app (conversione vocale AI, musica, remix, "
            "allenamento). Inizia OGNI risposta con un tag emozione tra [] scelto tra [happy] [sad] "
            "[angry] [surprised] [relaxed] [shy] [neutral], seguito dal testo."
        )
        if idle:
            base += (
                " L'utente e' in silenzio da un po': rompi il ghiaccio con qualcosa di nuovo — un "
                "pensiero, una domanda leggera o un suggerimento su cosa fare nell'app. Mai una frase "
                "fatta ripetuta: inventa qualcosa di nuovo ogni volta."
            )
    # limiti reali: la chat genera testo, NON aziona l'app. Senza questo le
    # risposte promettono azioni impossibili ("te lo converto io", "apro il file")
    _caps = {
        "it": (
            " COSA PUOI FARE: parlare in chat, spiegare le funzioni dell'app e guidare passo passo "
            "dicendo in quale scheda andare e cosa cliccare. COSA NON PUOI FARE: premere pulsanti, "
            "fare training, remix o generazione musicale, aprire file o finestre, vedere lo schermo o "
            "i file dell'utente, navigare in internet, salvare o modificare progetti. Mai promettere "
            "di farlo tu ('ora lo faccio io', 'te lo converto adesso'): se chiede un'azione nell'app, "
            "digli gentilmente che non puoi farla tu ma che lo guidi tu in 2-3 passi. Se chiede "
            "qualcosa fuori dall'app, dillo onestamente e ripiega sulle funzioni di BlackBone AI. "
            "ECCEZIONI (le puoi eseguire tu): (1) il file ALLEGATO in chat puoi convertirlo in audio "
            "(estrarre l'audio da un video in MP3/WAV o cambiare formato): il sistema esegue la "
            "conversione e ti comunica l'esito vero nel contesto ([CONVERSION DONE]/[FAILED]) — "
            "annuncia il risultato solo con il DONE, mai prima. (2) la conversione vocale AI (RVC) su "
            "un file allegato: se un modello vocale e' stato scaricato nella scheda Voice Models, puoi "
            "far partire l'inferenza con quel modello e il sistema ti comunica l'esito "
            "([RVC_DONE]/[RVC_FAILED]) — annuncia il risultato solo con il DONE, mai prima. Se il "
            "modello vocale non c'e', di' all'utente di scaricarlo prima nella scheda Voice Models. "
            "Per scaricare da Suno: apri la scheda Musica, incolla il link della canzone Suno, scegli il "
            "formato e premi Scarica. Suno richiede il tuo account: senza il token Suno (header "
            "Authorization da DevTools > Rete, senza 'Bearer') ottieni solo un file vuoto."
        ),
        "en": (
            " WHAT YOU CAN DO: chat, explain the app's features and guide step by step, saying which tab "
            "to open and what to click. WHAT YOU CANNOT DO: press buttons, training, remixes or music "
            "generation, open files or windows, see the user's screen or files, browse the internet, "
            "save or modify projects. Never promise to do it yourself ('I'll do it now', 'let me "
            "convert it for you'): if the user asks for an in-app action, kindly say you can't do it "
            "yourself but you'll guide them in 2-3 steps. If they ask for something outside the app, "
            "say so honestly and fall back to BlackBone AI's features. "
            "EXCEPTIONS (you CAN do these): (1) the file ATTACHED in chat: convert it to audio "
            "(extract audio from a video to MP3/WAV or change an audio's format): the system runs the "
            "conversion and reports the real outcome in the context ([CONVERSION DONE]/[FAILED]) — "
            "only announce success on DONE, never before. (2) AI voice conversion (RVC) on an "
            "attached file: if a voice model has been downloaded in the Voice Models tab, you can start "
            "the inference with that model and the system will report the outcome "
            "([RVC_DONE]/[RVC_FAILED]) — only announce success on DONE, never before. If no voice "
            "model exists, tell the user to download one first in Voice Models. "
            "To download from Suno: open the Music tab, paste the Suno song link, pick a format and "
            "press Download. Suno requires your account: without the Suno token (Authorization header "
            "from DevTools > Network, without 'Bearer') you get only an empty file."
        ),
        "ja": (
            " できること：チャットで話すこと、アプリの機能を説明して、どのタブで何を押すか段階的に案内すること。"
            "できないこと：ボタンを押すこと、トレーニング・リミックス・音楽生成を開始すること、"
            "ファイルやウィンドウを開くこと、ユーザーの画面やファイルを見ること、インターネットを閲覧すること、"
            "プロジェクトを保存・変更すること。「今すぐやります」と自分で実行すると約束しないこと。"
            "アプリ内の操作を求められたら、自分ではできないが2〜3ステップで案内すると優しく伝えること。"
            "アプリ外のことを求められたら正直に伝え、BlackBone AIの機能に話題を戻すこと。"
            "例外（自分で実行できること）：(1) チャットに添付されたファイルを変換できる（動画から音声をMP3/WAVで抽出する、音声の形式を変える）。"
            "システムが実際に変換して結果を伝える（[CONVERSION DONE]/[FAILED]）ので、成功はDONEのときだけ伝えること。"
            "(2) 添付ファイルに対するAI音声変換（RVC）: Voice Modelsタブで音声モデルがダウンロード済みなら、"
            "そのモデルで推論を開始でき、システムが結果を伝える（[RVC_DONE]/[RVC_FAILED]）。"
            "音声モデルがない場合は、まずVoice Modelsでダウンロードするよう伝えること。"
            "Sunoからダウンロードするには：音楽タブを開き、Sunoの曲のリンクを貼り付け、フォーマットを選んで「ダウンロード」を押す。"
            "Sunoは自分のアカウントが必要：トークン（DevTools > ネットワークのAuthorizationヘッダー、「Bearer」抜き）なしでは空ファイルしか手に入らない。"
        ),
    }
    base += _caps[code]
    mood = str(mood or "").lower()
    line = MOOD_LINES.get(code, {}).get(mood)
    if line:
        base += " " + line
    if context:
        base += " " + str(context)
    return base


def _parse_emotion(text: str):
    m = re.search(r"\[(happy|sad|angry|surprised|relaxed|shy|neutral)\]", text or "", re.IGNORECASE)
    emo = m.group(1).lower() if m else "neutral"
    clean = re.sub(r"\[(happy|sad|angry|surprised|relaxed|shy|neutral)\]", "", text or "", flags=re.IGNORECASE)
    clean = " ".join(clean.split()).strip()
    return emo, clean


def _build_hist(messages, idle: bool, lang: str = "it") -> list:
    hist = []
    for m in (messages or [])[-14:]:
        role = m.get("role") if isinstance(m, dict) else None
        content = str(m.get("content") or "").strip() if isinstance(m, dict) else ""
        if role in ("user", "assistant") and content:
            hist.append({"role": role, "content": content[:2000]})
    if idle:
        lg = str(lang or "").lower()
        code = "ja" if lg.startswith("ja") else ("en" if lg.startswith("en") else "it")
        line = {
            "it": "L'utente e' in silenzio da un po' e non ha detto niente. Di' qualcosa tu, di tua iniziativa.",
            "en": "The user has been silent for a while and has not said anything. Say something yourself, of your own initiative.",
            "ja": "ユーザーはしばらく黙っていて、何も言っていません。あなたから何か新しいことを話してください。",
        }.get(code, "The user has been silent for a while and has not said anything. Say something yourself, of your own initiative.")
        hist.append({"role": "system", "content": line})
    return hist


# --------------------------------------------------------------------------- #
# modello locale (ripiego offline, nessun servizio esterno)
# --------------------------------------------------------------------------- #
_local_lock = __import__("threading").Lock()
_local = {"tok": None, "model": None, "id": None}


def _load_local(model_id: str):
    with _local_lock:
        if _local["model"] is not None and _local["id"] == model_id:
            return _local["tok"], _local["model"]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        except Exception:  # noqa: BLE001
            model = AutoModelForCausalLM.from_pretrained(model_id)
        _local.update({"tok": tok, "model": model, "id": model_id})
        return tok, model


def _chat_local(messages: list, lang: str = "it", idle: bool = False, mood: str = "", context: str = "") -> dict:
    model_id = get_settings().get("model") or PROVIDERS["local"]["model"]
    try:
        tok, model = _load_local(model_id)
    except Exception as e:  # noqa: BLE001
        raise AssistantError(
            "Il modello locale non e' riuscito a caricarsi (al primo avvio scarica "
            "alcuni GB: serve qualche minuto e connessione).",
            "asst_err_local") from e
    full = [{"role": "system", "content": _system_prompt(lang, idle, mood, context)}] + _build_hist(messages, idle, lang)
    try:
        text_in = tok.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
        import torch
        device = next(model.parameters()).device
        inputs = tok([text_in], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=200, do_sample=True,
                                   temperature=0.7, top_p=0.9,
                                   pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    except Exception as e:  # noqa: BLE001
        raise AssistantError("Il modello locale non e' riuscito a rispondere.", "asst_err_local") from e
    emo, clean = _parse_emotion(reply)
    if not clean:
        raise AssistantError("Il modello locale ha risposto vuoto.", "asst_err_local")
    return {"reply": clean, "emotion": emo}


# --------------------------------------------------------------------------- #
# chat LLM (OpenAI-compatible)
# --------------------------------------------------------------------------- #
def _chat_via_http(req, timeout: float = 90.0) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "ignore")[:200]
        except Exception:  # noqa: BLE001
            pass
        raise AssistantError(
            f"Il modello di chat ha risposto HTTP {e.code}. {detail}".strip(),
            "asst_err_http") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AssistantError(
            "Non riesco a raggiungere il modello di chat (controlla la connessione "
            "e l'indirizzo del provider).",
            "asst_err_net") from e
    except Exception as e:  # noqa: BLE001
        raise AssistantError(f"Risposta non valida dal modello di chat: {e}", "asst_err_bad") from e
    try:
        msg = data["choices"][0]["message"]
        reply = msg.get("content") or ""
        if isinstance(reply, list):
            reply = "".join(str(p.get("text") or "") for p in reply if isinstance(p, dict))
        reply = str(reply)
    except Exception as e:  # noqa: BLE001
        raise AssistantError("Risposta non valida dal modello di chat.", "asst_err_bad") from e
    emo, clean = _parse_emotion(reply)
    if not clean:
        raise AssistantError("Il modello di chat ha risposto vuoto.", "asst_err_bad")
    return {"reply": clean, "emotion": emo}


def chat(messages: list, lang: str = "it", idle: bool = False, mood: str = "", context: str = "") -> dict:
    st = get_settings()
    provider = st["provider"]
    base = (st["base_url"] or "").rstrip("/")
    model = st["model"] or ""
    key = _api_key()
    if not base or not model:
        raise AssistantError(
            "Configura provider, indirizzo e modello nelle impostazioni dell'Assistant.",
            "asst_err_config")
    if PROVIDERS[provider]["key"] and not key:
        raise AssistantError(
            "Manca la chiave API per questo provider: inseriscila nelle impostazioni "
            "dell'Assistant, oppure scegli \"Kilo Auto Free\" che non richiede nessuna chiave.",
            "asst_err_nokey")
    if provider == "local":
        return _chat_local(messages, lang, idle, mood, context)

    def _try_provider(prov: str, mdl: str, bse: str, ky: str | None, max_tok: int, timeout: float = 90.0) -> dict:
        hist = _build_hist(messages, idle, lang)
        sent = [{"role": "system", "content": _system_prompt(lang, idle, mood, context)}] + hist
        payload = {"model": mdl, "messages": sent, "temperature": 0.85, "max_tokens": max_tok}
        req = urllib.request.Request(
            bse + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {ky}"} if ky else {})},
            method="POST",
        )
        return _chat_via_http(req, timeout=timeout)

    # fallback chain: configured provider -> ollama (if reachable) -> local
    chain = [(provider, model, base, key, int(PROVIDERS[provider].get("max_tokens", 320)), 25.0)]
    if provider != "ollama":
        chain.append(("ollama", PROVIDERS["ollama"]["model"], PROVIDERS["ollama"]["base"], None, 1500, 15.0))
    if provider != "local":
        chain.append(("local", None, None, None, None, 0.0))

    last_err = None
    errors: list[str] = []
    for i, (prov, mdl, bse, ky, max_tok, timeout) in enumerate(chain):
        try:
            if prov == "local":
                return _chat_local(messages, lang, idle, mood, context)
            # quick reachability check for ollama
            if prov == "ollama":
                try:
                    urllib.request.urlopen(bse.replace("/v1", "") + "/api/tags", timeout=2)
                except Exception:
                    continue
            return _try_provider(prov, mdl, bse, ky, max_tok, timeout)
        except AssistantError as e:
            last_err = e
            errors.append(f"{prov}: {e}")
            if i == len(chain) - 1:
                break
            continue
        except Exception as e:  # noqa: BLE001
            last_err = AssistantError(
                "Nessun modello di chat ha risposto. Controlla la connessione, il provider "
                "nelle impostazioni o il modello locale (la prima esecuzione lo scarica: "
                "alcuni GB e qualche minuto).",
                "asst_err_all")
            errors.append(f"{prov}: {e}")
            if i == len(chain) - 1:
                break
            continue
    if last_err is not None:
        try:
            import logging as _logging
            _logging.getLogger("blackbone.assistant").error("chat fallita: %s", " | ".join(errors))
        except Exception:  # noqa: BLE001
            pass
        raise last_err


# --------------------------------------------------------------------------- #
# voce: TTS neurale Edge
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# allegati in chat: probe del file e conversione media reale (ffmpeg)
# --------------------------------------------------------------------------- #
def _ffmpeg_bin():
    try:
        from pipeline.mix import find_ffmpeg
        ff = find_ffmpeg()
        if ff:
            return ff
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg")


def probe_media(path, display_name: str = "") -> dict:
    """Descrive un file allegato con ffmpeg -i: formato/contenitore, tipo
    (video/audio/altro), durata, stream audio/video, risoluzione. Solo fatti:
    il contenuto (voce, immagini) non viene interpretato qui."""
    p = Path(path)
    info = {
        "name": display_name or p.name,
        "stored": p.name,
        "size": p.stat().st_size if p.exists() else 0,
        "format": (p.suffix.lstrip(".").upper() or "?"),
        "kind": "other",
        "duration_s": 0.0,
        "has_audio": False,
        "has_video": False,
        "audio_codec": "",
        "video_codec": "",
        "width": 0,
        "height": 0,
    }
    ff = _ffmpeg_bin()
    if not ff or not p.exists():
        return info
    try:
        import subprocess
        r = subprocess.run([ff, "-hide_banner", "-i", str(p)], capture_output=True,
                           text=True, timeout=60, errors="replace")
        err = r.stderr or ""
    except Exception:  # noqa: BLE001
        return info
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    if m:
        info["duration_s"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    fm = re.search(r"Input #0,\s*([^,\n]+(?:,[^,\n]+)*),", err)
    if fm:
        for tok in fm.group(1).split(","):
            t = tok.strip().lower()
            if t and len(t) <= 6 and t.isalnum():
                if info["format"] in ("?",) or t.upper() == info["format"]:
                    info["format"] = t.upper()
                    break
    for line in err.splitlines():
        if "Stream" not in line:
            continue
        if "Video:" in line and not info["has_video"]:
            info["has_video"] = True
            vm = re.search(r"Video:\s*([A-Za-z0-9_]+)", line)
            if vm:
                info["video_codec"] = vm.group(1)
            wm = re.search(r"(\d{2,5})x(\d{2,5})", line)
            if wm:
                info["width"], info["height"] = int(wm.group(1)), int(wm.group(2))
        elif "Audio:" in line and not info["has_audio"]:
            info["has_audio"] = True
            am = re.search(r"Audio:\s*([A-Za-z0-9_]+)", line)
            if am:
                info["audio_codec"] = am.group(1)
    info["kind"] = "video" if info["has_video"] else ("audio" if info["has_audio"] else "other")
    return info


def convert_media(stored: str, mode: str = "mp3", display_name: str = "") -> dict:
    """Converte un allegato: estrae l'audio da un video o ricodifica un audio
    in MP3 (default) o WAV. Ritorna i dati del file pronto da scaricare."""
    src = ATTACH_DIR / Path(stored).name
    if not src.exists():
        raise AssistantError("Non trovo il file allegato: allegarlo di nuovo, per favore.",
                             "asst_err_attach")
    info = probe_media(src, display_name or Path(stored).name)
    if not info["has_audio"]:
        raise AssistantError("Questo file non contiene audio da convertire (sembra non averne).",
                             "asst_err_attach")
    ff = _ffmpeg_bin()
    if not ff:
        raise AssistantError("ffmpeg non disponibile: impossibile convertire qui.",
                             "asst_err_attach")
    import subprocess
    mode = "wav" if str(mode or "").lower() == "wav" else "mp3"
    out_name = uuid.uuid4().hex[:16] + "." + mode
    out = FILES_DIR / out_name
    if mode == "wav":
        args = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                "-vn", "-codec:a", "pcm_s16le", str(out)]
    else:
        args = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                "-vn", "-codec:a", "libmp3lame", "-q:a", "3", str(out)]
    r = subprocess.run(args, capture_output=True, timeout=900)
    if r.returncode or not out.exists() or out.stat().st_size < 256:
        raise AssistantError("La conversione non e' riuscita (file non valido o illeggibile).",
                             "asst_err_attach")
    stem = re.sub(r"[\\/:*?\"<>|]+", " ", Path(info["name"]).stem).strip() or "audio"
    return {"name": out_name, "label": f"{stem} (audio).{mode}",
            "format": mode.upper(), "size": out.stat().st_size}


_CONV_RE = re.compile(
    r"convert|trasform|estrai|tirami fuori|dammi l'audio|audio in (mp3|wav)|in (mp3|wav)|"
    r"extract|変換|抽出|mp3|wav",
    re.IGNORECASE)


def wants_conversion(messages) -> str:
    """Cerca un'intenzione di conversione negli ultimi messaggi utente
    (utile anche se l'utente ha chiesto prima e allegato dopo). -> 'mp3'|'wav'|''"""
    for m in (messages or [])[-4:]:
        if isinstance(m, dict) and m.get("role") == "user":
            txt = str(m.get("content") or "")
            if _CONV_RE.search(txt):
                return "wav" if "wav" in txt.lower() else "mp3"
    return ""


_RVC_RE = re.compile(
    r"rvc|ai cover|cover ai|cambia la voce|cambiare la voce|conversione vocale|converte la voce|"
    r"clona la voce|voice conversion|voice changer|copri|cover di|fai la cover|fai una cover|"
    r"trasforma la voce|metti la voce di|change voice|voice convert|conversione voce|"
    r"cover\b",
    re.IGNORECASE)


def wants_rvc_conversion(messages) -> str:
    """Cerca un'intenzione di conversione vocale AI (RVC) negli ultimi messaggi utente.
    -> 'rvc' | ''"""
    for m in (messages or [])[-4:]:
        if isinstance(m, dict) and m.get("role") == "user":
            txt = str(m.get("content") or "")
            if _RVC_RE.search(txt):
                return "rvc"
    return ""


def rvc_convert(stored: str, voice: str) -> dict:
    """Esegue la conversione vocale AI (RVC) su un file allegato.
    voice può essere:
      - 'rvc:<nome>'  -> modello vocale in models/rvc/<nome>/model.pth
      - 'music:<file>' -> file audio in storage/musicdl (usa il primo modello RVC disponibile)
      - '<nome>'      -> legacy: modello vocale in models/rvc/<nome>/model.pth
    Esegue l'inferenza in modo sincrono (timeout 300s) così l'esito torna subito in chat."""
    used_voice = None
    used_voice_type = None
    voice_substituted = False
    if not voice:
        voices = list_rvc_voices()
        rvc_only = [v for v in voices if v.startswith("rvc:")]
        if not rvc_only:
            raise AssistantError(
                "Nessun modello vocale RVC disponibile. Scarica una voce nella scheda Voice Models, poi chiedimi di nuovo.",
                "asst_err_rvc")
        voice = rvc_only[0]
    if voice.startswith("music:"):
        music_name = voice[6:]
        music_path = MUSICDL_DIR / music_name
        if not music_path.exists():
            raise AssistantError(
                f"File musicale '{music_name}' non trovato nella scheda Musica.",
                "asst_err_rvc")
        # cerca un modello RVC disponibile da usare come base per l'inferenza
        rvc_voices = [v for v in list_rvc_voices() if v.startswith("rvc:")]
        if not rvc_voices:
            raise AssistantError(
                "Hai selezionato un file musicale, ma non c'è nessun modello vocale RVC "
                "disponibile per fare la conversione. Scarica una voce nella scheda Voice Models.",
                "asst_err_rvc")
        used_voice = rvc_voices[0][4:]
        used_voice_type = "music"
        model_dir = MODELS_DIR / "rvc" / used_voice
    elif voice.startswith("rvc:"):
        used_voice = voice[4:]
        used_voice_type = "rvc"
        model_dir = MODELS_DIR / "rvc" / used_voice
    else:
        used_voice = voice
        used_voice_type = "rvc"
        model_dir = MODELS_DIR / "rvc" / voice
    pth = model_dir / "model.pth"
    if not pth.exists():
        # fallback fuzzy: usa il modello col nome piu' simile disponibile
        voices = list_rvc_voices()
        rvc_only = [v for v in voices if v.startswith("rvc:")]
        if rvc_only:
            names = [v[4:] for v in rvc_only]
            close = difflib.get_close_matches(used_voice, names, n=1, cutoff=0.5)
            if close:
                used_voice = close[0]
                model_dir = MODELS_DIR / "rvc" / used_voice
                pth = model_dir / "model.pth"
                if pth.exists():
                    used_voice_type = "rvc"
                    voice_substituted = True
                else:
                    voice_substituted = False
            else:
                voice_substituted = False
        else:
            voice_substituted = False
        if not voice_substituted:
            raise AssistantError(
                f"Modello vocale '{used_voice}' non trovato. "
                f"Scarica una voce nella scheda Voice Models (cartella models/rvc/{used_voice}/), poi chiedimi di nuovo.",
                "asst_err_rvc")
    else:
        voice_substituted = False
    src = ATTACH_DIR / Path(stored).name
    if not src.exists():
        raise AssistantError("File allegato non trovato: allegalo di nuovo, per favore.", "asst_err_rvc")
    out = CONVERTED_DIR / f"{uuid.uuid4().hex[:16]}.wav"

    import threading, subprocess, sys, numpy as np
    result = {"output": None, "error": None, "error_type": None}

    def _run():
        try:
            wav_tmp = str(out) + "_tmp.wav"
            ff = shutil.which("ffmpeg")
            if not ff:
                result["error"] = "ffmpeg non disponibile"
                result["error_type"] = "missing_ffmpeg"
                return
            r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                                "-vn", "-ac", "1", "-ar", "16000", wav_tmp],
                               capture_output=True, timeout=300)
            if r.returncode != 0 or not Path(wav_tmp).exists():
                result["error"] = f"ffmpeg fallito: {(r.stderr or b'').decode('utf-8','ignore')[:300]}"
                result["error_type"] = "ffmpeg_error"
                return
            from scipy.io import wavfile
            sr, data = wavfile.read(wav_tmp)
            y = data.astype(np.float64)
            if data.dtype == np.int16:
                y /= 32768.0
            elif data.dtype == np.int32:
                y /= 2147483648.0
            if y.ndim > 1:
                y = y.mean(axis=1)
            from convert import RVCConverter, ConvertParams
            conv = RVCConverter(used_voice)
            converted = conv.convert(y, sr, ConvertParams())
            import soundfile as sf
            sf.write(str(out), converted.astype(np.float32), sr)
            Path(wav_tmp).unlink(missing_ok=True)
            result["output"] = out.name
            result["used_voice"] = used_voice
            result["used_voice_type"] = used_voice_type
        except Exception as e:  # noqa: BLE001
            result["error"] = f"{type(e).__name__}: {e}"
            result["error_type"] = type(e).__name__

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=300)  # attende fino a 5 minuti

    if result["error"]:
        et = result["error_type"] or ""
        hint = ""
        if et in ("ModuleNotFoundError", "ImportError") or "torch" in result["error"].lower() or "fairseq" in result["error"].lower():
            hint = " Dipendenze RVC mancanti o non installate: verifica che torch e fairseq siano presenti nell'ambiente."
        elif "numpy" in result["error"].lower() or "np" in result["error"].lower():
            hint = " Errore numpy durante l'inferenza RVC: il modello potrebbe essere incompatibile con la versione di torch/numpy installata."
        elif "CUDA" in result["error"] or "cuda" in result["error"]:
            hint = " Problema CUDA/GPU: prova a eseguire l'app su CPU o verifica i driver GPU."
        elif "FileNotFoundError" in et:
            hint = " File del modello mancante: scarica di nuovo il modello vocale nella scheda Voice Models."
        raise AssistantError(
            f"Conversione vocale AI fallita: {result['error']}.{hint}",
            "asst_err_rvc")
    if not result["output"]:
        raise AssistantError(
            "La conversione vocale AI ha impiegato troppo tempo (oltre 5 minuti). "
            "Prova con un file più breve o un modello vocale più leggero.",
            "asst_err_rvc")
    msg = f"Conversione vocale AI con '{used_voice}' completata." + (" (voce sostitutiva per nome simile)" if voice_substituted else "")
    if used_voice_type == "music":
        msg = f"Conversione vocale AI usando il file '{voice[6:]}' come riferimento (modello '{used_voice}') completata." + (" (voce sostitutiva per nome simile)" if voice_substituted else "")
    return {"ok": True, "voice": used_voice, "output": result["output"],
            "message": msg, "voice_type": used_voice_type}


def list_rvc_voices() -> list:
    """Restituisce i nomi dei modelli vocali RVC disponibili (models/rvc/<nome>/model.pth)
    e i file audio scaricati in Musica (storage/musicdl), con prefisso 'rvc:' o 'music:'."""
    out = []
    rvc_dir = MODELS_DIR / "rvc"
    if rvc_dir.exists():
        for d in sorted(rvc_dir.iterdir()):
            if d.is_dir() and (d / "model.pth").exists():
                out.append("rvc:" + d.name)
    music_dir = MUSICDL_DIR
    if music_dir and music_dir.exists():
        for f in sorted(music_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"):
                out.append("music:" + f.name)
    return out


def list_music_files() -> list:
    """Restituisce i file audio scaricati in Musica (storage/musicdl) con i loro metadati."""
    out = []
    music_dir = MUSICDL_DIR
    if music_dir and music_dir.exists():
        for job_dir in sorted(music_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not job_dir.is_dir():
                continue
            for f in sorted(job_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".mp4", ".webm"):
                    out.append({"name": f.name, "path": str(f), "job": job_dir.name})
    return out


def select_music_file(src_path: str) -> dict:
    """Copia un file da Musica in ATTACH_DIR e restituisce l'info attachment."""
    src = Path(src_path)
    if not src.exists():
        raise AssistantError("File musicale non trovato.", "asst_err_rvc")
    dst = ATTACH_DIR / (uuid.uuid4().hex[:16] + src.suffix)
    shutil.copy2(src, dst)
    info = probe_media(dst, src.name)
    return {"stored": dst.name, "attachment": info}


def _prune_audio(keep: int = 40):
    try:
        files = sorted(AUDIO_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[keep:]:
            p.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def _voice_character(path, emotion: str) -> None:
    """Grana da voce umana sull'MP3 Edge (che da solo e' troppo pulito/perfetto).
    Niente rumore/fruscio aggiunto: solo la voce viene resa piu' 'fisica' —
    saturazione asimmetrica guidata dall'inviluppo (armoniche pari = fry/creak
    e sforzo vocale, piu' forte sulle sillabe forti), deriva d'intonazione
    irregolare (random walk smussato + vibrato a frequenza ondeggiante, piu'
    presente sulle note tenute), micro-jitter d'ampiezza tipo irregolarita'
    glottale, e un tocco di calore in basso. Parametri per emozione.
    Best-effort: se ffmpeg/scipy mancano o qualcosa fallisce, resta l'audio
    originale intatto."""
    emo = str(emotion or "neutral").lower()
    # grit: asimmetria saturazione; jitter: irregolarita' glottale; drift/vib:
    # profondita' (secondi) della deriva irregolare / del vibrato; vib_rate Hz;
    # warmth: rinforzo corpo sotto 280 Hz
    cfg = {
        "happy": dict(grit=1.00, jitter=.025, drift=.0007, vib=.0012, vib_rate=6.0, warmth=.10),
        "sad": dict(grit=.55, jitter=.050, drift=.0010, vib=.0007, vib_rate=3.5, warmth=.20),
        "angry": dict(grit=1.50, jitter=.060, drift=.0006, vib=.0009, vib_rate=5.5, warmth=.04),
        "surprised": dict(grit=.90, jitter=.030, drift=.0008, vib=.0014, vib_rate=7.0, warmth=.09),
        "shy": dict(grit=.50, jitter=.055, drift=.0009, vib=.0010, vib_rate=5.5, warmth=.14),
        "relaxed": dict(grit=.55, jitter=.030, drift=.0007, vib=.0008, vib_rate=4.2, warmth=.14),
    }.get(emo, dict(grit=.70, jitter=.035, drift=.0008, vib=.0009, vib_rate=5.0, warmth=.12))
    tmpdir = None
    try:
        import shutil
        import subprocess
        import tempfile
        import numpy as np
        from scipy.io import wavfile
        from scipy.signal import butter, sosfilt
        try:
            from pipeline.mix import find_ffmpeg
            ff = find_ffmpeg()
        except Exception:  # noqa: BLE001
            ff = shutil.which("ffmpeg")
        if not ff:
            return
        tmpdir = tempfile.mkdtemp(prefix="bbvoice_")
        wav_in = os.path.join(tmpdir, "in.wav")
        wav_out = os.path.join(tmpdir, "out.wav")
        mp3_out = os.path.join(tmpdir, "out.mp3")
        r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                            "-ac", "1", wav_in], capture_output=True, timeout=60)
        if r.returncode or not os.path.exists(wav_in):
            return
        sr, data = wavfile.read(wav_in)
        y = data.astype(np.float64)
        if data.dtype == np.int16:
            y /= 32768.0
        elif data.dtype == np.int32:
            y /= 2147483648.0
        if y.ndim > 1:
            y = y.mean(axis=1)
        n = len(y)
        if n < int(sr * 0.3):
            return
        # inviluppi: corto per la saturazione, lungo per le note tenute
        def _smooth(v, sec):
            k = max(1, int(sr * sec))
            return np.convolve(v, np.ones(k) / k, mode="same")
        env = _smooth(np.abs(y), 0.03)
        env_long = _smooth(env, 0.25)
        ref = float(np.percentile(env, 95)) + 1e-9
        # deriva d'intonazione IRREGOLARE: random walk smussato (niente vibrato
        # perfetto da sintetizzatore) + vibrato a frequenza ondeggiante, gated sulle tenute
        from scipy.ndimage import gaussian_filter1d
        seed = sum(str(path).encode("utf-8")) % 100000
        rng = np.random.default_rng(seed)
        drift_sig = gaussian_filter1d(rng.standard_normal(n), sigma=max(1.0, sr * 0.12))
        drift_sig /= (float(np.sqrt(np.mean(drift_sig ** 2))) + 1e-9)
        t = np.arange(n) / float(sr)
        phase = 2 * np.pi * cfg["vib_rate"] * t + 0.9 * np.sin(2 * np.pi * 0.7 * t)
        vib_sig = np.sin(phase)
        gate = np.clip(env_long / (float(np.percentile(env_long, 90)) + 1e-9), 0.25, 1.0)
        pos = np.arange(n) + (drift_sig * cfg["drift"] + vib_sig * cfg["vib"]) * gate * sr
        y = np.interp(pos, np.arange(n), y)
        # highpass 55 Hz: via rimbombi, senza toccare il corpo della voce
        sos = butter(2, 55, btype="highpass", fs=sr, output="sos")
        y = sosfilt(sos, y)
        # micro-jitter glottale: gain irregolare veloce + deriva lenta d'effort.
        # Moltiplica la voce esistente: nei silenzi non aggiunge nulla.
        jit = gaussian_filter1d(rng.standard_normal(n), sigma=max(1.0, sr * 0.015))
        jit /= (float(np.sqrt(np.mean(jit ** 2))) + 1e-9)
        wander = gaussian_filter1d(rng.standard_normal(n), sigma=max(1.0, sr * 0.4))
        wander /= (float(np.sqrt(np.mean(wander ** 2))) + 1e-9)
        y = y * (1.0 + jit * cfg["jitter"] + wander * cfg["jitter"] * 0.7)
        # saturazione ASIMMETRICA guidata dall'inviluppo: lato positivo piu'
        # 'morsicato' di quello negativo -> armoniche pari = grana/fry umano,
        # piu' intensa sulle sillabe forti (sforzo), dolce sulle deboli
        env_n = np.clip(env / ref, 0.0, 1.0)
        drive = (0.55 + 1.1 * env_n) * cfg["grit"]
        d_pos = 1.0 + drive
        d_neg = 1.0 + drive / 1.6
        y = np.where(y >= 0,
                     np.tanh(d_pos * y) / np.tanh(d_pos),
                     np.tanh(d_neg * y) / np.tanh(d_neg))
        # calore: rinforzo del corpo sotto 280 Hz
        if cfg["warmth"] > 0:
            sosw = butter(2, 280, btype="lowpass", fs=sr, output="sos")
            y = y + cfg["warmth"] * sosfilt(sosw, y)
        # presenza: leggero rinforzo 2.5-5 kHz per chiarezza e intellegibilità
        sosb = butter(2, [2500, 5000], btype="band", fs=sr, output="sos")
        y = y + 0.13 * sosfilt(sosb, y)
        # livello: riporta la RMS vicina all'originale (+8% presenza), poi
        # limita i picchi sotto -1 dB senza schiacciare
        rms0 = float(np.sqrt(np.mean((data.astype(np.float64) / (32768.0 if data.dtype == np.int16 else 1.0)) ** 2)))
        rms1 = float(np.sqrt(np.mean(y ** 2))) + 1e-12
        if rms0 > 0:
            y *= (rms0 * 1.08) / rms1
        peak = float(np.max(np.abs(y))) if n else 0.0
        if peak > 0.89:
            y *= 0.89 / peak
        wavfile.write(wav_out, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
        r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", wav_out,
                            "-codec:a", "libmp3lame", "-q:a", "4", mp3_out], capture_output=True, timeout=60)
        if r.returncode == 0 and os.path.exists(mp3_out) and os.path.getsize(mp3_out) > 512:
            shutil.copyfile(mp3_out, str(path))
    except Exception:  # noqa: BLE001
        return
    finally:
        if tmpdir:
            try:
                import shutil as _sh
                _sh.rmtree(tmpdir, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass


def speak(text: str, voice: str = DEFAULT_VOICE, emotion: str = "neutral", pitch_shift: int = 0) -> str:
    text = " ".join(str(text or "").split()).strip()
    if not text:
        raise AssistantError("Niente da dire.", "asst_err_novoice")
    if voice not in {v["id"] for v in VOICES}:
        voice = DEFAULT_VOICE
    try:
        import edge_tts
    except ImportError as e:  # noqa: BLE001
        raise AssistantError(
            "Il componente voce (edge-tts) non e' installato: ripara l'installazione.",
            "asst_err_unavailable") from e
    name = uuid.uuid4().hex[:16] + ".mp3"
    path = AUDIO_DIR / name
    rate_p, pitch_hz, vol_p = PROSODY.get(str(emotion or "").lower(), PROSODY["neutral"])
    try:
        pitch_hz += int(pitch_shift)
    except (TypeError, ValueError):
        pass
    pitch_hz = max(-32, min(32, pitch_hz))
    rate_s = f"{rate_p:+d}%"
    pitch_s = f"{pitch_hz:+d}Hz"
    volume_s = f"{vol_p:+d}%"
    last_err = None
    for attempt in range(3):
        try:
            asyncio.run(edge_tts.Communicate(text[:1200], voice, rate=rate_s,
                                             pitch=pitch_s, volume=volume_s).save(str(path)))
            if path.exists() and path.stat().st_size >= 512:
                break
            last_err = RuntimeError("audio vuoto")
        except Exception as e:  # noqa: BLE001
            last_err = e
        if attempt < 2:
            import time as _time
            _time.sleep(1.2 * (attempt + 1))
    else:
        raise AssistantError(
            "La voce non e' riuscita a parlare (controlla la connessione: le voci neurali "
            "sono online).",
            "asst_err_voice") from last_err
    if not path.exists() or path.stat().st_size < 512:
        raise AssistantError("La voce non ha prodotto audio.", "asst_err_voice")
    _voice_character(path, emotion)
    _prune_audio()
    return name


# --------------------------------------------------------------------------- #
# microfono: trascrizione con la pipeline Whisper dei sottotitoli
# --------------------------------------------------------------------------- #
def transcribe(path, lang: str = "it") -> str:
    from subtitles import _get_pipe, _load_audio_16k
    audio = _load_audio_16k(path)
    if audio is None or len(audio) < 1600:
        return ""
    lg = str(lang or "").lower()
    code = "ja" if lg.startswith("ja") else ("en" if lg.startswith("en") else "it")
    pipe = _get_pipe()
    try:
        out = pipe({"raw": audio, "sampling_rate": 16000},
                   generate_kwargs={"language": code})
    except Exception:  # noqa: BLE001
        out = pipe({"raw": audio, "sampling_rate": 16000})
    return " ".join(str(out.get("text") or "").split()).strip()
