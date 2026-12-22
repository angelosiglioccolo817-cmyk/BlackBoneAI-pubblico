"""
Parametri di conversione: unica fonte di verita'.
La UI costruisce il pannello "Avanzate" leggendo CAPABILITIES (endpoint /capabilities),
quindi aggiungere un parametro = aggiungere una riga qui.
"""
from dataclasses import dataclass, asdict, fields, field

import json

import config

PITCH_METHODS = ("rmvpe", "crepe", "mangio_crepe", "harvest", "fcpe")
OUTPUT_FORMATS = ("wav", "flac", "mp3")
SEP_MODELS = ("htdemucs_ft", "htdemucs", "mdx23c", "uvr_mdx_net_voc_ft", "bs_roformer", "mel_band_roformer", "ensemble_bs_mel", "ensemble_all", "ensemble_mel_mdx")
OUTPUT_MODES = ("cover", "vocals", "original_vocals")
CHORUS_MODES = ("off", "split")
HARMONY_MODES = ("off", "terza", "quinta", "terza_quinta")
MIX_PRESET_NAMES = ("none", "pop", "rock", "lofi", "live")

# key, tipo, default, min, max, step, gruppo, etichetta, descrizione
_SPEC = [
    ("f0_up_key", "int", 0, -24, 24, 1, "base", "Tono (semitoni)",
     "Trasposizione. Voce maschile -> femminile: +12. Femminile -> maschile: -12."),
    ("auto_tune", "float", 0.20, 0.0, 1.0, 0.05, "base", "Correzione intonazione",
     "Porta l'intonazione sulle note giuste della tonalita' rilevata. 0 = spento, 0.5 = leggero, 1 = completo."),
    ("key_shift", "int", 0, -12, 12, 1, "base", "Cambio tonalita' della canzone (semitoni)",
     "Alza o abbassa tutta la canzone, voce e strumentale insieme, per adattarla alla tua estensione. "
     "0 = la tonalita' resta quella dell'originale."),
    ("index_rate", "float", config.RVC_INDEX_RATE, 0.0, 1.0, 0.05, "base", "Somiglianza al modello",
     "Quanto usare l'indice del modello. Alto = piu' simile al target, ma puo' introdurre artefatti."),
    ("protect", "float", config.RVC_PROTECT, 0.0, 0.5, 0.01, "base", "Protezione consonanti",
     "Protegge consonanti e respiri. 0.5 = nessuna protezione, valori bassi = piu' protezione."),
    ("filter_radius", "int", 5, 0, 7, 1, "avanzate", "Smussatura pitch",
     "Filtro mediano sul pitch. Utile su voci instabili; >=3 riduce le stonature improvvise."),
    ("rms_mix_rate", "float", 0.35, 0.0, 1.0, 0.05, "avanzate", "Dinamica originale",
     "0 = mantiene il volume della voce originale, 1 = volume del modello (piu' piatto)."),
    ("vocal_gain_db", "float", 0.0, -12.0, 12.0, 0.5, "mix", "Volume voce (dB)", "Alza o abbassa la voce nel mix."),
    ("inst_gain_db", "float", 0.0, -12.0, 12.0, 0.5, "mix", "Volume strumentale (dB)", "Alza o abbassa la base nel mix."),
    ("reverb", "float", 0.0, 0.0, 1.0, 0.05, "mix", "Riverbero voce", "Quantita' di riverbero aggiunto alla voce."),
    ("highpass_hz", "int", 0, 0, 400, 10, "mix", "Taglia bassi sulla voce (Hz)",
     "Filtro passa-alto: toglie rimbombi e rumori gravi. 0 = spento; 80-120 Hz e' tipico."),
    ("vocal_comp", "float", 0.30, 0.0, 1.0, 0.05, "mix", "Compressione voce",
     "Rende il volume della voce piu' uniforme: utile se alcune frasi sono troppo basse o troppo forti."),
    ("echo", "float", 0.30, 0.0, 1.0, 0.05, "mix", "Eco voce", "Ripetizioni leggere che si spengono (circa 1/8 di battuta)."),
    ("double_voice", "float", 0.25, 0.0, 1.0, 0.05, "mix", "Voce doppiata (stereo)",
     "Aggiunge due copie leggermente sfasate a sinistra e destra: voce piu' larga e piena."),
    ("fade_in_s", "float", 2.5, 0.0, 10.0, 0.5, "mix", "Dissolvenza iniziale (s)", "Il brano parte in dissolvenza."),
    ("fade_out_s", "float", 3.5, 0.0, 15.0, 0.5, "mix", "Dissolvenza finale (s)", "Il brano finisce in dissolvenza."),
    ("duet_pitch2", "int", 0, -24, 24, 1, "duetto", "Tono della voce 2 (semitoni)",
     "Trasposizione della seconda voce rispetto alla prima: 0 = stessa melodia, +12 = un'ottava sopra, +4 / +7 = armonia."),
    ("duet_balance", "float", 0.5, 0.0, 1.0, 0.05, "duetto", "Bilanciamento voce 1 / voce 2",
     "0 = solo la voce 1, 1 = solo la voce 2, al centro suonano ugualmente forte."),
    ("duet_width", "float", 0.6, 0.0, 1.0, 0.05, "duetto", "Apertura stereo del duetto",
     "0 = le due voci al centro, 1 = una tutta a sinistra e una tutta a destra."),
    ("duet_delay_ms", "float", 0.0, 0.0, 100.0, 5.0, "duetto", "Ritardo voce 2 (ms)",
     "Micro-ritardo della seconda voce per effetto coro: 0 = sovrapposte, 15-40 = effetto coro."),
    ("chorus_amount", "float", 1.00, 0.0, 1.0, 0.05, "duetto", "Separazione dei cori",
     "Quanto staccare i cori dalla voce principale (1 = massima separazione). "
     "Vale solo con 'Separa i cori' attivo: la voce principale viene convertita, i cori restano originali."),
    ("harmony_gain", "float", 0.65, 0.0, 1.0, 0.05, "duetto", "Volume delle armoniche",
     "Quanto sono presenti le voci di armonia rispetto alla voce principale. 0 = solo la voce principale."),
    ("harmony_width", "float", 0.7, 0.0, 1.0, 0.05, "duetto", "Apertura stereo delle armoniche",
     "0 = le armoniche al centro, 1 = una a sinistra e una a destra."),
    ("chorus_stack", "int", 0, 0, 8, 1, "duetto", "Voci in stile coro (copie)",
     "4-8 copie leggermente diverse della stessa voce, da usare sui ritornelli. 0 = spento."),
    ("chorus_spread", "float", 0.6, 0.0, 1.0, 0.05, "duetto", "Differenza tra le voci del coro",
     "Quanto le copie del coro si discostano dalla voce principale (intonazione, ritardo, posizione stereo)."),
    ("reverb_room", "float", 0.35, 0.0, 1.0, 0.05, "mix", "Grandezza stanza",
     "Durata del riverbero: basso = stanza piccola, alto = sala grande. Ha effetto solo con il riverbero attivo."),
    ("demucs_shifts", "int", 5, 0, 5, 1, "qualita", "Shifts separazione",
     "Piu' shifts = separazione migliore ma piu' lenta (ogni shift raddoppia circa il tempo)."),
    ("demucs_overlap", "float", 0.35, 0.1, 0.5, 0.05, "qualita", "Overlap separazione",
     "Sovrapposizione tra le finestre di Demucs. Piu' alto = meno artefatti, piu' lento."),
    ("vocal_clean", "float", 0.50, 0.0, 1.0, 0.05, "avanzate", "Pulizia della voce (prima della conversione)",
     "Gate morbido sulla voce separata: toglie code di riverbero e soffi. "
     "Una voce pulita all'ingresso dà una conversione molto piu' pulita."),
    ("vibrato", "float", 0.00, 0.0, 1.0, 0.05, "avanzate", "Vibrato ed espressione",
     "0 = stabilizza il pitch e addolcisce i salti, 1 = lascia il vibrato com'e'. 0.6 = equilibrio."),
    ("tempo", "float", 1.0, 0.7, 1.4, 0.01, "mix", "Velocita' del brano",
     "1 = velocita' originale, 0.85 = slowed, 1.25 = nightcore. Il tono non cambia."),
    ("orig_mix", "float", 0.05, 0.0, 0.3, 0.01, "mix", "Voce originale sotto la convertita",
     "Aggiunge una parte della voce vera (fino al 30%) sotto la voce convertita: restano respiri, "
     "consonanti e naturalezza, e si nascondono gli artefatti. 0 = solo la voce convertita."),
    ("breath", "float", 0.55, 0.0, 1.0, 0.05, "mix", "Attenua i respiri",
     "0 = i respiri restano naturali, 1 = spariscono quasi del tutto."),
    ("de_ess", "float", 0.55, 0.0, 1.0, 0.05, "mix", "De-esser (sibilanti)",
     "Attenua le 's' e gli altri suoni sibilanti troppo acuti."),
    ("vocaloid_amount", "float", 1.00, 0.0, 1.0, 0.05, "mix", "Intensita' Vocaloid",
     "Quanto e' forte l'effetto Vocaloid: 0 = appena accennato, 1 = molto sintetico/robotico. "
     "Serve che 'Voce stile Vocaloid' sia attivo."),
    ("pitch_stabilize", "float", 0.15, 0.0, 1.0, 0.05, "avanzate", "Stabilizza pitch",
     "Appiattisce i salti di intonazione tra le note (anti autotune mal fatto). 0 = nessun effetto, "
     "1 = voce blocca sulle note centro (molto sintetica, zero vibrato)."),

]

# parametri a scelta / on-off (non sono slider)
_CHOICES = [
    ("pitch_method", "avanzate", "Metodo pitch", "RMVPE e' il piu' preciso su vibrato e falsetto.",
     [("rmvpe", "RMVPE (consigliato)"), ("crepe", "Crepe"), ("mangio_crepe", "Mangio-Crepe (SOTA)"), ("harvest", "Harvest"), ("fcpe", "FCPE (Fast Context-aware)")], config.PITCH_METHOD),
    ("sep_model", "qualita", "Modello di separazione",
     "UVR-MDX-NET Voc FT usa audio-separator e viene scaricato al primo utilizzo. "
     "Usa l'accelerazione ONNX disponibile; qualità e velocità variano rispetto a Demucs e RoFormer.",
     [("htdemucs_ft", "htdemucs_ft (qualita')"), ("htdemucs", "htdemucs (veloce)"),
      ("mdx23c", "MDX23C (ONNX, alternativa)"), ("uvr_mdx_net_voc_ft", "UVR-MDX-NET Voc FT (audio-separator)"),
      ("bs_roformer", "BS-RoFormer (audio-separator)"),
      ("mel_band_roformer", "Mel-Band RoFormer (audio-separator)"), ("ensemble_bs_mel", "Ensemble BS-RoFormer + Mel-Band RoFormer (Studio)"),
      ("ensemble_all", "Ensemble ALL BS-RoFormer + htdemucs_ft (Max Quality)"),
      ("ensemble_mel_mdx", "Ensemble BS-RoFormer + Demucs (Cross-Spectrum)")], config.DEMUCS_MODEL),
    ("output_mode", "mix", "Cosa esportare",
     "Cover completa, voce convertita oppure voce originale separata senza conversione o effetti. "
     "La voce originale viene esportata in WAV.",
     [("cover", "Cover completa"), ("vocals", "Solo voce convertita"),
      ("original_vocals", "Solo voce originale (WAV)")], "cover"),
    ("chorus_mode", "duetto", "Separa i cori",
     "Converte solo la voce principale e lascia i cori di accompagnamento originali. "
     "Funziona bene quando i cori sono panati ai lati (come nei mix ben registrati).",
     [("off", "No (converti tutto)"), ("split", "Si (cori originali)")], "off"),
    ("harmony_mode", "duetto", "Armonie automatiche",
     "Dalla voce convertita crea una seconda e una terza voce a terza e a quinta sopra: "
     "il classico coro di armonia. La terza segue il modo della canzone (minore o maggiore).",
     [("off", "Nessuna"), ("terza", "Terza"), ("quinta", "Quinta"), ("terza_quinta", "Terza + quinta")], "off"),
    ("mix_preset", "mix", "Preset di mix (genere)",
     "Un click regola riverbero, compressione ed eco come nel genere scelto. "
     "Gli slider restano modificabili: il preset parte da questi valori.",
     [("none", "Nessuno (uso i cursori)"), ("pop", "Pop"), ("rock", "Rock"),
      ("lofi", "Lo-fi"), ("live", "Live in sala")], "none"),
    ("style", "mix", "Stile pronto",
     "Un click imposta velocita', tono, filtri ed effetti per uno stile molto usato. "
     "Dopo puoi cambiare i singoli cursori come vuoi.",
     [("none", "Nessuno"), ("slowed", "Slowed + reverb"), ("nightcore", "Nightcore"),
      ("acustica", "Acustica"), ("lofi", "Lo-fi"), ("live", "Live in sala"),
      ("telefono", "Telefono / radio")], "none"),
]
_BOOLS = [
    ("use_cache", "qualita", "Riusa separazioni gia' fatte",
     "La stessa canzone con gli stessi parametri non viene separata due volte.", True),
    ("auto_tone", "base", "Tono ideale per la voce",
     "Sposta la voce nella tonalita' in cui il modello rende meglio (il registro viene dedotto "
     "dai dati di addestramento). La correzione viene applicata alla voce, non alla base.", False),
    ("lofi_color", "mix", "Colore lo-fi",
     "Nastri vintage: voce piu' scura, leggermente satura e con un soffio di rumore.", False),
    ("octave_guard", "avanzate", "Correzione dei salti di ottava",
     "Quando il pitch salta di un'ottava (errore tipico della conversione) viene riportato al valore vicino. "
     "Di default spento: puo' creare effetto autotune su voci con cambi di tonalita'.", False),
    ("expressive", "avanzate", "Voce espressiva (realismo v2)",
     "Conversione piu' naturale: pitch RMVPE, indice soft, trapianto di prosodia "
     "(micro-intonazione e vibrato originali sulla voce convertita, sincronismo "
     "intatto), timbro corretto verso le risonanze vere, consonanti e respiro "
     "veri dosati istante per istante, pulizia di click e fruscio. Fa suonare "
     "la voce semi-realistica.", True),
    ("phone_band", "mix", "Effetto telefono / radio",
     "Voce filtrata come se passasse dal telefono (300-3400 Hz).", False),
    ("remove_backing_vocals", "qualita", "Rimuovi cori e sottofondo dalla voce",
     "Dopo la separazione, prova a isolare solo la voce principale togliendo cori e sottofondo vocale (richiede UVR BVE installato dalla scheda Scarica).", False),
    ("vocaloid_mode", "mix", "Voce stile Vocaloid",
     "Intonazione quantizzata alle semitoni esatte, vibrato quasi azzerato e alti brillanti: il timbro sintetico di Vocaloid senza bisogno di un modello dedicato.", False),
]

PRESETS = {
    "veloce":   {"demucs_shifts": 0, "demucs_overlap": 0.1, "index_rate": 0.5, "filter_radius": 3,
                 "sep_model": "htdemucs"},
    "bilanciato": {},
    "massima":  {
        "sep_model": "ensemble_all",
        "demucs_shifts": 3,
        "demucs_overlap": 0.5,
        "pitch_method": "rmvpe",
        "index_rate": 0.35,
        "protect": 0.25,
        "filter_radius": 5,
    },
}

# preset di mix per genere: regolano riverbero, compressione, eco e carattere del suono.
# "lofi_color" e' l'unico campo non numerico (accende il colore vintage).
MIX_PRESETS = {
    "pop":  {"reverb": 0.15, "reverb_room": 0.35, "vocal_comp": 0.45, "echo": 0.10,
             "double_voice": 0.25, "highpass_hz": 90, "lofi_color": False},
    "rock": {"reverb": 0.05, "reverb_room": 0.25, "vocal_comp": 0.60, "echo": 0.05,
             "double_voice": 0.15, "highpass_hz": 100, "lofi_color": False},
    "lofi": {"reverb": 0.20, "reverb_room": 0.50, "vocal_comp": 0.30, "echo": 0.20,
             "double_voice": 0.35, "highpass_hz": 70, "lofi_color": True},
    "live": {"reverb": 0.35, "reverb_room": 0.80, "vocal_comp": 0.30, "echo": 0.15,
             "double_voice": 0.20, "highpass_hz": 80, "lofi_color": False},
}

# stili pronti: un click imposta velocita', tono, filtri ed effetti per uno stile usato spesso.
STYLES = {
    "none": {},
    "slowed": {"tempo": 0.85, "reverb": 0.40, "reverb_room": 0.75, "vocal_comp": 0.15, "echo": 0.05},
    "nightcore": {"tempo": 1.25, "f0_up_key": 3, "vocal_comp": 0.35, "double_voice": 0.20,
                  "highpass_hz": 100},
    "acustica": {"tempo": 1.0, "reverb": 0.22, "reverb_room": 0.45, "vocal_comp": 0.10,
                 "echo": 0.0, "double_voice": 0.08, "highpass_hz": 80},
    "lofi": {"tempo": 0.95, "reverb": 0.20, "vocal_comp": 0.30, "echo": 0.20,
             "double_voice": 0.35, "highpass_hz": 70, "lofi_color": True},
    "live": {"tempo": 1.0, "reverb": 0.35, "reverb_room": 0.80, "vocal_comp": 0.30, "echo": 0.15,
             "double_voice": 0.20, "highpass_hz": 80},
    "telefono": {"tempo": 1.0, "vocal_comp": 0.45, "echo": 0.0, "double_voice": 0.0,
                 "highpass_hz": 100, "phone_band": True},
}
STYLE_NAMES = tuple(STYLES)


@dataclass
class ConvertParams:
    f0_up_key: int = 0
    auto_tune: float = 0.0
    auto_tone: bool = False
    key_tonic: int = -1          # -1 = non ancora rilevato (lo deduce chi chiama la conversione)
    key_mode: str = "major"
    index_rate: float = config.RVC_INDEX_RATE
    protect: float = config.RVC_PROTECT
    filter_radius: int = 3
    rms_mix_rate: float = 0.25
    pitch_method: str = config.PITCH_METHOD
    vocal_gain_db: float = 0.0
    inst_gain_db: float = 0.0
    reverb: float = 0.0
    reverb_room: float = 0.35
    duet_pitch2: int = 0
    duet_balance: float = 0.5
    duet_width: float = 0.6
    duet_delay_ms: float = 0.0
    chorus_mode: str = "split"
    chorus_amount: float = 1.00
    harmony_mode: str = "off"
    harmony_gain: float = 0.65
    harmony_width: float = 0.7
    chorus_stack: int = 0
    chorus_spread: float = 0.6
    key_shift: int = 0
    mix_preset: str = "none"
    lofi_color: bool = False
    sections: list = field(default_factory=list)   # [{start, end, model}] in secondi
    plugins: list = field(default_factory=list)    # id dei plugin da applicare alla voce
    vocal_comp: float = 0.30
    echo: float = 0.30
    double_voice: float = 0.25
    fade_in_s: float = 2.5
    fade_out_s: float = 3.5
    preview: bool = False
    preview_start: float = 0.0
    preview_len: float = 20.0
    highpass_hz: int = 0
    sep_model: str = config.DEMUCS_MODEL
    output_mode: str = "cover"
    use_cache: bool = True
    demucs_shifts: int = 5
    demucs_overlap: float = 0.35
    remove_backing_vocals: bool = False
    output_format: str = "wav"
    target_lufs: float = config.TARGET_LUFS
    vocal_clean: float = 0.50
    vibrato: float = 0.60
    octave_guard: bool = False
    tempo: float = 1.0
    orig_mix: float = 0.12
    breath: float = 0.30
    de_ess: float = 0.35
    phone_band: bool = False
    style: str = "none"
    voice_source_split: bool = True
    expressive: bool = True

    def to_dict(self):
        return asdict(self)


def parse_params(raw: dict | None) -> ConvertParams:
    """Valida e porta nei limiti i valori ricevuti dalla UI (stringhe incluse). Ignora chiavi sconosciute."""
    raw = dict(raw or {})
    p = ConvertParams()
    for key, typ, default, lo, hi, _step, *_ in _SPEC:
        if key in raw and raw[key] not in (None, ""):
            try:
                v = int(float(raw[key])) if typ == "int" else float(raw[key])
            except (TypeError, ValueError):
                raise ValueError(f"Valore non valido per {key}: {raw[key]!r}")
            if v != v:  # NaN
                raise ValueError(f"Valore non valido per {key}")
            setattr(p, key, max(lo, min(hi, v)))
    pm = str(raw.get("pitch_method", p.pitch_method)).lower()
    if pm not in PITCH_METHODS:
        raise ValueError(f"pitch_method deve essere uno tra {PITCH_METHODS}")
    p.pitch_method = pm
    sm = str(raw.get("sep_model", p.sep_model))
    if sm not in SEP_MODELS:
        # modelli di fine-tuning personalizzati in models/separation/<nome>.pt
        if sm.startswith("ft_"):
            ft_path = config.MODELS_DIR / "separation" / f"{sm[3:]}.pt"
            if not ft_path.exists():
                raise ValueError(f"Modello di fine-tuning '{sm}' non trovato in models/separation/.")
        else:
            raise ValueError(f"sep_model deve essere uno tra {SEP_MODELS} o un modello fine-tuning (ft_nome).")
    p.sep_model = sm
    om = str(raw.get("output_mode", p.output_mode))
    if om not in OUTPUT_MODES:
        raise ValueError(f"output_mode deve essere uno tra {OUTPUT_MODES}")
    p.output_mode = om
    cm = str(raw.get("chorus_mode", p.chorus_mode))
    if cm not in CHORUS_MODES:
        raise ValueError(f"chorus_mode deve essere uno tra {CHORUS_MODES}")
    p.chorus_mode = cm
    hm = str(raw.get("harmony_mode", p.harmony_mode))
    if hm not in HARMONY_MODES:
        raise ValueError(f"harmony_mode deve essere uno tra {HARMONY_MODES}")
    p.harmony_mode = hm
    mp = str(raw.get("mix_preset", p.mix_preset))
    if mp not in MIX_PRESET_NAMES:
        raise ValueError(f"mix_preset deve essere uno tra {MIX_PRESET_NAMES}")
    p.mix_preset = mp
    st = str(raw.get("style", p.style))
    if st not in STYLE_NAMES:
        raise ValueError(f"style deve essere uno tra {STYLE_NAMES}")
    p.style = st
    for key in ("lofi_color", "use_cache", "auto_tone", "preview", "octave_guard", "phone_band",
                "voice_source_split", "expressive", "remove_backing_vocals", "vocaloid_mode"):
        if key in raw:
            v = raw[key]
            val = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            setattr(p, key, val)
    for key, lo, hi in (("preview_start", 0.0, 36000.0), ("preview_len", 5.0, 60.0)):
        if key in raw and raw[key] not in (None, ""):
            try:
                v = float(raw[key])
            except (TypeError, ValueError):
                raise ValueError(f"Valore non valido per {key}: {raw[key]!r}")
            if v != v:
                raise ValueError(f"Valore non valido per {key}")
            setattr(p, key, max(lo, min(hi, v)))
    if 0 < p.highpass_hz < 30:
        p.highpass_hz = 0
    fmt = str(raw.get("output_format", p.output_format)).lower()
    if fmt not in OUTPUT_FORMATS:
        raise ValueError(f"output_format deve essere uno tra {OUTPUT_FORMATS}")
    p.output_format = fmt
    if "target_lufs" in raw and raw["target_lufs"] not in (None, ""):
        p.target_lufs = max(-30.0, min(-6.0, float(raw["target_lufs"])))
    p.sections = _parse_sections(raw.get("sections"))
    p.plugins = _parse_plugins(raw.get("plugins"))
    _apply_bundle(p, STYLES.get(p.style) or {})
    _apply_bundle(p, MIX_PRESETS.get(p.mix_preset) or {})
    return p


def _parse_plugins(raw) -> list:
    """Plugin da applicare: lista di id (o stringa separata da virgole)."""
    if raw in (None, "", [], {}):
        return []
    if isinstance(raw, str):
        raw = [x for x in raw.split(",") if x.strip()]
    if not isinstance(raw, list):
        return []
    out = []
    for x in raw:
        s = str(x).strip()
        if s and s not in out:
            out.append(s[:64])
    return out[:20]


def _parse_sections(raw) -> list:
    """Sezioni = lista di {start, end, model} in secondi (voce diversa per ogni sezione)."""
    if raw in (None, "", [], {}):
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise ValueError("Le sezioni non sono un JSON valido")
    if not isinstance(raw, list):
        raise ValueError("Le sezioni devono essere una lista")
    out = []
    for s in raw:
        if not isinstance(s, dict):
            continue
        try:
            start = float(s.get("start", 0.0))
            end = float(s.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if end <= start or start < 0:
            continue
        out.append({"start": round(start, 3), "end": round(end, 3),
                    "model": str(s.get("model") or "")[:64]})
    out.sort(key=lambda x: x["start"])
    return out


def _defaults_map() -> dict:
    d = {k: v for (k, _t, v, *_r) in _SPEC}
    for (k, _g, _l, _h, _o, v) in _CHOICES:
        d[k] = v
    for (k, _g, _l, _h, v) in _BOOLS:
        d[k] = v
    return d


def _apply_bundle(p: ConvertParams, bundle: dict) -> None:
    """Applica un pacchetto di valori (stile, preset di mix) SOLO dove l'utente non ha scelto altro.

    Se un parametro e' ancora al suo valore di partenza, il pacchetto lo sovrascrive:
    cosi' lo stile "slowed" prepara tutto, ma un cursore mosso a mano resta mosso.
    """
    if not bundle:
        return
    defaults = _defaults_map()
    for key, val in bundle.items():
        cur = getattr(p, key, None)
        if cur is None:
            continue
        base = defaults.get(key)
        if isinstance(val, bool) or isinstance(base, bool):
            if bool(cur) != bool(base):
                continue
        elif abs(float(cur) - float(base)) > 1e-9:
            continue
        setattr(p, key, val)


def capabilities() -> dict:
    # modelli di fine-tuning separazione automaticamente scoperti
    ft_models = []
    sep_dir = config.MODELS_DIR / "separation"
    if sep_dir.exists():
        for p in sorted(sep_dir.glob("*.pt")):
            ft_models.append((f"ft_{p.stem}", f"Fine-Tuning: {p.stem}"))

    choices = [
        {"key": k, "group": g, "label": l, "help": h, "options": [{"value": v, "label": t} for v, t in o], "default": d}
        for (k, g, l, h, o, d) in _CHOICES
    ]
    # inietta i modelli FT nelle opzioni di sep_model
    for ch in choices:
        if ch["key"] == "sep_model":
            ch["options"] = ch["options"] + [{"value": v, "label": t} for v, t in ft_models]
            break

    return {
        "params": [
            {"key": k, "type": t, "default": d, "min": lo, "max": hi, "step": st,
             "group": g, "label": lab, "help": h}
            for (k, t, d, lo, hi, st, g, lab, h) in _SPEC
        ],
        "choices": choices,
        "bools": [{"key": k, "group": g, "label": l, "help": h, "default": d} for (k, g, l, h, d) in _BOOLS],
        "pitch_methods": list(PITCH_METHODS),
        "output_formats": list(OUTPUT_FORMATS),
        "presets": PRESETS,
        "mix_presets": MIX_PRESETS,
        "styles": STYLES,
        "harmony_modes": list(HARMONY_MODES),
        "device": config.DEVICE,
        "target_lufs": config.TARGET_LUFS,
    }
