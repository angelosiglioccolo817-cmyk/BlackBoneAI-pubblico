"""
Note di rilascio e cronologia delle versioni di BlackBone AI.

- NOTES   : cio' che c'e' di nuovo nell'ultima versione (finestra "Novita'").
- HISTORY : tutte le versioni dalla prima alla piu' recente, con la data e le note
            di rilascio: alimenta la pagina "Cronologia" dell'interfaccia.

Ogni testo e' in coppia: [italiano, inglese]. Il frontend sceglie la lingua.
"""

# --------------------------------------------------------------------------- #
# note dell'ultima versione (7.11)
# --------------------------------------------------------------------------- #
NOTES = [
    {"t": ["Versione 7.11", "Version 7.11"],
     "p": ["Correzioni: il pannello Monitor non si blocca più (l'endpoint /system/stats aveva un import errato che restituiva 500 e i valori restavano fermi). La chat prova automaticamente il provider scelto, poi Ollama locale e infine il modello locale Qwen, con tempi piu' brevi e un messaggio chiaro se nessuno risponde. L'Assistente ora segue la lingua dell'interfaccia: con l'interfaccia in inglese usa una voce inglese (Ava) e risponde in inglese, anche cambiando lingua da impostazioni. Tutto il resto di 7.10 resta valido: generazione sample TTS+RVC, Regista Vocale, rimozione cori con UVR BVE, sottotitoli editable, Sync versione 7.10.", "Fixes: the Monitor panel no longer freezes (the /system/stats endpoint had a bad import returning 500, so its values stayed stuck). Chat now tries the selected provider, then local Ollama and finally the local Qwen model, with shorter timeouts and a clear message when none answers. The Assistant now follows the interface language: with an English interface it uses an English voice (Ava) and replies in English, including when the language is changed in settings. Everything else from 7.10 remains valid: TTS+RVC sample generation, Vocal Director, backing-vocal removal with UVR BVE, editable subtitles, version sync 7.10."]}
]


def _n(t_it, t_en, p_it, p_en):
    return {"t": [t_it, t_en], "p": [p_it, p_en]}


# --------------------------------------------------------------------------- #
# cronologia completa: dalla prima versione a oggi
# --------------------------------------------------------------------------- #
HISTORY = [
    {
        "v": "7.11",
        "date": "2026-12",
        "title": ["Versione 7.11", "Version 7.11"],
        "notes": [
            _n("7.11", "7.11",
               "Monitor: /system/stats non fallisce più (import errato di system_status_info/queue_summary che restituiva 500; ora usa la funzione locale e i valori si aggiornano). Chat: fallback provider -> Ollama -> Qwen locale con timeout più brevi, messaggio unico chiaro se nessuno risponde e log dei provider provati; il messaggio di idle ora e' nella lingua della chat. Assistente: la voce segue la lingua dell'interfaccia (inglese -> en-US-AvaNeural, giapponese -> ja-JP-NanamiNeural, italiano -> it-IT-IsabellaNeural), con sync anche al cambiare lingua da impostazioni; la scelta manuale resta possibile e viene memorizzata. Nota: la conversione RVC non traduce, mantiene la lingua dell'originale.",
               "Monitor: /system/stats no longer fails (bad imports of system_status_info/queue_summary returned 500; it now uses the local function and values update). Chat: provider -> Ollama -> local Qwen fallback with shorter timeouts, one clear message when none answers, and a log of the providers tried; the idle prompt is now in the chat language. Assistant: the voice follows the interface language (English -> en-US-AvaNeural, Japanese -> ja-JP-NanamiNeural, Italian -> it-IT-IsabellaNeural), including when the language is changed in settings; a manual choice stays possible and is remembered. Note: RVC conversion does not translate, it keeps the language of the original."),
        ],
    },
    {
        "v": "6.86",
        "date": "2026-12",
        "title": ["Versione 6.86", "Version 6.86"],
        "notes": [
            _n("6.86", "6.86",
               "Regista Vocale: nuovo generatore di interpretazioni espressive per tracce vocali esistenti nell'Assistente (canta la frase con 4 stili diversi: malinconico, aggressivo, intimo, energico, narratore) senza bisogno di registrare. Endpoint /assistant/vocal-interpretations che usa pipeline/dsp.generate_interpretations (detection frasi sul silenzio, piano di modifica per stile, pitch shift, time stretch, vibrato, dinamica, timing push/pull con crossfade). Sottotitoli: il modello Whisper usato per la generazione dei sottotitoli e' stato sostituito con un modello piu' grande (medium invece di base) per ridurre errori e non cercare piu' online. Tutto il resto di 6.85 resta valido: salvataggio cover in Download, pannello Monitor, fallback automatico chat, barra di caricamento, cover da file video MP4, voce RVC scelta dal testo con matching fuzzy, player audio con barra waveform.",
               "Vocal Director: new expressive interpretation generator for existing vocal tracks in the Assistant (sing the phrase with 4 different styles: melancholic, aggressive, intimate, energetic, storyteller) without needing to record. Endpoint /assistant/vocal-interpretations using pipeline/dsp.generate_interpretations (phrase detection on silence, per-style modification plan, pitch shift, time stretch, vibrato, dynamics, timing push/pull with crossfade). Subtitles: Whisper model used for subtitle generation upgraded to a larger model (medium instead of base) to reduce errors and stop searching online. Everything else from 6.85 remains valid: save cover to Downloads, Monitor panel, automatic chat fallback, loading bar during processing, cover from MP4 video files, RVC voice chosen from text with fuzzy matching, converted audio player with waveform bar."),
        ],
    },
    {
        "v": "6.85",
        "date": "2026-12",
        "title": ["Versione 6.85", "Version 6.85"],
        "notes": [
            _n("6.85", "6.85",
               "Salvataggio cover in Download: nuovo pulsante «Salva in Download» sulla card RVC dell'Assistente che copia il file convertito nella cartella Download dell'utente con nome leggibile. Pulsanti «Migliora» e «Riduci artefatti» con tooltip che spiegano di usare la scheda Coda per queste opzioni avanzate. Endpoint /assistant/save-to-downloads per salvare file dell'Assistente. Tutto il resto di 6.84 resta valido: pannello Monitor (CPU, RAM, Disco, GPU, VRAM, coda, attività utente), fallback automatico chat (kilofree -> Ollama -> Qwen locale), barra di caricamento durante l'elaborazione, cover da file video MP4 (ffmpeg -vn, timeout 5 min), voce RVC scelta dal testo con matching fuzzy, player audio con barra waveform, fix numpy in rvc_convert(), file musicali .mp4/.webm, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "Save cover to Downloads: new «Save to Downloads» button on the Assistant's RVC card that copies the converted file to the user's Downloads folder with a readable name. «Enhance» and «Reduce artifacts» buttons with tooltips explaining to use the Queue tab for these advanced options. /assistant/save-to-downloads endpoint for saving Assistant files. Everything else from 6.84 remains valid: Monitor panel (CPU, RAM, Disk, GPU, VRAM, queue, user activity), automatic chat fallback (kilofree -> Ollama -> local Qwen), loading bar during processing, cover from MP4 video files (ffmpeg -vn, 5 min timeout), RVC voice chosen from text with fuzzy matching, converted audio player with waveform bar, numpy fix in rvc_convert(), .mp4/.webm music files, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.84",
        "date": "2026-12",
        "title": ["Versione 6.84", "Version 6.84"],
        "notes": [
            _n("6.84", "6.84",
               "Pannello Monitor: nuova scheda «Monitor» con vista tempo reale di sistema (CPU, RAM, Disco, GPU, VRAM), coda (job in corso/in attesa, errori, tempi medi) e attività utente (ultimo messaggio, ultima RVC, ultimo upload, ultima risposta dell'Assistente). Endpoint /system/stats che espone tutto. Fallback automatico chat: se il provider primario (kilofree) non risponde, l'Assistente prova automaticamente Ollama in locale (http://localhost:11434) e poi il modello locale Qwen via transformers, senza errori di rete bloccanti. Non serve più configurare BLACKBONE_ASST_LOCAL_FALLBACK. Tutto il resto di 6.83 resta valido: barra di caricamento durante l'elaborazione, cover da file video MP4 (ffmpeg -vn, timeout 5 min), voce RVC scelta dal testo con matching fuzzy, player audio con barra waveform, fix numpy in rvc_convert(), file musicali .mp4/.webm, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "Monitor panel: new «Monitor» tab with real-time system view (CPU, RAM, Disk, GPU, VRAM), queue (running/queued jobs, errors, avg times), and user activity (last message, last RVC, last upload, last assistant reply). /system/stats endpoint exposing all. Automatic chat fallback: if primary provider (kilofree) fails, Assistant automatically tries local Ollama (http://localhost:11434) then local Qwen model via transformers, without blocking network errors. No need to configure BLACKBONE_ASST_LOCAL_FALLBACK anymore. Everything else from 6.83 remains valid: loading bar during processing, cover from MP4 video files (ffmpeg -vn, 5 min timeout), RVC voice chosen from text with fuzzy matching, converted audio player with waveform bar, numpy fix in rvc_convert(), .mp4/.webm music files, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.83",
        "date": "2026-12",
        "title": ["Versione 6.83", "Version 6.83"],
        "notes": [
            _n("6.83", "6.83",
               "Fallback automatico chat: se il provider primario (kilofree) non risponde, l'Assistente prova automaticamente Ollama in locale (http://localhost:11434) e poi il modello locale Qwen via transformers, senza errori di rete bloccanti. Non serve più configurare BLACKBONE_ASST_LOCAL_FALLBACK. Tutto il resto di 6.82 resta valido: barra di caricamento durante l'elaborazione, cover da file video MP4 (ffmpeg -vn, timeout 5 min), voce RVC scelta dal testo con matching fuzzy, player audio con barra waveform, fix numpy in rvc_convert(), file musicali .mp4/.webm, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "Automatic chat fallback: if the primary provider (kilofree) doesn't respond, the Assistant automatically tries Ollama locally (http://localhost:11434) then the local Qwen model via transformers, without blocking network errors. No need to configure BLACKBONE_ASST_LOCAL_FALLBACK anymore. Everything else from 6.82 remains valid: loading bar during processing, cover from MP4 video files (ffmpeg -vn, 5 min timeout), RVC voice chosen from text with fuzzy matching, converted audio player with waveform bar, numpy fix in rvc_convert(), .mp4/.webm music files, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.82",
        "date": "2026-12",
        "title": ["Versione 6.82", "Version 6.82"],
        "notes": [
            _n("6.82", "6.82",
               "Barra di caricamento durante l'elaborazione: quando l'Assistente avvia una conversione vocale AI (RVC) o qualsiasi altro processo, appare una barra di caricamento sovrapposta al centro dello schermo fino al completamento, così sai che il PC sta lavorando e non si e' bloccato. Tutto il resto di 6.81 resta valido: cover da file video MP4 (ffmpeg -vn, timeout 5 min), voce RVC scelta dal testo con matching fuzzy, player audio con barra waveform, fallback cover quando il modello chat e' irraggiungibile, fix numpy in rvc_convert(), file musicali .mp4/.webm, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "Loading bar during processing: when the Assistant starts an AI voice conversion (RVC) or any other process, a loading bar overlay appears in the center of the screen until completion, so you know the PC is working and hasn't frozen. Everything else from 6.81 remains valid: cover from MP4 video files (ffmpeg -vn, 5 min timeout), RVC voice chosen from text with fuzzy matching, converted audio player with waveform bar, AI cover fallback when chat model unreachable, numpy fix in rvc_convert(), .mp4/.webm music files, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.81",
        "date": "2026-12",
        "title": ["Versione 6.81", "Version 6.81"],
        "notes": [
            _n("6.81", "6.81",
               "Cover da file video MP4: ffmpeg ora ignora il flusso video (-vn) ed estrae solo l'audio, con timeout alzato a 5 minuti, così i file MP4 pesanti (es. 4K 211 MB) possono essere convertiti in cover AI senza fallire per timeout. Tutto il resto di 6.80 resta valido: voce RVC scelta dal testo con matching fuzzy, player audio con barra waveform, fallback cover quando il modello chat e' irraggiungibile, fix numpy in rvc_convert(), file musicali .mp4/.webm, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "Cover from MP4 video files: ffmpeg now ignores the video stream (-vn) and extracts audio only, with timeout raised to 5 minutes, so heavy MP4 files (e.g. 4K 211 MB) can be converted to AI covers without failing on timeout. Everything else from 6.80 remains valid: RVC voice chosen from text with fuzzy matching, converted audio player with waveform bar, AI cover fallback when chat model unreachable, numpy fix in rvc_convert(), .mp4/.webm music files, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.80",
        "date": "2026-12",
        "title": ["Versione 6.80", "Version 6.80"],
        "notes": [
            _n("6.80", "6.80",
               "Voce RVC scelta dal testo: quando chiedi una cover nell'Assistente senza specificare la voce, il nome e' ora cercato nella tua frase con matching fuzzy contro i modelli disponibili (es. \"con la voce SassarielloGGG\" usa SassarielloGGG invece del primo modello in lista). Player audio convertito con barra waveform e play/pause visivi (stile player musicale), al posto del player nativo del browser. Tutto il resto di 6.79 resta valido: fallback cover AI quando il modello chat e' irraggiungibile, fix numpy in rvc_convert(), file musicali .mp4/.webm, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "RVC voice chosen from text: when you ask for a cover in the Assistant without specifying a voice, the name is now searched in your phrase with fuzzy matching against available models (e.g. \"con la voce SassarielloGGG\" uses SassarielloGGG instead of the first model in the list). Converted audio player with waveform bar and visual play/pause (music player style), instead of the native browser player. Everything else from 6.79 remains valid: AI cover fallback when chat model unreachable, numpy fix in rvc_convert(), .mp4/.webm music files, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.79",
        "date": "2026-12",
        "title": ["Versione 6.79", "Version 6.79"],
        "notes": [
            _n("6.79", "6.79",
               "Fallback cover AI quando il modello chat e' irraggiungibile: se la conversione vocale RVC ha successo ma il modello di chat (kilo-auto/free) non risponde, l'Assistente restituisce comunque il file convertito invece di un errore 502. Il risultato della cover arriva direttamente nel player, con avviso che la risposta testuale dell'Assistente e' temporaneamente indisponibile. Tutto il resto di 6.78 resta valido: fix numpy in rvc_convert(), file musicali .mp4/.webm, matching vocale per nome simile, fix crash.log thread excepthook, frontend Music dell'Assistente, CSS .asst-music-list.",
               "AI cover fallback when the chat model is unreachable: if the RVC voice conversion succeeds but the chat model (kilo-auto/free) doesn't respond, the Assistant still returns the converted file instead of a 502 error. The cover result arrives directly in the player, with a notice that the Assistant's text reply is temporarily unavailable. Everything else from 6.78 remains valid: numpy fix in rvc_convert(), .mp4/.webm music files, similar-name voice matching, crash.log thread excepthook fix, Assistant Music frontend, CSS .asst-music-list."),
        ],
    },
    {
        "v": "6.78",
        "date": "2026-12",
        "title": ["Versione 6.78", "Version 6.78"],
        "notes": [
            _n("6.78", "6.78",
               "Fix critico conversione vocale AI (RVC): l'inferenza falliva con errore numpy perché il modulo numpy non era importato dentro rvc_convert() — ora corretto, la conversione parte davvero sul file allegato con il modello scelto (anche con nome simile via fuzzy matching). File musicali .mp4/.webm elencati nella scheda Musica dell'Assistente e selezionabili come allegati. Fix crash.log su thread excepthook (Python 3.10). Frontend Music dell'Assistente: pulsante «da Musica», lista brani con selezione e chip di allegato. CSS .asst-music-list. Confermate: niente rimbalzi, transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz, allegati MP3/WAV veri, voce che riprova fino a 3 volte, endpoint JSON puliti, errori RVC con tipo e suggerimento.",
               "Critical RVC voice conversion fix: inference failed with a numpy error because the numpy module was not imported inside rvc_convert() — now fixed, conversion really starts on the attached file with the chosen model (also via fuzzy name matching). .mp4/.webm music files listed in the Assistant Music tab and selectable as attachments. Fix crash.log thread excepthook (Python 3.10). Assistant Music frontend: \"da Musica\" button, track list with selection and attachment chip. CSS .asst-music-list. Confirmed: no bouncing, smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice, real MP3/WAV chat attachments, speech retries up to 3 times, clean JSON endpoints, RVC errors with type and fix hint."),
        ],
    },
    {
        "v": "6.77",
        "date": "2026-12",
        "title": ["Versione 6.77", "Version 6.77"],
        "notes": [
            _n("6.77", "6.77",
               "Selezione vocale RVC con nome simile: se il modello richiesto non esiste esattamente, l'Assistente usa il modello col nome più simile disponibile invece di fallire (es. «sassarielloGGG» -> «SassarielloGGG»). File musicali .mp4/.webm ora elencati nella scheda Musica dell'Assistente e selezionabili come allegati. Fix crash.log su thread excepthook (Python 3.10). Frontend Music dell'Assistente: pulsante «da Musica», lista brani con selezione e chip di allegato. CSS .asst-music-list. Confermate: niente rimbalzi, transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz, allegati MP3/WAV veri, voce che riprova fino a 3 volte, endpoint JSON puliti, errori RVC con tipo e suggerimento.",
               "RVC voice selection by similar name: if the requested model doesn't exist exactly, the Assistant uses the closest available model instead of failing (e.g. \"sassarielloGGG\" -> \"SassarielloGGG\"). .mp4/.webm music files now listed in the Assistant Music tab and selectable as attachments. Fix crash.log thread excepthook (Python 3.10). Assistant Music frontend: \"da Musica\" button, track list with selection and attachment chip. CSS .asst-music-list. Confirmed: no bouncing, smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice, real MP3/WAV chat attachments, speech retries up to 3 times, clean JSON endpoints, RVC errors with type and fix hint."),
        ],
    },
    {
        "v": "6.76",
        "date": "2026-12",
        "title": ["Versione 6.76", "Version 6.76"],
        "notes": [
            _n("6.76", "6.76",
               "Novità conversione vocale AI (RVC): ora puoi selezionare come voce anche i file audio scaricati nella scheda Musica (oltre ai modelli in Voice Models). Quando chiedi una cover e alleghi un file, l'Assistente può usare un file della Musica come riferimento per la conversione vocale (usa il primo modello RVC disponibile come base dell'inferenza). Se nessun modello RVC c'è, ti dice di scaricarne uno prima in Voice Models. Confermate: niente rimbalzi, transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz, allegati MP3/WAV veri, voce che riprova fino a 3 volte, endpoint JSON puliti, errori RVC con tipo e suggerimento per risolverli.",
               "New AI voice conversion (RVC): you can now also select audio files downloaded in the Music tab as voices (in addition to models in Voice Models). When asking for a cover and attaching a file, the Assistant can use a Music file as reference for the voice conversion (uses the first available RVC model as inference base). If no RVC model exists, she tells you to download one first in Voice Models. Confirmed: no bouncing, smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice, real MP3/WAV chat attachments, speech retries up to 3 times, clean JSON endpoints, RVC errors with type and fix hint."),
        ],
    },
    {
        "v": "6.75",
        "date": "2026-12",
        "title": ["Versione 6.75", "Version 6.75"],
        "notes": [
            _n("6.75", "6.75",
               "Fix conversione vocale AI (RVC): l'errore di inferenza (es. errore numpy, modello incompatibile, dipendenze torch/fairseq mancanti, CUDA) viene ora mostrato con il type e un suggerimento per risolvere, invece di un messaggio generico. Se la conversione fallisce, l'Assistente spiega onestamente cosa è andato storto e cosa provare (verificare il modello in Voice Models, reinstallare le dipendenze, usare un modello più leggero). Confermate: niente rimbalzi, transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz, allegati MP3/WAV veri, voce che riprova fino a 3 volte, endpoint JSON puliti.",
               "Fix AI voice conversion (RVC): inference errors (numpy error, incompatible model, missing torch/fairseq dependencies, CUDA issues) now show the error type and a hint to fix them, instead of a generic message. If conversion fails, the Assistant honestly explains what went wrong and what to try (verify model in Voice Models, reinstall dependencies, use a lighter model). Confirmed: no bouncing, smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice, real MP3/WAV chat attachments, speech retries up to 3 times, clean JSON endpoints."),
        ],
    },
    {
        "v": "6.74",
        "date": "2026-12",
        "title": ["Versione 6.74", "Version 6.74"],
        "notes": [
            _n("6.74", "6.74",
               "Fix conversione vocale AI (RVC): il comando «cover» da solo (senza «di» o «con») viene ora riconosciuto, e quando l'utente chiede una cover senza aver allegato un file l'Assistente glielo chiede esplicitamente. Se un modello vocale è disponibile in Voice Models, l'inferenza parte subito sul primo modello trovato (non serve aprire manualmente la scheda). Se nessun modello c'è, lei dice onestamente di scaricarne uno prima. Confermate: niente rimbalzi, transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz, allegati MP3/WAV veri, voce che riprova fino a 3 volte, endpoint JSON puliti.",
               "Fix AI voice conversion (RVC): a bare «cover» command is now recognized, and when the user asks for a cover without attaching a file the Assistant explicitly asks to attach one first. If a voice model is available in Voice Models, inference starts immediately on the first model found (no need to open the tab manually). If no model exists, she says to download one first. Confirmed: no bouncing, smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice, real MP3/WAV chat attachments, speech retries up to 3 times, clean JSON endpoints."),
        ],
    },
    {
        "v": "6.73",
        "date": "2026-12",
        "title": ["Versione 6.73", "Version 6.73"],
        "notes": [
            _n("6.73", "6.73",
               "Fix conversione vocale AI (RVC): ora l'inferenza parte davvero e l'esito torna subito in chat (non più un thread silenzioso che poteva fallire senza avvisare). Allegale un file audio/video e chiedile «converti la voce con X» o «fai una cover con questa voce»: se un modello vocale è scaricato in Voice Models, l'inferenza RVC parte in locale sul PC e il file convertito appare sotto la sua risposta con player e download. Se il modello non c'è o la conversione fallisce, lei te lo dice onestamente. Confermate: niente rimbalzi (fisica molla rimossa), transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz con banda di presenza, allegati in chat con conversione MP3/WAV vera, voce che riprova fino a 3 volte, endpoint JSON puliti, nessuna promessa su azioni che lei non può eseguire.",
               "Fix AI voice conversion (RVC): inference now really starts and the outcome comes back immediately in chat (no more silent background thread that could fail without warning). Attach an audio/video file and ask her to “convert the voice with X” or “make a cover with this voice”: if a voice model is in Voice Models, RVC inference runs locally on your PC and the converted file appears under her reply with player and download. If the model is missing or conversion fails, she tells you honestly. Confirmed: no bouncing (spring physics removed), smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice with presence band, chat attachments with real MP3/WAV conversion, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.72",
        "date": "2026-12",
        "title": ["Versione 6.72", "Version 6.72"],
        "notes": [
            _n("6.72", "6.72",
               "Novità: l'Assistente può avviare la conversione vocale AI (RVC) sul PC. Allegale un file audio/video e chiedile «converti la voce con X» o «fai una cover con questa voce»: se un modello vocale è stato scaricato nella scheda Voice Models, l'inferenza parte in locale e il file convertito appare sotto la sua risposta con player e download. Se nessun modello è disponibile, lei te lo dice onestamente (scarica prima una voce in Voice Models). Confermate: fisica molla rimossa (niente rimbalzi), transizione morbida tra emozioni, personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz con banda di presenza, allegati in chat con conversione MP3/WAV vera, voce che riprova fino a 3 volte, endpoint JSON puliti, nessuna promessa su azioni che lei non può eseguire.",
               "New: the Assistant can start AI voice conversion (RVC) on your PC. Attach an audio/video file and ask her to “convert the voice with X” or “make a cover with this voice”: if a voice model has been downloaded in Voice Models, inference runs locally and the converted file appears under her reply with player and download. If no model is available, she tells you honestly (download a voice first in Voice Models). Confirmed: spring physics removed (no bouncing), smooth emotion transitions, lowered framing (face visible), PCF shadows, 24 kHz voice with presence band, chat attachments with real MP3/WAV conversion, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.71",
        "date": "2026-12",
        "title": ["Versione 6.71", "Version 6.71"],
        "notes": [
            _n("6.71", "6.71",
               "Movimenti Assistente fissati: rimossa completamente la fisica a molla (secondo ordine) che faceva molleggiare il corpo; tornato allo smorzamento lineare stabile su testa e tronco — niente rimbalzi, scheletro sempre a posto. Transizione morbida tra le emozioni confermata. Allegati: il file resta associato finché non chiedi la conversione, quindi puoi allegare audio/video e poi dirle «converti in mp3/wav» anche in un messaggio dopo — conversione vera con ffmpeg e scheda con player e download. Confermate: personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz con banda di presenza, voce che riprova fino a 3 volte, endpoint JSON puliti, nessuna promessa su azioni che lei non può eseguire.",
               "Assistant movements fixed: removed the second-order spring physics that made the body bounce; back to stable linear damping on head/torso — no bouncing, skeleton always in place. Smooth emotion transitions confirmed. Attachments: the file stays associated until you ask for conversion, so you can attach audio/video and then say «convert to mp3/wav» even in a later message — real ffmpeg conversion with player/download card. Confirmed: lowered framing (face visible), PCF shadows, 24 kHz voice with presence band, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.70",
        "date": "2026-12",
        "title": ["Versione 6.70", "Version 6.70"],
        "notes": [
            _n("6.70", "6.70",
               "Movimenti Assistente più fermi: fisica molla fortemente smorzata (sovrasmorzamento, zero rimbalzi) su testa e tronco — scheletro sempre a posto, nessuna oscillazione infinita. Transizione morbida tra le emozioni confermata. Allegati: il file resta associato finché non chiedi la conversione, quindi puoi allegare audio/video e poi dirle «converti in mp3/wav» anche in un messaggio dopo — conversione vera con ffmpeg e scheda con player e download. Confermate: personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz con banda di presenza, voce che riprova fino a 3 volte, endpoint JSON puliti, nessuna promessa su azioni che lei non può eseguire.",
               "Assistant movements firmer: spring physics strongly overdamped (zero bouncing) on head/torso — skeleton always in place, no infinite oscillation. Smooth emotion transitions confirmed. Attachments: the file stays associated until you ask for conversion, so you can attach audio/video and then say «convert to mp3/wav» even in a later message — real ffmpeg conversion with player/download card. Confirmed: lowered framing (face visible), PCF shadows, 24 kHz voice with presence band, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.69",
        "date": "2026-12",
        "title": ["Versione 6.69", "Version 6.69"],
        "notes": [
            _n("6.69", "6.69",
               "Movimenti Assistente più stabili e molleggiati: fisica molla su testa e tronco con più smorzamento (scheletro sempre a posto, niente rimbalzi infiniti) e transizione morbida tra le emozioni (non scatta più da felice a triste). Allegati: il file resta associato finché non chiedi la conversione, quindi puoi allegare audio/video e poi dirle «converti in mp3/wav» anche in un messaggio dopo — conversione vera con ffmpeg e scheda con player e download. Confermate: personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz con banda di presenza, voce che riprova fino a 3 volte, endpoint JSON puliti, nessuna promessa su azioni che lei non può eseguire.",
               "Assistant movements more stable and springy: spring physics on head/torso with more damping (skeleton always in place, no infinite bouncing) and smooth emotion transitions (no abrupt happy-to-sad snap). Attachments: the file stays associated until you ask for conversion, so you can attach audio/video and then say «convert to mp3/wav» even in a later message — real ffmpeg conversion with player/download card. Confirmed: lowered framing (face visible), PCF shadows, 24 kHz voice with presence band, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.68",
        "date": "2026-12",
        "title": ["Versione 6.68", "Version 6.68"],
        "notes": [
            _n("6.68", "6.68",
               "Movimenti Assistente più morbidi: fisica molla leggera (secondo ordine) su testa e tronco, stabile senza rimbalzi infiniti. Passaggio tra emozioni più fluido: l'umore non scatta più da felice a triste, ma decae con transizione morbida. Allegati: il file resta associato finché non chiedi la conversione, quindi puoi allegare un audio/video e poi dirle «converti in mp3/wav» anche in un messaggio dopo — lei fa la conversione vera con ffmpeg e mostra la scheda con player e download. Confermate: personaggio più in basso (viso visibile), ombre PCF, voce a 24 kHz con banda di presenza, voce che riprova fino a 3 volte, endpoint JSON puliti, nessuna promessa su azioni che lei non può eseguire.",
               "Assistant movements softer: light second-order spring physics on head/torso, stable with no infinite bouncing. Mood transitions smoother: no abrupt jump from happy to sad, decays with a soft transition. Attachments: the file stays associated until you ask for conversion, so you can attach an audio/video and then say «convert to mp3/wav» even in a later message — she does the real ffmpeg conversion and shows the card with player and download. Confirmed: lowered framing (face visible), PCF shadows, 24 kHz voice with presence band, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.67",
        "date": "2026-12",
        "title": ["Versione 6.67", "Version 6.67"],
        "notes": [
            _n("6.67", "6.67",
               "Fix movimento Assistente: rimossa la fisica a molla (secondo ordine) su tronco e testa che faceva rimbalzare il corpo in tutte le direzioni; tornato allo smorzamento lineare (primo ordine) stabile, senza overshoot. Confermate: personaggio più in basso per il viso, ombre PCF, voce a 24 kHz con banda di presenza, allegati in chat con conversione MP3/WAV vera, voce che riprova fino a 3 volte, endpoint JSON puliti, nessun impegno su azioni che lei non può eseguire.",
               "Fix Assistant movement: removed the second-order spring physics on torso/head that made the body bounce in all directions; back to stable first-order linear damping with no overshoot. Confirmed: lowered framing for the face, PCF shadows, 24 kHz voice with presence band, chat attachments with real MP3/WAV conversion, speech retries up to 3 times, clean JSON endpoints, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.66",
        "date": "2026-12",
        "title": ["Versione 6.66", "Version 6.66"],
        "notes": [
            _n("6.66", "6.66",
               "Fix movimento Assistente: tolto lo spostamento laterale dell'anca che faceva rimbalzare il corpo a destra e a sinistra, ridotta l'ampiezza dell'oscillazione del tronco e aumentato lo smorzamento della fisica a molla. Confermate: fisica molla su tronco/testa, annuito guidato dalla voce, personaggio più in basso per il viso, ombre PCF, voce a 24 kHz con banda di presenza.",
               "Fix Assistant movement: removed the lateral hip shift that made the body bounce left/right, reduced trunk oscillation amplitude and increased spring-physics damping. Confirmed: spring physics on torso/head, voice-driven head nods, lowered framing for the face, PCF shadows, 24 kHz voice with presence band."),
        ],
    },
    {
        "v": "6.65",
        "date": "2026-12",
        "title": ["Versione 6.65", "Version 6.65"],
        "notes": [
            _n("6.65", "6.65",
               "Assistente più espressiva: fisica a molla (secondo ordine) su tronco e testa con inercia, overshoot e assestamento naturale; annuito del capo guidato dal volume reale della voce; oscillazione d'attesa e spostamento di peso più ampi; spalle che si alzano parlando con energia; personaggio abbassato di 1 cm per vedere meglio il viso; ombre in tempo reale (PCF) dalle luci direzionali per più profondità; voce elaborata al tasso nativo 24 kHz con nuova banda di presenza (2,5-5 kHz) e grana/calore più contrastati per emozione. Confermati: allegati in chat con conversione MP3/WAV vera, voce che riprova fino a 3 volte, endpoint che rispondono sempre JSON, nessun impegno su azioni che lei non può eseguire.",
               "More expressive Assistant: second-order spring physics on torso and head with inertia, overshoot and natural settling; head nods driven by real voice volume; wider idle sway and weight shift; shoulders lift when speaking with energy; character lowered 1 cm so the face is clearly visible; real-time PCF shadows from directional lights for depth; voice processed at native 24 kHz with a new presence band (2.5-5 kHz) and emotion-contrasted grain/warmth. Confirmed: chat attachments with real MP3/WAV conversion, speech retries up to 3 times, endpoints always replying JSON, no promises on actions she cannot perform."),
        ],
    },
    {
        "v": "6.64",
        "date": "2026-12",
        "title": ["Versione 6.64", "Version 6.64"],
        "notes": [
            _n("6.64", "6.64",
               "Allegati in chat con l'Assistente (backend in assistant.py, endpoint in main.py, UI in index.html). Pulsante graffetta + input file (audio/video, max 1,5 GB) accanto al campo di scrittura; il file caricato va in storage/assistant_uploads con nome random a 16 esadecimali e viene sondato con ffmpeg -i (probe_media: formato/contenitore dal suffisso e dall'header ffmpeg, tipo video/audio/altro dagli stream, durata, codec audio/video, risoluzione, dimensione). L'utente vede una chip con nome e descrizione tecnica (icona graffetta, CSS .asst-chip), rimovibile con la X. Al caricamento l'assistente descrive subito il file in bolla e a voce (parlata vera, emozione happy): tipo, formato, risoluzione se video, durata — dichiarando di vedere solo i dati tecnici, non il contenuto (istruzione nel contesto [ATTACHMENT: ...] passato al modello, con probe rifatto lato server a ogni turno per sicurezza). Conversione vera su richiesta: wants_conversion() cerca l'intenzione negli ultimi 4 messaggi utente (convert/trasform/estrai/mp3/wav/変換/抽出...); convert_media() usa ffmpeg (MP3 libmp3lame -q:a 3, WAV pcm_s16le, -vn per scartare il video), rifiuta file senza audio con errore onesto [CONVERSION FAILED] nel contesto, e il file risultante finisce in storage/assistant_files servito da GET /assistant/files/{nome} (validazione rigida del nome). La risposta di chat include 'file' e il frontend disegna sotto il messaggio una scheda (.asst-filecard) con nome (stem originale + ' (audio).mp3', corretto in questa versione: prima usciva lo stem random del file caricato), player audio e link di download. Il prompt IT/EN/JA aggiorna i limiti di capacita': l'unica azione eseguibile da lei e' questa conversione, annunciabile solo con [CONVERSION DONE] nel contesto; mentre converte, in chat compare l'avviso 'Sto convertendo...'. Robustezza voce: speak() riprova la sintesi Edge fino a 3 volte con backoff (1,2s/2,4s) su glitch di rete temporanei prima di arrendersi con asst_err_voice; /assistant/chat e /assistant/speak ora catturano anche le eccezioni generiche, le stampano nel log (traceback) e rispondono JSON 502 con error_key invece di un 500 HTML. Fix race lato frontend: i turni proattivi (idle) non inviano/consumano piu' l'allegato e l'allegato non viene pulito se c'e' un messaggio in coda — prima un intervento proattivo tra l'allegato e la richiesta di conversione poteva far perdere la conversione. Verifiche: py_compile e node --check OK; test backend con MP4 sintetico (testsrc2+sine 440Hz, 4s, 320x240): probe corretto (MP4/video/320x240/4.0s/has_audio), descrizione onesta ('Vedo solo i dati tecnici, non il contenuto'), conversione MP3 reale (17.417 byte, ffmpeg conferma Audio mp3 4.0s), label 'test_video (audio).mp3'; speak OK (MP3 ID3 20.236 byte) e speak vuoto -> JSON 502 asst_err_novoice (niente piu' crash); rifiuti capacita' veri col modello gratuito: 'allenare una voce RVC' -> 'non posso... Vai in Allenamento...', 'clicca tu Remix' -> 'non posso cliccare io al posto tuo. Vai nella scheda Remix...'; E2E browser CDP completo: graffetta presente, chip visibile, descrizione parlata (playback+lip-sync campionati), richiesta 'convertilo in mp3' -> scheda con player/download e nome corretto, zero eccezioni JS.",
               "Chat attachments with the Assistant (backend in assistant.py, endpoints in main.py, UI in index.html). Paperclip button + file input (audio/video, max 1.5 GB) next to the input field; the uploaded file lands in storage/assistant_uploads under a random 16-hex name and is probed with ffmpeg -i (probe_media: format/container from suffix and ffmpeg header, video/audio/other kind from streams, duration, audio/video codecs, resolution, size). The user sees a chip with name and technical description (paperclip icon, .asst-chip CSS), removable with the X. On upload the assistant immediately describes the file in a bubble and out loud (real speech, happy emotion): type, format, resolution if video, duration — stating she only sees technical data, not the content (instruction in the [ATTACHMENT: ...] context passed to the model, re-probed server-side on every turn for safety). Real conversion on request: wants_conversion() looks for intent in the last 4 user messages (convert/trasform/estrai/mp3/wav/変換/抽出...); convert_media() uses ffmpeg (MP3 libmp3lame -q:a 3, WAV pcm_s16le, -vn to drop video), honestly rejects no-audio files via [CONVERSION FAILED] in context, and the output lands in storage/assistant_files served by GET /assistant/files/{name} (strict name validation). The chat response includes 'file' and the frontend draws a card under the reply (.asst-filecard) with name (original stem + ' (audio).mp3', fixed in this version: previously the random uploaded stem leaked into the label), audio player and download link. The IT/EN/JA prompt updates the capability limits: this conversion is the only action she may perform, announceable only with [CONVERSION DONE] in context; while converting, a 'Converting...' notice appears in chat. Voice robustness: speak() retries Edge synthesis up to 3 times with backoff (1.2s/2.4s) on transient network glitches before giving up with asst_err_voice; /assistant/chat and /assistant/speak now also catch generic exceptions, print them to the log (traceback) and reply with JSON 502 + error_key instead of an HTML 500. Frontend race fix: proactive (idle) turns no longer send/consume the attachment, and the attachment is not cleared while a message is queued — previously a proactive interjection between the attachment and the conversion request could lose the conversion. Verified: py_compile and node --check OK; backend test with a synthetic MP4 (testsrc2+440Hz sine, 4s, 320x240): correct probe (MP4/video/320x240/4.0s/has_audio), honest description ('I only see the technical data, not the content'), real MP3 conversion (17,417 bytes, ffmpeg confirms mp3 Audio 4.0s), label 'test_video (audio).mp3'; speak OK (ID3 MP3, 20,236 bytes) and empty speak -> JSON 502 asst_err_novoice (no more crash); real capability refusals with the free model: 'train an RVC voice' -> 'I can't... Go to Training...', 'click Remix yourself' -> 'I can't click for you. Go to the Remix tab...'; full CDP browser E2E: paperclip present, chip visible, spoken description (playback + lip-sync sampled), 'convert it to mp3' request -> card with player/download and correct name, zero JS exceptions."),
        ],
    },
    {
        "v": "6.63",
        "date": "2026-12",
        "title": ["Versione 6.63", "Version 6.63"],
        "notes": [
            _n("6.63", "6.63",
               "Bug voce trovato nei log di produzione: gli handler di errore di /assistant/chat, /assistant/speak e /assistant/transcribe usavano JSONResponse senza importarlo a livello di modulo (main.py importava solo FileResponse/HTMLResponse/Response/StreamingResponse; altrove veniva importato localmente dentro singole funzioni). Ogni AssistantError (chat o TTS) diventava quindi un NameError da 500 HTML: il frontend, non riuscendo a leggere la risposta JSON, inghiottiva tutto in silenzio e la frase non veniva mai parlata («non parla piu'»). Fix: JSONResponse aggiunto all'import di testa; le risposte di errore tornano JSON pulite (502 ok:false con error_key) e il frontend ora mostra il messaggio anche quando la fetch stessa fallisce (prima solo per gli errori applicativi). Robustezza playback: asstAudioGraph riprende il contesto anche alla creazione; prima di ogni frase asstSpeak attende (max 700 ms) la ripresa se sospeso — nelle WebView senza gesto recente il contesto nasce sospeso e l'<audio> instradato via WebAudio risulta muto pur «suonando»; se play() viene rifiutato (NotAllowedError) riprova una volta dopo il resume e, se il browser blocca ancora, mostra un avviso in chat che invita a cliccare nella chat e rimandare un messaggio (il click sull'Invia ora crea/riprende esplicitamente il contesto audio nel gesto). Prompt con limiti di capacita' in IT/EN/JA: puo' chattare, spiegare e guidare passo passo; non puo' premere pulsanti, avviare conversioni/training/remix/generazione, aprire file o finestre, vedere schermo/file dell'utente, usare internet, salvare/modificare progetti — vietato promettere esecuzioni ('ora lo faccio io'); se le viene chiesta un'azione deve declinare gentilmente e guidare in 2-3 passi alla scheda giusta. Verifiche: speak vuoto -> JSON 502 corretto (prima crash); chat IT 'converti e salva sul desktop' -> 'non posso convertirla e salvarla io, ma ti guido subito: vai nella scheda Conversione Vocale...'; chat EN analoga; E2E in pagina con contesto sospeso simulato: playback attivo, stato speaking visto, bocca (lip-sync RMS) attiva, zero eccezioni.",
               "Voice bug found in the production logs: the error handlers of /assistant/chat, /assistant/speak and /assistant/transcribe used JSONResponse without importing it at module level (main.py imported only FileResponse/HTMLResponse/Response/StreamingResponse; elsewhere it was imported locally inside single functions). Every AssistantError (chat or TTS) therefore became a 500 HTML NameError: the frontend, unable to parse the response, swallowed everything silently and the sentence was never spoken («she doesn't talk anymore»). Fix: JSONResponse added to the top-level import; error responses are clean JSON again (502 ok:false with error_key) and the frontend now also shows a message when the fetch itself fails (previously only for application errors). Playback robustness: asstAudioGraph resumes the context on creation too; before every sentence asstSpeak awaits (max 700 ms) the resume if suspended — in WebViews without a recent gesture the context starts suspended and the <audio> routed through WebAudio is mute while «playing»; if play() is rejected (NotAllowedError) it retries once after resume and, if the browser still blocks, shows a chat notice inviting a click in the chat plus a new message (the Send click now explicitly creates/resumes the audio context within the gesture). Capability limits in the prompt, IT/EN/JA: she can chat, explain and guide step by step; she cannot press buttons, start conversions/training/remixes/generation, open files or windows, see the user's screen/files, use the internet, save/modify projects — promising executions ('I'll do it now') is forbidden; when asked for an action she must kindly decline and guide in 2-3 steps to the right tab. Verified: empty speak -> proper JSON 502 (previously a crash); IT chat 'convert and save to desktop' -> 'non posso convertirla e salvarla io, ma ti guido subito: vai nella scheda Conversione Vocale...'; equivalent EN chat; in-page E2E with a simulated suspended context: active playback, speaking state seen, mouth (RMS lip-sync) active, zero exceptions."),
        ],
    },
    {
        "v": "6.62",
        "date": "2026-12",
        "title": ["Versione 6.62", "Version 6.62"],
        "notes": [
            _n("6.62", "6.62",
               "Fix saluto: il wave portava il braccio destro dal lato sbagliato. Uno sweep empirico diretto sulla posa normalizzata (rotazione Z dell'omero destro da -3,1 a +2,85 rad, misurando la posizione reale della mano) ha mostrato l'arco completo: a riposo la mano e' a x -0,15..-0,28 (lato destro del personaggio = x negativa lato camera); alzando verso l'alto esterno la mano sale a x -0,49/y 1,36 (orizzontale), x -0,41/y 1,62, x -0,19/y 1,76 (sopra la spalla); oltre circa -1,7 rad la mano scavalca il centro (x -0,06) e arriva al lato opposto (x +0,18 a -2,4 rad, x +0,28 a -3,1 rad) — esattamente il difetto visto a schermo (braccio verso la sinistra del personaggio e vicino alla testa con oscillazioni ampie). Nuova posa wave: omero Z -1,05 ± 0,13 rad (oscillazione dal gomito/omero che produce lo sventolio frontale), avambraccio Y 0,18 e Z sinusoidale ±0,28. Verifica su 30 campioni in 3,3 s: mano destra sempre x negativa (-0,385..-0,213, mai al centro), altezza massima 1,80 m, distanza minima dalla testa 0,372 m, escursione laterale 0,17 m. Blink rifatto: da on/off digitale (setValue 1 per 130 ms) a curva continua — chiusura rapida nel primo 30% (circa 66 ms) e apertura morbida nel restante 70%, durata totale 0,22-0,28 s (0,34 s da triste), linea di base palpebrale per emozione (sad 0,22 palpebre pesanti, shy 0,10 socchiuse, neutro 0,04), soppressione allo stupore nei primi 0,8 s (occhi spalancati), e doppio blink nel 12% dei casi a 180 ms di distanza. Serie campionata via sonda: 0,04 -> 0,48 -> 0,99 -> 0,72 -> 0,48 -> 0,25 -> 0,04.",
               "Wave fix: the wave raised the right arm on the wrong side. A direct empirical sweep over the normalized pose (right upper-arm Z rotation from -3.1 to +2.85 rad, measuring the real hand position) showed the full arc: at rest the hand is at x -0.15..-0.28 (character's right side = negative x on camera side); raising outwards the hand climbs to x -0.49/y 1.36 (horizontal), x -0.41/y 1.62, x -0.19/y 1.76 (above the shoulder); beyond about -1.7 rad the hand crosses the centre (x -0.06) and reaches the opposite side (x +0.18 at -2.4 rad, x +0.28 at -3.1 rad) — exactly the on-screen defect (arm towards the character's left and close to the head with wide oscillations). New wave pose: upper-arm Z -1.05 ± 0.13 rad (the oscillation produces the frontal waving motion), forearm Y 0.18 and sinusoidal Z ±0.28. Verified over 30 samples in 3.3 s: right hand always at negative x (-0.385..-0.213, never at the centre), maximum height 1.80 m, minimum distance from the head 0.372 m, lateral excursion 0.17 m. Blinking redone: from digital on/off (setValue 1 for 130 ms) to a continuous curve — fast close in the first 30% (~66 ms) and soft open over the remaining 70%, total duration 0.22-0.28 s (0.34 s when sad), per-emotion eyelid baseline (sad 0.22 heavy lids, shy 0.10 half-closed, neutral 0.04), suppression in the first 0.8 s of surprise (wide eyes), and a double blink in 12% of cases 180 ms later. Sampled series via probe: 0.04 -> 0.48 -> 0.99 -> 0.72 -> 0.48 -> 0.25 -> 0.04."),
        ],
    },
    {
        "v": "6.61",
        "date": "2026-12",
        "title": ["Versione 6.61", "Version 6.61"],
        "notes": [
            _n("6.61", "6.61",
               "Post-produzione voce rifatta: rimossa la componente di rumore (il «respiro» bandpass 900-3800 Hz modulato dall'inviluppo aggiunto in 6.60 suonava come un fruscio/hiss, non come sporcatura umana) e sostituita con grana glottale vera, solo sulla voce esistente: (1) saturazione asimmetrica (drive diverso sui semiondi positivo/negativo, circa 1,6:1) guidata dall'inviluppo — genera armoniche pari, cioe' il carattere ruvido del fry/creak e dello sforzo vocale, con piu' grinta sulle sillabe forti e dolcezza sulle deboli; crest factor ridotto da ~6,9 a ~5,6 (voce piu' densa/corposa); (2) deriva d'intonazione irregolare: random walk smussato (sigma 120 ms) piu' vibrato a frequenza modulata lentamente (fase + 0,9*sin(2*pi*0,7*t)), gated sulle note tenute tramite inviluppo lungo a 250 ms — niente piu' oscillazione sinusoidale perfetta; (3) jitter glottale: modulazione di guadagno irregolare veloce (sigma 15 ms, ±2-5% per emozione) piu' deriva lenta d'effort (sigma 400 ms), che moltiplica solo il segnale presente (silenzio resta silenzio: verificato RMS ~0 nei tratti quieti come nell'originale); (4) calore: rinforzo shelf-less del contenuto sotto 280 Hz (mix 5-18% per emozione) e highpass piu' dolce a 55 Hz. Energia sopra 6 kHz dimezzata vs Edge pulito (0,55-0,67% vs 1,45-1,58%): nessun hiss aggiunto, anzi piu' pulita dell'originale in alto. Parametri per emozione: angry grit 1,30 e jitter 5% (la piu' grainosa), shy jitter 4,5% con tremolio 5 Hz, sad deriva lenta 3,5 Hz e jitter 4%, happy vibrato brillante 5,5 Hz.",
               "Voice post-processing redone: the noise component is removed (the envelope-modulated 900-3800 Hz bandpass «breath» added in 6.60 sounded like a hiss/rustle, not human grit) and replaced with real glottal grain, acting only on the existing voice: (1) asymmetric saturation (different drive on positive/negative half-waves, about 1.6:1) driven by the envelope — it generates even harmonics, i.e. the rough character of fry/creak and vocal effort, grittier on loud syllables and gentle on soft ones; crest factor reduced from ~6.9 to ~5.6 (denser, fuller voice); (2) irregular pitch drift: smoothed random walk (120 ms sigma) plus slowly frequency-modulated vibrato (phase + 0.9*sin(2*pi*0.7*t)), gated onto held notes via a 250 ms long envelope — no more perfect sinusoidal oscillation; (3) glottal jitter: fast irregular gain modulation (15 ms sigma, ±2-5% per emotion) plus slow effort wander (400 ms sigma), multiplying only the present signal (silence stays silence: verified ~0 RMS in quiet stretches, like the original); (4) warmth: shelfless boost of content below 280 Hz (5-18% mix per emotion) and a gentler 55 Hz highpass. Energy above 6 kHz halved vs clean Edge (0.55-0.67% vs 1.45-1.58%): no hiss added, in fact cleaner than the original up top. Per-emotion parameters: angry grit 1.30 and 5% jitter (the grainiest), shy 4.5% jitter with 5 Hz tremble, sad slow 3.5 Hz drift and 4% jitter, happy bright 5.5 Hz vibrato."),
        ],
    },
    {
        "v": "6.60",
        "date": "2026-12",
        "title": ["Versione 6.60", "Version 6.60"],
        "notes": [
            _n("6.60", "6.60",
               "Assistente rifinita su tre punti. (1) Saluto senza noclip: il braccio destro nel wave passava troppo vicino/attraverso la testa durante l'oscillazione del gomito; pose ricalibrata (omero piu' esterno -2.62 rad con oscillazione ridotta dell'avambraccio) e verificata con sonda CDP su 25 campioni: distanza minima mano-testa 0,285 m, mano sopra la testa a 1,62 m. (2) Voce espressiva con sporcature: oltre alla prosodia allargata per emozione (rate/pitch/volume), il TTS Edge viene post-processato in backend con DSP dedicata — wow/flutter (warp temporale sinusoidale che ondeggia l'intonazione come una voce non perfetta), respiro (rumore bandpass 900-3800 Hz modulato dall'inviluppo della voce, piu' intenso in shy/sad), saturazione calda soft con drive diverso per emozione (angry piu' «sporca» e forte, happy brillante) e peak tenuto sotto -1 dB; se ffmpeg/scipy mancano si ripiega sull'audio pulito originale. Pause naturali (+150 ms) tra le frasi nella lettura sequenziale. (3) Conversazione che non si perde piu': i messaggi inviati mentre il modello sta gia' rispondendo vengono messi in coda (bolla utente immediata, cronologia ordinata) e processati appena il turno finisce, invece di sparire in silenzio; l'invio mentre parla ferma subito l'audio corrente (con risoluzione pulita della promessa di playback, niente loop appesi ne' audio sovrapposti); attivare il microfono interrompe la sua voce; la presa di parola proattiva non scatta mentre stai digitando (focus sul campo). Verificato con E2E su invio doppio ravvicinato: entrambe le risposte arrivano in ordine.",
               "Assistant refined on three points. (1) No-clip wave: the right arm during the wave passed too close/through the head while the elbow oscillated; pose recalibrated (upper arm further out at -2.62 rad with a reduced forearm oscillation) and verified with a CDP probe over 25 samples: minimum hand-to-head distance 0.285 m, hand above the head at 1.62 m. (2) Expressive gritty voice: on top of widened per-emotion prosody (rate/pitch/volume), the Edge TTS is post-processed in the backend with dedicated DSP — wow/flutter (sinusoidal time warp wobbling the pitch like an imperfect voice), breath (900-3800 Hz bandpass noise following the voice envelope, stronger in shy/sad), warm soft saturation with per-emotion drive (angry grittier and louder, happy bright) and peaks held under -1 dB; if ffmpeg/scipy are missing it falls back to the clean original audio. Natural pauses (+150 ms) between sentences during sequential playback. (3) Conversation that no longer loses messages: messages sent while the model is already replying are queued (immediate user bubble, ordered history) and processed as soon as the turn ends, instead of vanishing silently; sending while she speaks stops the current audio at once (with clean resolution of the playback promise, no hanging loops or overlapping audio); starting the microphone interrupts her voice; proactive interjections no longer fire while you are typing (focus on the input). Verified with an E2E double-send: both replies arrive in order."),
        ],
    },
    {
        "v": "6.59",
        "date": "2026-12",
        "title": ["Versione 6.59", "Version 6.59"],
        "notes": [
            _n("6.59", "6.59",
               "Assistente: il provider predefinito diventa Kilo Auto Free (https://ai-gateway.kilo.ai/api/v1, modello kilo-auto/free) SENZA chiave API — e' il routing gratuito di Kilo, lo stesso tipo di modello libero dell'IDE, molto piu' capace del precedente «openai» via Pollinations (limitato a 1 risposta ogni 45 secondi e con risposte povere). Budget token alzato per i modelli gratuiti che ragionano prima di rispondere (1500, con retry automatico a 2600 se la risposta arriva vuota o in 429 transitorio); il ripiego locale Qwen non scarica piu' nulla a sorpresa: si attiva solo con BLACKBONE_ASST_LOCAL_FALLBACK=1 oppure scegliendo esplicitamente il provider «Locale». Migrazione automatica delle impostazioni salvate (vecchio provider Pollinations/openai e vecchio modello kilo/kilo-auto/free -> kilo-auto/free). Il campo chiave resta solo per Kilo Gateway con chiave ed endpoint custom. Voci: solo femminili — IT IsabellaNeural/ElsaNeural, EN-US Ava/Aria/Jenny/Michelle/Ana, EN-GB Sonia/Libby, JA Nanami/Aoi (rimossi Diego/Guy/Keita) — e lingua della chat legata alla voce (mappa voce->lingua): voce giapponese = risposte in giapponese con prompt dedicato e riconoscimento vocale ja-JP, voce inglese = inglese, italiana = italiano. Animazioni corrette dopo una sonda empirica sugli assi (spine avanti = X positivo: ascolto/tristezza/decisione ora si chinano in avanti invece di inclinarsi indietro) e rese molto piu' espressive: ampiezze e smorzamenti aumentati, gesti di parola reattivi al livello sonoro reale (RMS) oltre che ritmici, gesto ampio alternato piu' grande, saluto e pose emotive piu' marcate, spostamenti di peso piu' visibili. Voce emotiva e umore: prosodia per emozione in backend (happy piu' veloce e brillante, sad lenta e bassa, angry piu' forte, shy piu' piano e alto, surprised scattante) con pitch-shift diverso per frase nella lettura (frasi generate in parallelo e riprodotte in sequenza, interrompibili parlando di nuovo); stato d'animo persistente lato app (mood che decade in ~2,5 minuti verso shy/relaxed, dopo ~6 minuti di silenzio diventa sad/malinconica) passato al modello a ogni turno con una riga dedicata in italiano/inglese/giapponese nel system prompt.",
               "Assistant: the default provider becomes Kilo Auto Free (https://ai-gateway.kilo.ai/api/v1, kilo-auto/free model) with NO API key — Kilo's free routing, the same kind of free model as in the IDE, far more capable than the previous Pollinations «openai» model (limited to 1 reply every 45 seconds, poor answers). Token budget raised for free reasoning models (1500, with an automatic retry at 2600 when the reply comes back empty or transiently 429); the local Qwen fallback no longer downloads anything by surprise: it only activates with BLACKBONE_ASST_LOCAL_FALLBACK=1 or by explicitly choosing the «Local» provider. Saved settings migrate automatically (old Pollinations/openai provider and old kilo/kilo-auto/free model -> kilo-auto/free). The key field remains only for keyed Kilo Gateway and custom endpoints. Voices: female only — IT IsabellaNeural/ElsaNeural, EN-US Ava/Aria/Jenny/Michelle/Ana, EN-GB Sonia/Libby, JA Nanami/Aoi (Diego/Guy/Keita removed) — and chat language bound to the voice (voice->language map): Japanese voice = Japanese replies with a dedicated prompt and ja-JP speech recognition, English voice = English, Italian = Italian. Animations fixed after an empirical axis probe (spine forward = positive X: listening/sad/determined now lean forward instead of backwards) and made much more expressive: larger amplitudes and damping, speech gestures reactive to the real audio level (RMS) as well as rhythmic, a bigger alternating wide gesture, stronger wave and emotion poses, more visible weight shifts. Emotional voice and mood: per-emotion prosody in the backend (happy faster and brighter, sad slow and low, angry louder, shy quieter and higher, surprised snappy) with a different pitch shift per sentence when reading aloud (sentences fetched in parallel and played sequentially, interruptible by speaking again); persistent mood in the app (decays over ~2.5 minutes towards shy/relaxed, turns sad/melancholic after ~6 minutes of silence) sent to the model every turn with a dedicated line in Italian/English/Japanese in the system prompt."),
        ],
    },
    {
        "v": "6.58",
        "date": "2026-12",
        "title": ["Versione 6.58", "Version 6.58"],
        "notes": [
            _n("6.58", "6.58",
               "Assistente zero-config: nuovo provider predefinito «Auto» (text.pollinations.ai/openai, modello openai) senza nessuna chiave API — attivo appena si apre la scheda. Se il servizio gratuito non risponde, ripiego automatico sul modello locale Qwen/Qwen2.5-1.5B-Instruct via transformers (scaricato nella cache dell'app alla prima necessita', ~3 GB, disattivabile con BLACKBONE_ASST_LOCAL_FALLBACK=0); selezionabile anche esplicitamente come provider «Locale». Kilo Gateway/Ollama/custom restano disponibili nelle impostazioni; il campo chiave si disabilita per i provider senza chiave. Voci Edge estese: giapponesi Nanami e Keita in cima alla lista; voce predefinita per lingua UI (en→en-US-AvaNeural, it→it-IT-IsabellaNeural, ja→ja-JP-NanamiNeural lato backend) finche' l'utente non ne sceglie una (la scelta esplicita resta salvata). Sistema di pose completo sull'avatar (three-vrm v3: setPose normalizzata con quaternioni Euler→quat, smorzamento per osso, calibrazione empirica degli assi via sonde CDP): braccia rilassate lungo i fianchi con gomiti morbidi (niente piu' T-pose), respiro su tronco e anche; gesti articolografi mentre parla (vite ritmiche degli avambracci + gesto ampio alternato ogni ~4 s, cenni del capo a tempo, lip-sync invariato); saluto con la mano quando rompe lei il silenzio e quando saluta all'apertura; posa di ascolto (testa inclinata, busto in avanti, sguardo che segue); posa di riflessione mentre attende la risposta (sguardo su-al lato, avambraccio al petto); pose emotive: rimbalzo felice con anche, mani al petto e sguardo basso da timida, postura decisa con gomiti larghi da determinata, afflosciamento triste, scatto sorpreso; comportamento ambientale in attesa (sguardo che vaga ogni 5-11 s, spostamenti di peso).",
               "Zero-config Assistant: new default «Auto» provider (text.pollinations.ai/openai, openai model) with no API key at all — active as soon as the tab is opened. If the free service fails, automatic fallback to the local Qwen/Qwen2.5-1.5B-Instruct model via transformers (downloaded into the app cache on first need, ~3 GB, disable with BLACKBONE_ASST_LOCAL_FALLBACK=0); also selectable explicitly as the «Local» provider. Kilo Gateway/Ollama/custom remain available in settings; the key field disables itself for keyless providers. Extended Edge voices: Japanese Nanami and Keita at the top of the list; per-UI-language default voice (en→en-US-AvaNeural, it→it-IT-IsabellaNeural, ja→ja-JP-NanamiNeural on the backend) until the user picks one (an explicit choice stays saved). Full pose system on the avatar (three-vrm v3 normalized pose with Euler→quaternion conversion, per-bone damping, empirically calibrated axes via CDP probes): arms relaxed at her sides with soft elbows (no more T-pose), breathing in torso and hips; articulatory gestures while speaking (rhythmic forearm beats + a wide alternating gesture every ~4 s, timed head nods, lip-sync unchanged); hand wave when she breaks the silence and when greeting on open; listening pose (tilted head, torso leaning in, tracking gaze); thinking pose while awaiting a reply (gaze up-and-aside, forearm to chest); emotion poses: happy hip bounce, shy hands-to-chest with lowered gaze, determined wide-elbow stance, sad slump, startled snap; ambient idle behavior (wandering gaze every 5-11 s, weight shifts)."),
        ],
    },
    {
        "v": "6.57",
        "date": "2026-12",
        "title": ["Versione 6.57", "Version 6.57"],
        "notes": [
            _n("6.57", "6.57",
               "Nuova scheda «Assistente» con l'avatar 3D BlackBone (modello VRM 1.0 di VRoid Studio, incluso nell'app): rendering three.js + three-vrm con vendor locali, respiro, sway della testa, blink automatico, spring bone su capelli/vestiti. Chat generata da un LLM OpenAI-compatible: preset Kilo Gateway (https://ai-gateway.kilo.ai/api/v1, modello di default kilo/kilo-auto/free, chiave gratuita da kilo.ai salvata in storage/assistant_settings.json o via BLACKBONE_LLM_API_KEY / storage/llm_key.txt), Ollama locale senza chiave, oppure endpoint custom. Personalita' timida ma decisa via system prompt; il modello inizia ogni risposta con un tag emozione ([happy] [sad] [angry] [surprised] [relaxed] [shy] [neutral]) che guida le espressioni VRM (shy = rilassata + testa inclinata e sguardo in basso). Interazione proattiva: dopo 60 s di silenzio (regolabile 15-600, disattivabile) l'assistente rompe il silenzio con un prompt dedicato che chiede un messaggio nuovo ogni volta, mai frasi fatte. Voce: TTS neurale Edge (edge-tts) con voci it-IT/en-US selezionabili (default IsabellaNeural, rate -5% e pitch -3Hz per un tono morbido), audio MP3 servito da /assistant/audio con lip-sync reale via AnalyserNode (espressione aa guidata dall'energia del segnale, cenni della testa mentre parla, inclinazione in ascolto). Microfono: SpeechRecognition del browser con fallback a registrazione + trascrizione Whisper (pipeline dei sottotitoli). Saluto automatico alla prima apertura se il modello di chat e' configurato.",
               "New «Assistant» tab with the BlackBone 3D avatar (VRM 1.0 model from VRoid Studio, bundled in the app): three.js + three-vrm rendering with local vendors, breathing, head sway, automatic blinking, spring bones on hair/clothes. Chat generated by an OpenAI-compatible LLM: Kilo Gateway preset (https://ai-gateway.kilo.ai/api/v1, default model kilo/kilo-auto/free, free key from kilo.ai stored in storage/assistant_settings.json or via BLACKBONE_LLM_API_KEY / storage/llm_key.txt), keyless local Ollama, or a custom endpoint. Shy-but-determined personality via system prompt; the model starts every reply with an emotion tag ([happy] [sad] [angry] [surprised] [relaxed] [shy] [neutral]) driving the VRM expressions (shy = relaxed + tilted head and lowered gaze). Proactive interaction: after 60 s of silence (adjustable 15-600, can be turned off) the assistant breaks the silence with a dedicated prompt asking for a fresh message every time, never canned phrases. Voice: Edge neural TTS (edge-tts) with selectable it-IT/en-US voices (IsabellaNeural default, -5% rate and -3Hz pitch for a soft tone), MP3 audio served from /assistant/audio with real lip-sync via AnalyserNode (aa expression driven by signal energy, head nods while speaking, tilt while listening). Microphone: browser SpeechRecognition with fallback to recording + Whisper transcription (the subtitles pipeline). Automatic greeting on first open when the chat model is configured."),
        ],
    },
    {
        "v": "6.56",
        "date": "2026-12",
        "title": ["Versione 6.56", "Version 6.56"],
        "notes": [
            _n("6.56", "6.56",
               "Localizzazione completa di progresso ed errori dei sottotitoli: il backend invia chiavi messaggio (subs_searching, subs_found_online, subs_loading, subs_reading, subs_transcribing, subs_preparing ed errori subs_err_*) e il frontend traduce con la lingua della UI — con inglese selezionato la barra mostra «Searching for subtitles online…» / «Transcribing the voice, word by word…», niente piu' italiano residuo. Ricerca online dei sottotitoli riscritta: passaggio sidecar fuzzy (stessa cartella del video, somiglianza nome ≥ 0.7 su stem normalizzato e token, file > 20 byte); de-roll delle didascalie YouTube auto-generete (righe che si accumulano in avanti: viene tenuta solo la parte nuova di ogni riga); scelta tracce migliorata (manuali prima degli automatici, italiano prima dell'inglese, formati vtt > srv3 > json3 > tts > srt); ricerca YouTube per titolo (ytsearch5) quando il lavoro non contiene ID/URL, con accettazione solo se i token del titolo si sovrappongono ≥ 0.55 e la durata delle cue e' entro max(6 s, 8%) dalla durata del job; gate di plausibilita' (almeno 2 cue, per video > 30 s almeno 4 cue e ultima cue oltre il 30% della durata); OpenSubtitles con retry su 429/5xx. Ogni sorgente e' isolata da try/except: se YouTube risponde 429 o un download fallisce si passa ordinatamente alla sorgente successiva o alla trascrizione Whisper.",
               "Full localization of subtitle progress and errors: the backend sends message keys (subs_searching, subs_found_online, subs_loading, subs_reading, subs_transcribing, subs_preparing and subs_err_* errors) and the frontend translates them with the UI language — with English selected the bar shows «Searching for subtitles online…» / «Transcribing the voice, word by word…», no more leftover Italian. Online subtitle search rewritten: fuzzy sidecar pass (same folder as the video, name similarity ≥ 0.7 on normalized stem and tokens, files > 20 bytes); de-roll of YouTube auto-generated captions (lines accumulating forward: only the new part of each line is kept); better track choice (manual before automatic, Italian before English, formats vtt > srv3 > json3 > tts > srt); YouTube title search (ytsearch5) when the job has no ID/URL, accepted only if title tokens overlap ≥ 0.55 and cue duration is within max(6 s, 8%) of the job duration; plausibility gate (at least 2 cues, for videos > 30 s at least 4 cues and last cue past 30% of the duration); OpenSubtitles with retries on 429/5xx. Every source is isolated behind try/except: on a YouTube 429 or a failed download it moves cleanly to the next source or to the Whisper transcription fallback."),
        ],
    },
    {
        "v": "6.55",
        "date": "2026-12",
        "title": ["Versione 6.55", "Version 6.55"],
        "notes": [
            _n("6.55", "6.55",
               "Anti-allucinazioni Whisper: repetition_penalty 1.15 e no_repeat_ngram_size 3 in generazione (via generate_kwargs, verificati su transformers 4.46.3), gate dei segmenti silenziosi (RMS < 0.004 su chunk da 30 s: intro, pause e interludi strumentali non vengono piu' trascritti dove Whisper inventava frasi ripetute), filtro post-hoc a tre livelli — raffica di stessa parola con gap < 0.4 s troncata a 2, cicli-frase identici consecutivi (3-8 parole, ripartenza entro 5 s) ridotti a 2, cue fotocopia consecutive a < 1.2 s eliminate con le loro parole — mentre i ritornelli veri (ripetizioni a distanza o a pause piu' lunghe) restano intatti. UI: overlay sottotitoli riportato al look v1 cinematografico (Arial 700 bianco, scurimento morbido dietro al testo, ombra multilivello, entrata animata delicata) con highlight karaoke elegante: parola cantata in ambra morbido #ffd9a0 con glow, gia' cantate bianche piene, prossime appena attenuate; nuovo preset di default = look originale anche nel file ASS scaricato (stili gia' salvati in precedenza restano validi). La canzone interagisce coi sottotitoli: un AnalyserNode sul video fa pulsare scala e glow della parola cantata con l'energia istantanea della musica (attacco rapido, rilascio morbido), e cliccando una parola il player salta al suo istante e riparte. Pannello «Stile» ripulito: scheda scura con blur, etichette compatte, preset a pillola.",
               "Whisper anti-hallucination: repetition_penalty 1.15 and no_repeat_ngram_size 3 at generation time (via generate_kwargs, verified on transformers 4.46.3), silent-segment gating (RMS < 0.004 on 30 s chunks: intros, breaks and instrumental interludes are no longer transcribed where Whisper invented repeated phrases), and a three-level post filter — same-word bursts with gaps < 0.4 s truncated to 2, consecutive identical phrase cycles (3-8 words restarting within 5 s) reduced to 2, back-to-back copy cues within 1.2 s removed with their words — while real choruses (distant or longer-pause repeats) stay untouched. UI: subtitle overlay restored to the cinematic v1 look (bold white Arial, soft darkening behind the text, layered shadow, gentle animated entrance) with elegant karaoke highlighting: sung word in soft amber #ffd9a0 with glow, already-sung words full white, upcoming ones just dimmed; the new default style is the original look also in the downloaded ASS file (previously saved styles remain valid). The song now interacts with the subtitles: an AnalyserNode on the video pulses the sung word's scale and glow with the music's instant energy (fast attack, soft release), and clicking a word jumps the player to that moment and resumes. Cleaner «Style» panel: dark blurred card, compact labels, pill presets."),
        ],
    },
    {
        "v": "6.54",
        "date": "2026-12",
        "title": ["Versione 6.54", "Version 6.54"],
        "notes": [
            _n("6.54", "6.54",
               "Sottotitoli online-first in background: alla pressione di CC i sottotitoli vengono cercati prima online — file .srt/.vtt/.ass accanto al video caricato, tracce YouTube (solo se il lavoro contiene un ID o URL YouTube) tramite yt-dlp, OpenSubtitles se e' configurata la chiave API (variabile BLACKBONE_OPENSUBTITLES_KEY o file storage/opensubtitles_key.txt) — e Whisper viene usato solo come ripiego, trascrizione a blocchi con progresso reale. Barra di progresso sotto al video (card e dettaglio) durante ricerca/trascrizione e durante il download del «Video con sottotitoli (MP4)», con percentuale vera sul salvataggio. Pulsanti preset Cinema, Neon, Minimal e Grande nel pannello «Stile». Voce espressiva realismo v3: nuovo stadio di ripristino degli attacchi (_onset_realism) applicato solo alla voce convertita — micro-dinamica multibanda (inviluppi veloci contro lenti a 250 Hz / 4 kHz), affilatura d'attacco nel dominio del tempo e maschera di flusso spettrale che restituisce consonanti e transienti che RVC tende a spalmare nel tempo; nessun audio originale aggiunto. Bugfix audio: le elaborazioni STFT con boundary=None generavano picchi enormi ai bordi del segnale che facevano abbassare l'intero livello dai limiter a valle; corretti tutti i siti STFT/ISTFT (pulizia spettrale, trapianto timbrico, ripristino attacchi) e il crash hook dei thread (args.tb).",
               "Online-first background subtitles: pressing CC now searches online first — .srt/.vtt/.ass file next to the uploaded video, YouTube tracks (only if the job contains a YouTube ID/URL) via yt-dlp, OpenSubtitles if an API key is configured (BLACKBONE_OPENSUBTITLES_KEY env var or storage/opensubtitles_key.txt file) — and Whisper is used only as a fallback, transcribing in chunks with real progress. Progress bar under the video (cards and details) during search/transcription and during the «Video with subtitles (MP4)» download, with a true percentage while saving. Cinema, Neon, Minimal and Big preset buttons in the «Style» panel. Expressive voice realism v3: new attack-restoration stage (_onset_realism) applied only to the converted voice — multiband micro-dynamics (fast vs slow envelopes at 250 Hz / 4 kHz), time-domain attack sharpening and a spectral-flux mask that brings back consonants and transients RVC tends to smear over time; no original audio added. Audio bugfix: STFT processing with boundary=None created huge spikes at the signal edges that made downstream limiters turn the whole level down; all STFT/ISTFT sites fixed (spectral cleanup, timbre transplant, attack restoration) plus the thread crash hook (args.tb)."),
        ],
    },
    {
        "v": "6.53",
        "date": "2026-12",
        "title": ["Versione 6.53", "Version 6.53"],
        "notes": [
            _n("6.53", "6.53",
               "Sottotitoli v2: timestamp parola per parola da Whisper con highlight karaoke in tempo reale (la parola cantata si accende e si ingrandisce, le gia' dette restano colorate; nel file scaricato con tag ASS \\kf). Font Segoe UI grassetto. Nuovo pannello «Stile» accanto a CC su card e dettaglio: font, dimensione, colore testo, colore parola cantata, intensita' sfondo scuro, posizione (sotto/centro/sopra) e grassetto, con anteprima immediata nel player; le scelte sono salvate e applicate al download «Video con sottotitoli». Corretti i pulsanti CC: sulla card il pulsante era fuori dal wrapper del video (non si avviava nulla) e nel dettaglio l'handler inline non trovava la funzione dentro la IIFE. Voce espressiva: mix di voce originale ridotto a 0.04, blend degli alti veri da 0.55 a 0.28 (massimo adattivo 0.42) e trapianto spettrale piu' delicato: niente piu' voce non convertita udibile sotto la cover.",
               "Subtitles v2: word-by-word timestamps from Whisper with real-time karaoke highlighting (the sung word lights up and grows, already-sung words stay colored; in the downloaded file via ASS \\kf tags). Bold Segoe UI font. New «Style» panel next to CC on cards and details: font, size, text color, sung-word color, dark-background strength, position (bottom/center/top) and bold, with an immediate preview in the player; choices are saved and applied to the «Video with subtitles» download. Fixed the CC buttons: on cards the button was outside the video wrapper (nothing started) and in details the inline handler could not find the function inside the IIFE. Expressive voice: original-voice mix reduced to 0.04, real-highs blend from 0.55 to 0.28 (adaptive cap 0.42) and gentler spectral transplant: no more unconverted voice audible under the cover."),
        ],
    },
    {
        "v": "6.52",
        "date": "2026-12",
        "title": ["Versione 6.52", "Version 6.52"],
        "notes": [
            _n("6.52", "6.52",
               "Pulsante CC (sottotitoli automatici) anche sul video nelle card della Coda, non solo nel dettaglio del lavoro, con lo stesso overlay scenografico (leggero scurimento dietro al testo). Voce espressiva (realismo v2): trapianto di prosodia originale sulla voce convertita (confronto F0 a 100 fps, correzione limitata a +-35 centesimi, drift limitato a +-60 ms per non perdere il sincrono con la base), trapianto di inviluppo spettrale verso le risonanze vere (via l'effetto metallo/sordo di RVC), blend consonanti/respiro adattivo calcolato trama per trama, de-esser espressivo ora applicato davvero sulla voce.",
               "CC button (automatic subtitles) also on the video in Queue cards, not only in the job details, with the same scenic overlay (slight darkening behind the text). Expressive voice (realism v2): original-prosody transplant onto the converted voice (F0 comparison at 100 fps, correction limited to +-35 cents, drift limited to +-60 ms to never lose sync with the backing), spectral-envelope transplant toward the real resonances (removes RVC's metallic/muffled sound), consonant/breath blend adaptive per frame, expressive de-esser now really applied to the voice."),
        ],
    },
    {
        "v": "6.51",
        "date": "2026-12",
        "title": ["Versione 6.51", "Version 6.51"],
        "notes": [
            _n("6.51", "6.51",
               "Sottotitoli automatici per i video MP4 dei lavori: pulsante CC nel dettaglio del lavoro che trascrive la voce convertita con Whisper (download modello ~500 MB alla prima volta, poi in cache) e la mostra in overlay scenografici (testo bianco grande, leggero scurimento semitrasparente dietro alle parole, entrata animata); nuovo pulsante «Video con sottotitoli (MP4)» per scaricare il video con i sottotitoli bruciati dentro (stile ASS: Arial 54, contorno scuro, ombra morbida). Voce espressiva (realismo): blend degli alti veri dell'originale portato a 0.55 e riverbero minimo 0.12 sempre attivo per un suono da stanza reale.",
               "Automatic subtitles for job MP4 videos: a CC button in the job details transcribes the converted voice with Whisper (model download ~500 MB the first time, then cached) and shows it in scenic overlays (big white text, slight semi-transparent darkening behind the words, animated entrance); new «Video with subtitles (MP4)» button to download the video with subtitles burned in (ASS style: Arial 54, dark outline, soft shadow). Expressive voice (realism): real-highs blend raised to 0.55 and a minimum 0.12 reverb always on for a real-room sound."),
        ],
    },
    {
        "v": "6.50",
        "date": "2026-12",
        "title": ["Versione 6.50", "Version 6.50"],
        "notes": [
            _n("6.50", "6.50",
               "Scheda Remix: la voce AI della cover resta, la base viene rifatta con stessa melodia ma nuovi strumenti/carattere (tipi Heavenly soave, Notte chill, Pop moderno, Rock, Lo-fi, Live, Brillante; controlli pad celestiale, sub, lavaggio riverbero, dolcezza, bassi, presenza, aria, saturazione, compattezza, velocità). Pulsante Remix anche sulle card della Coda. Conversione: opzione «Voce espressiva (realismo)» con pitch RMVPE, indice soft, vibrato e dinamica fedeli all'originale, consonanti/respiro veri sotto la voce, declicker anti-crackle, pulizia spettrale e correzione salti di ottava attiva. Duetto/split: cori abbassati mentre canta la principale (ducking), fallback se lo split fallisce, e cantanti A/B ancorati (principale = chi canta di più) con sequenza stabilizzata: niente più scambi o voci mischiate. Corretti: logo animato dell'intro (selettore CSS), «Pulisci caricamenti» non cancella più le canzoni dei job finiti, Remix possibile anche dalla cover finita se la canzone caricata è stata rimossa.",
               "Remix tab: the cover's AI voice stays, the backing is redone with the same melody but new instruments/character (Heavenly dreamy, Chill night, Modern pop, Rock, Lo-fi, Live, Bright types; heavenly pad, sub layer, reverb wash, softness, bass, presence, air, saturation, tightness and tempo controls). Remix button also on Queue cards. Conversion: new «Expressive voice (realism)» option with RMVPE pitch, soft index, vibrato and dynamics faithful to the original, real consonants/breath under the voice, anti-crackle declicker, spectral cleanup and working octave-jump correction. Duet/split: backing ducked while the lead sings, fallback if the split fails, and singers A/B anchored (lead = who sings most) with a stabilized sequence: no more swaps or mixed voices. Fixes: animated intro logo (CSS selector), «Clear uploads» no longer deletes finished jobs' songs, Remix also works from the finished cover if the uploaded song was removed."),
        ],
    },
    {
        "v": "6.00",
        "date": "2026-12",
        "title": ["Versione 6.00", "Version 6.00"],
        "notes": [
            _n("6.00", "6.00",
               "Logo BlackBone animato a tempo di musica sui video MP4 scaricati (Conversione, Musica e overlay). I video dei lavori in Coda si guardano nel pannello del lavoro, senza la barra audio sotto. Studio: nuova sezione «Strumentale più pulita» (corpi, chiarezza, stereo) e look «Strumentale lucida».",
               "Animated music-reactive BlackBone logo on downloaded MP4 videos (Conversion, Music and overlay). Queue job videos are watchable inside the job panel, with no audio bar underneath. Studio: new «Cleaner backing track» section (fullness, clarity, width) and «Polished backing» look."),
        ],
    },
    {
        "v": "5.20",
        "date": "2026-12",
        "title": ["Versione 5.20", "Versione 5.20"],
        "notes": [
            _n("5.20", "5.20",
               "NEW UI  + FIXES",
               "NEW UI  + FIXES"),
        ],
    },
    {
        "v": "5.10",
        "date": "2026-11",
        "title": ["Versione 5.10", "Versione 5.10"],
        "notes": [
            _n("5.10-STABLE", "5.10-STABLE",
               "Bug-Fix",
               "Bug-Fix"),
        ],
    },
    {
        "v": "5.00",
        "date": "2026-11",
        "title": ["Versione 5.00", "Versione 5.00"],
        "notes": [
            _n("5.00-STABLE", "5.00-STABLE",
               "Bug-fix+remodelled ui+new functions",
               "Bug-fix+remodelled ui+new functions"),
        ],
    },
    {
        "v": "3.99",
        "date": "2026-11",
        "title": ["Versione 3.99", "Versione 3.99"],
        "notes": [
            _n("5.00-STABLE", "5.00-STABLE",
               "Bug-fix+remodelled ui+new functions",
               "Bug-fix+remodelled ui+new functions"),
        ],
    },
    {
        "v": "3.51-ALPHA",
        "date": "2026-11",
        "title": ["Alpha 3.51", "Alpha 3.51"],
        "notes": [
            _n("3.99-STABLE", "3.99-STABLE",
               "bug fixes-Reduce artifacts-Enhance voice",
               "bug fixes-Reduce artifacts-Enhance voice"),
        ],
    },
    {
        "v": "3.15-ALPHA",
        "date": "2026-11",
        "title": ["Alpha 3.15", "Alpha 3.15"],
        "notes": [
            _n("3.51-ALPHA", "3.51-ALPHA",
               "bug fixes+voice recognition",
               "bug fixes+voice recognition"),
        ],
    },
    {
        "v": "3.13-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 3.13", "Alpha 3.13"],
        "notes": [
            _n("3.13-ALPHA", "3.13-ALPHA",
               "Bug fix",
               "Bug fix"),
        ],
    },
    {
        "v": "3.12-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 3.12", "Alpha 3.12"],
        "notes": [
            _n("Versione 3.12 ALPHA", "Version 3.12 ALPHA",
               "Ecco cosa c'è di nuovo in questa versione.",
               "Here is what's new in this version."),
        ],
    },
    {
        "v": "3.00-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 3.00", "Alpha 3.00"],
        "notes": [
            _n("Versione 3.12 ALPHA", "Version 3.12 ALPHA",
               "Aggiornamento installer ALPHA 3.12: rimosso pannello admin, scheda licenze, UI copiata dall'installer precedente.",
               "ALPHA 3.12 installer update: admin panel removed, license tab, UI copied from previous installer."),
            _n("Voce originale intatta sulla nuova base", "Original vocal preserved on the new backing track",
               "Carica la tua voce: l'AI crea una base su misura per tonalita' e durata, rimuove le eventuali voci generate e abbina la registrazione originale senza trasformarla.",
               "Upload your vocal: AI creates a backing track tailored to its key and duration, removes any generated vocals, and pairs the original recording without transforming it."),
            _n("Basi musicali nella coda", "Backing tracks in the queue",
               "La scheda Base musicale resta disponibile per creare nuove basi, ma il risultato non ha piu' un player separato: compare nella Coda e si ascolta con il player e la barra globali.",
               "The Backing track tab remains available for creating tracks, but results no longer have a separate player: they appear in the Queue and use the global player and playback bar."),
            _n("Descrizione libera della base", "Free-form backing-track description",
               "Descrivi strumenti, atmosfera, arrangiamento e dettagli del sound: la richiesta si combina con stile, preset, BPM e tonalita' scelti.",
               "Describe instruments, mood, arrangement and sound details: your prompt combines with the selected style, preset, BPM and key."),
            _n("Ricerca precisa nelle voci online", "Accurate online voice search",
               "La ricerca per iniziali considera il nome del modello e ignora le descrizioni tra parentesi: scrivendo \"tr\" non vengono piu' mostrate voci che contengono \"train\" solo nelle note.",
               "Prefix search matches the model name and ignores descriptions in parentheses: searching \"tr\" no longer shows voices that mention \"train\" only in their notes."),
            _n("Generatore musicale opzionale", "Optional music generator",
               "Il generatore AI ACE-Step si installa da Scarica > Componenti solo se lo vuoi: servono circa 8,3 GB di modelli e dipendenze aggiuntive. La GPU e Torch gia' installati vengono conservati.",
               "Install the ACE-Step AI generator from Downloads > Components only if you want it: it needs about 8.3 GB of model files and additional dependencies. Existing Torch and GPU support are preserved."),
            _n("Generatore di basi musicali", "Music backing-track generator",
               "Genera basi strumentali con ACE-Step v1, oltre 20 stili, preset di produzione e scelta automatica. La voce puo' guidare melodia, tonalita' e durata; la reference viene separata e le sue voci escluse. I lavori entrano nella coda e usano il player globale.",
               "Generate instrumentals with ACE-Step v1, 20+ styles, production presets and automatic style selection. A vocal can guide melody, key and duration; references are separated and their vocals excluded. Jobs enter the main queue and use the global player."),
            _n("Ricerca voci per iniziali", "Search voices by name prefix",
               "Nelle schede Download e Voice Models la ricerca trova le parole che iniziano con le lettere digitate e ignora le risposte obsolete mentre continui a scrivere.",
               "In Downloads and Voice Models, search matches words that begin with the letters you type and ignores stale results as you continue typing."),
            _n("Voci da Voice Models.com", "Voices from Voice Models.com",
               "Cerca nel catalogo pubblico di Voice Models.com e installa direttamente i modelli con link Hugging Face supportati. Gli altri si aprono sul sito per il download manuale.",
               "Search the public Voice Models.com catalog and directly install supported Hugging Face models. Other models open on the site for manual download."),
            _n("Indici RVC che non bloccano piu' l'app", "RVC indexes no longer crash the app",
               "Gli indici FAISS vengono verificati in un processo separato: se la ricerca nativa va in crash, la conversione continua senza indice.",
               "FAISS indexes are checked in a separate process: if native search crashes, conversion continues without the index."),
            _n("Gestione licenze solo per il proprietario", "License management for the owner only",
               "La scheda amministrativa delle licenze non si apre per gli utenti finali, nemmeno tramite collegamento diretto.",
               "The administrative license panel cannot be opened by end users, including through a direct link."),
            _n("Aggiornamenti da GitHub, senza reinstallare", "Updates from GitHub, no reinstall",
               "L'app controlla da sola se c'e' una versione nuova e, quando la trova, chiede: \"Vuoi installare l'aggiornamento?\". Si scarica l'installer, l'app si chiude, l'installer sostituisce i file e la riapre. Modelli, canzoni e licenza restano intatti.",
               "The app checks on its own whether a new version is out and, when it finds one, it asks: \"Do you want to install the update?\". The installer is downloaded, the app closes, the installer replaces the files and reopens it. Models, songs and license stay untouched."),
            _n("Livelli di licenza che contano davvero", "License tiers that really count",
               "Standard, Studio e Pro non sono piu' solo un'etichetta: ogni livello ha i suoi formati di export, il suo numero di modelli, la sua coda e l'allenamento della voce. Il livello e' dentro la chiave firmata, quindi non si puo' cambiare.",
               "Standard, Studio and Pro are no longer just a label: each tier has its own export formats, model count, queue and voice training. The tier is inside the signed key, so it cannot be changed."),
            _n("Copertina dentro il file esportato", "Cover inside the exported file",
               "Ogni canzone esportata porta con se' la sua immagine: la copertina finisce dentro il WAV, l'MP3 e il FLAC, cosi' il brano si vede gia' in qualsiasi lettore.",
               "Every exported song carries its own image: the cover ends up inside the WAV, MP3 and FLAC, so the track already shows a picture in any player."),
            _n("Lo sfondo pulsa a tempo di musica", "The background pulses to the beat",
               "L'interfaccia sente i bassi del brano che suona e muove lo sfondo al ritmo: piu' luce e piu' respiro quando il ritmo parte.",
               "The interface listens to the bass of the song playing and moves the background with it: more light and more breathing when the beat kicks in."),
            _n("Revoca da lontano, senza reinstallare", "Revoke remotely, without reinstalling",
               "Ora la chiave di licenza porta con se' l'indirizzo dove controllare se e' ancora valida: se la revochi dal pannello, l'app sul computer del cliente si blocca entro un minuto, anche se e' gia' installata da mesi.",
               "The license key now carries the address where it checks if it is still valid: if you revoke it from the panel, the app on the customer computer locks within a minute, even if it was installed months ago."),
            _n("File del cliente nascosti e protetti", "Customer files hidden and protected",
               "Sul computer del cliente i file dell'app non compaiono piu' in Esplora File e, se qualcuno li cancella o li modifica, l'app li rimette a posto al prossimo avvio. Per toglierli davvero serve il disinstaller.",
               "On the customer computer the app files no longer show up in File Explorer and, if someone deletes or edits them, the app puts them back on the next start. Removing them for real takes the uninstaller."),
            _n("Voce pulita prima della conversione", "Clean voice before the conversion",
               "Una porta morbida sulla voce separata toglie code di riverbero e soffi: la conversione parte da un segnale molto piu' pulito.",
               "A soft gate on the separated voice removes reverb tails and hisses: the conversion starts from a much cleaner signal."),
            _n("Salto di ottava corretto", "Octave jumps fixed",
               "Se il modello scivola di un'ottava, il tratto viene riportato al valore vicino: niente piu' note improvvise.",
               "If the model slides by an octave, the passage is brought back to the closest value: no more sudden jumps."),
            _n("Voce originale sotto la convertita", "Original voice under the converted one",
               "Fino al 30% della voce vera resta sotto la cover: respiri e consonanti autentici, e gli artefatti si nascondono.",
               "Up to 30% of the real voice stays under the cover: authentic breaths and consonants, and the artefacts hide."),
            _n("Vibrato regolabile", "Adjustable vibrato",
               "Un cursore decide quanto vibrato tenere: naturale, morbido oppure pitch stabilizzato per le voci stonate.",
               "A slider decides how much vibrato to keep: natural, soft, or stabilised pitch for out-of-tune voices."),
            _n("Velocita' del brano", "Track speed",
               "Slowed, nightcore o velocita' normale: voce e strumentale vengono stirati insieme, il tono non cambia.",
               "Slowed, nightcore or normal speed: voice and instrumental are stretched together, the pitch does not change."),
            _n("Stili pronti", "Ready-made styles",
               "Un click imposta velocita', tono, filtri ed effetti per uno stile molto usato: slowed, nightcore, acustica, lo-fi, live, telefono.",
               "One click sets speed, pitch, filters and effects for a much-used style: slowed, nightcore, acoustic, lo-fi, live, phone."),
            _n("De-esser e respiri", "De-esser and breaths",
               "Due cursori nuovi: le 's' sibilanti si attenuano e i respiri si possono spegnere quando non servono.",
               "Two new sliders: hissy 's' sounds are tamed and breaths can be faded out when they are not needed."),
            _n("Solo strumentale", "Instrumental only",
               "Un solo passaggio genera la base senza voce: pronta per il karaoke o per tenere sotto la tua interpretazione.",
               "One single pass produces the backing track without the voice: ready for karaoke or to keep under your own singing."),
            _n("Controllo automatico", "Automatic check",
               "Il motore misura il risultato e segnala clip, passaggi muti e salti di pitch con un punteggio di qualita'.",
               "The engine measures the result and flags clipping, silent passages and pitch jumps with a quality score."),
            _n("Estensione della voce", "Vocal range",
               "Il motore misura l'estensione della voce (in Hz e semitoni) e suggerisce il tono piu' comodo per il tuo modello.",
               "The engine measures the vocal range (Hz and semitones) and suggests the most comfortable key for your model."),
            _n("QR per il telefono", "QR for the phone",
               "Un codice QR porta l'indirizzo dell'app direttamente sul telefono: si apre e si entra con il PIN.",
               "A QR code takes the app address straight to the phone: open it and log in with the PIN."),
            _n("Licenze e cronologia", "Licenses and history",
               "La pagina Cronologia mostra tutte le versioni, e la licenza lega l'app al computer che la usa.",
               "The History page lists every version, and the license ties the app to the computer that runs it."),
        ],
    },
    {
        "v": "2.10-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 2.10", "Alpha 2.10"],
        "notes": [
            _n("Voce originale intatta sulla nuova base", "Original vocal preserved on the new backing track",
               "Carica la tua voce: l'AI crea una base su misura per tonalita' e durata, rimuove le eventuali voci generate e abbina la registrazione originale senza trasformarla.",
               "Upload your vocal: AI creates a backing track tailored to its key and duration, removes any generated vocals, and pairs the original recording without transforming it."),
        ],
    },
    {
        "v": "2.00-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 2.00", "Alpha 2.00"],
        "notes": [
            _n("Basi musicali nella coda", "Backing tracks in the queue",
               "La scheda Base musicale resta disponibile per creare nuove basi, ma il risultato non ha piu' un player separato: compare nella Coda e si ascolta con il player e la barra globali.",
               "The Backing track tab remains available for creating tracks, but results no longer have a separate player: they appear in the Queue and use the global player and playback bar."),
            _n("Descrizione libera della base", "Free-form backing-track description",
               "Descrivi strumenti, atmosfera, arrangiamento e dettagli del sound: la richiesta si combina con stile, preset, BPM e tonalita' scelti.",
               "Describe instruments, mood, arrangement and sound details: your prompt combines with the selected style, preset, BPM and key."),
            _n("Ricerca precisa nelle voci online", "Accurate online voice search",
               "La ricerca per iniziali considera il nome del modello e ignora le descrizioni tra parentesi: scrivendo \"tr\" non vengono piu' mostrate voci che contengono \"train\" solo nelle note.",
               "Prefix search matches the model name and ignores descriptions in parentheses: searching \"tr\" no longer shows voices that mention \"train\" only in their notes."),
        ],
    },
    {
        "v": "1.20-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 1.20", "Alpha 1.20"],
        "notes": [
            _n("Generatore musicale opzionale", "Optional music generator",
               "Il generatore AI ACE-Step si installa da Scarica > Componenti solo se lo vuoi: servono circa 8,3 GB di modelli e dipendenze aggiuntive. La GPU e Torch gia' installati vengono conservati.",
               "Install the ACE-Step AI generator from Downloads > Components only if you want it: it needs about 8.3 GB of model files and additional dependencies. Existing Torch and GPU support are preserved."),
            _n("Ricerca voci per iniziali", "Search voices by name prefix",
               "Nelle schede Download e Voice Models la ricerca trova le parole che iniziano con le lettere digitate e ignora le risposte obsolete mentre continui a scrivere.",
               "In Downloads and Voice Models, search matches words that begin with the letters you type and ignores stale results as you continue typing."),
            _n("Generatore di basi musicali", "Music backing-track generator",
               "Genera basi strumentali con ACE-Step v1, oltre 20 stili, preset di produzione e scelta automatica. La voce puo' guidare melodia, tonalita' e durata; la reference viene separata e le sue voci escluse. I lavori entrano nella coda e usano il player globale.",
               "Generate instrumentals with ACE-Step v1, 20+ styles, production presets and automatic style selection. A vocal can guide melody, key and duration; references are separated and their vocals excluded. Jobs enter the main queue and use the global player."),
        ],
    },
    {
        "v": "1.11-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 1.11", "Alpha 1.11"],
        "notes": [
            _n("Generatore di basi musicali", "Music backing-track generator",
               "Crea basi strumentali locali in stili come Brazilian phonk e heavy bass. La voce guida tonalita' e durata; una reference viene separata e analizzata solo per groove, BPM e accordi, senza riutilizzare le voci o scaricare un nuovo modello musicale.",
               "Create local instrumental backing tracks in styles such as Brazilian phonk and heavy bass. A vocal guides key and duration; a reference is separated and analyzed only for groove, BPM and chords, without reusing vocals or downloading a new music model."),
            _n("Ricerca voci per iniziali", "Search voices by name prefix",
               "Nelle schede Download e Voice Models la ricerca trova le parole che iniziano con le lettere digitate e ignora le risposte obsolete mentre continui a scrivere.",
               "In Downloads and Voice Models, search matches words that begin with the letters you type and ignores stale results as you continue typing."),
        ],
    },
    {
        "v": "1.10-ALPHA",
        "date": "2026-10",
        "title": ["Alpha 1.10", "Alpha 1.10"],
        "notes": [
            _n("Ricerca voci su Voice Models.com", "Search voices on Voice Models.com",
               "La scheda Download cerca nel catalogo pubblico di Voice Models.com. I link Hugging Face compatibili si installano direttamente; gli altri aprono la pagina originale.",
               "The Downloads tab searches the public Voice Models.com catalog. Compatible Hugging Face links install directly; other models open their original page."),
            _n("Ricerca FAISS isolata", "Isolated FAISS search",
               "La verifica dell'indice avviene in un processo separato. Se un indice provoca un crash nativo, viene disattivato e la conversione prosegue senza indice.",
               "Index validation runs in a separate process. If an index causes a native crash, it is disabled and conversion continues without it."),
            _n("Pannello licenze nascosto agli utenti", "License panel hidden from end users",
               "Il pannello del proprietario non si apre agli utenti finali neanche con un collegamento diretto; le API amministrative mantengono i controlli lato server.",
               "The owner's panel cannot be opened by end users, including through a direct link; administrative APIs retain server-side checks."),
        ],
    },
    {
        "v": "1.01-ALPHA",
        "date": "2026-10",
        "title": ["Schede che si organizzano come vuoi", "Tabs arranged as you like"],
        "notes": [
            _n("Organizza le schede, davvero", "Organise the tabs, for real",
               "Tieni premuto un blocco e spostalo su o giu', scegli se deve essere largo o a colonna, e la scelta resta anche chiudendo l'app.",
               "Hold a block and drag it up or down, choose whether it should be wide or in a column, and the choice stays even after closing the app."),
            _n("Aggiornamenti da GitHub, senza reinstallare", "Updates from GitHub, no reinstall",
               "L'app controlla da sola se c'e' una versione nuova e, quando la trova, chiede: \"Vuoi installare l'aggiornamento?\". Si scarica l'installer, l'app si chiude, l'installer sostituisce i file e la riapre.",
               "The app checks on its own whether a new version is out and, when it finds one, it asks: \"Do you want to install the update?\". The installer is downloaded, the app closes, the installer replaces the files and reopens it."),
            _n("Livelli di licenza che contano davvero", "License tiers that really count",
               "Standard, Studio e Pro hanno formati, modelli, coda e training propri: il livello e' dentro la chiave firmata, quindi non si puo' cambiare.",
               "Standard, Studio and Pro have their own formats, models, queue and training: the tier is inside the signed key, so it cannot be changed."),
            _n("Copertina dentro il file esportato", "Cover inside the exported file",
               "Ogni canzone esportata porta con se' la sua immagine dentro il WAV, l'MP3 e il FLAC.",
               "Every exported song carries its own image inside the WAV, MP3 and FLAC."),
            _n("Lo sfondo pulsa a tempo di musica", "The background pulses to the beat",
               "L'interfaccia sente i bassi del brano che suona e muove lo sfondo al ritmo.",
               "The interface listens to the bass of the song playing and moves the background with it."),
        ],
    },
    {
        "v": "1.00-ALPHA",
        "date": "2026-10",
        "title": ["Aggiornamenti automatici e licenze vere", "Automatic updates and real license tiers"],
        "notes": [
            _n("Aggiornamenti da GitHub, senza reinstallare", "Updates from GitHub, no reinstall",
               "L'app controlla da sola se c'e' una versione nuova e, quando la trova, chiede: \"Vuoi installare l'aggiornamento?\". Si scarica l'installer, l'app si chiude, l'installer sostituisce i file e la riapre. Modelli, canzoni e licenza restano intatti.",
               "The app checks on its own whether a new version is out and, when it finds one, it asks: \"Do you want to install the update?\". The installer is downloaded, the app closes, the installer replaces the files and reopens it. Models, songs and license stay untouched."),
            _n("Livelli di licenza che contano davvero", "License tiers that really count",
               "Standard, Studio e Pro non sono piu' solo un'etichetta: ogni livello ha i suoi formati di export, il suo numero di modelli, la sua coda e l'allenamento della voce. Il livello e' dentro la chiave firmata, quindi non si puo' cambiare.",
               "Standard, Studio and Pro are no longer just a label: each tier has its own export formats, model count, queue and voice training. The tier is inside the signed key, so it cannot be changed."),
            _n("Copertina dentro il file esportato", "Cover inside the exported file",
               "Ogni canzone esportata porta con se' la sua immagine: la copertina finisce dentro il WAV, l'MP3 e il FLAC, cosi' il brano si vede gia' in qualsiasi lettore.",
               "Every exported song carries its own image: the cover ends up inside the WAV, MP3 and FLAC, so the track already shows a picture in any player."),
            _n("Lo sfondo pulsa a tempo di musica", "The background pulses to the beat",
               "L'interfaccia sente i bassi del brano che suona e muove lo sfondo al ritmo: piu' luce e piu' respiro quando il ritmo parte.",
               "The interface listens to the bass of the song playing and moves the background with it: more light and more breathing when the beat kicks in."),
        ],
    },
    {
        "v": "0.90-ALPHA",
        "date": "2026-10",
        "title": ["Studio completo", "The full studio"],
        "notes": [
            _n("Revoca da lontano, senza reinstallare", "Revoke remotely, without reinstalling",
               "Ora la chiave di licenza porta con se' l'indirizzo dove controllare se e' ancora valida: se la revochi dal pannello, l'app sul computer del cliente si blocca entro un minuto, anche se e' gia' installata da mesi.",
               "The license key now carries the address where it checks if it is still valid: if you revoke it from the panel, the app on the customer computer locks within a minute, even if it was installed months ago."),
            _n("File del cliente nascosti e protetti", "Customer files hidden and protected",
               "Sul computer del cliente i file dell'app non compaiono piu' in Esplora File e, se qualcuno li cancella o li modifica, l'app li rimette a posto al prossimo avvio. Per toglierli davvero serve il disinstaller.",
               "On the customer computer the app files no longer show up in File Explorer and, if someone deletes or edits them, the app puts them back on the next start. Removing them for real takes the uninstaller."),
            _n("Voce pulita prima della conversione", "Clean voice before the conversion",
               "Una porta morbida sulla voce separata toglie code di riverbero e soffi: la conversione parte da un segnale molto piu' pulito.",
               "A soft gate on the separated voice removes reverb tails and hisses: the conversion starts from a much cleaner signal."),
            _n("Salto di ottava corretto", "Octave jumps fixed",
               "Se il modello scivola di un'ottava, il tratto viene riportato al valore vicino: niente piu' note improvvise.",
               "If the model slides by an octave, the passage is brought back to the closest value: no more sudden jumps."),
            _n("Voce originale sotto la convertita", "Original voice under the converted one",
               "Fino al 30% della voce vera resta sotto la cover: respiri e consonanti autentici, e gli artefatti si nascondono.",
               "Up to 30% of the real voice stays under the cover: authentic breaths and consonants, and the artefacts hide."),
        ],
    },
    {
        "v": "0.80-ALPHA",
        "date": "2026-09",
        "title": ["Copertine e visualizzatore", "Covers and visualiser"],
        "notes": [
            _n("Copertine generate", "Generated covers",
               "Ogni canzone riceve un'immagine unica con le iniziali: l'interfaccia prende i colori dalla copertina.",
               "Every song gets a unique image with its initials: the interface takes its colours from the cover."),
            _n("Visualizzatore a tutto schermo", "Full-screen visualiser",
               "Il pulsante a onde apre un grande spettro animato, con i colori del brano che si muovono.",
               "The wave button opens a big animated spectrum, moving with the colours of the track."),
            _n("Dock di riproduzione", "Playback dock",
               "La barra in basso riproduce l'originale e le cover, con l'onda, il tempo e l'annullamento.",
               "The bar at the bottom plays the original and the covers, with the wave, the time and the cancel button."),
            _n("Sfondo reattivo alla musica", "Music-reactive background",
               "Lo sfondo respira con il brano: i colori si muovono piano e cambiano con la copertina.",
               "The background breathes with the track: the colours drift slowly and change with the cover."),
        ],
    },
    {
        "v": "0.70-ALPHA",
        "date": "2026-08",
        "title": ["Aiuto e ricerca", "Help and search"],
        "notes": [
            _n("Novita' e changelog", "News and changelog",
               "Il chip in alto a destra apre le note di rilascio: cosa e' cambiato dall'ultima volta.",
               "The chip at the top right opens the release notes: what changed since last time."),
            _n("Aiuto contestuale", "Contextual help",
               "Ogni scheda ha il pulsante '?': spiega i campi uno per uno, nella lingua scelta.",
               "Every tab has a '?' button: it explains the fields one by one, in the chosen language."),
            _n("Ricerca globale", "Global search",
               "Ctrl+K trova in un attimo canzoni, voci e impostazioni.",
               "Ctrl+K finds songs, voices and settings in a flash."),
            _n("Tour guidato", "Guided tour",
               "Una guida passo passo mostra le schede al primo avvio, e si rivede quando vuoi.",
               "A step-by-step guide shows the tabs on the first start, and you can replay it any time."),
        ],
    },
    {
        "v": "0.60-ALPHA",
        "date": "2026-08",
        "title": ["L'app anche dal telefono", "The app on the phone"],
        "notes": [
            _n("Accesso con PIN", "PIN access",
               "Un codice a 4 cifre protegge l'app: chi non conosce il PIN non entra.",
               "A 4-digit code protects the app: without the PIN nobody gets in."),
            _n("Indirizzi di rete", "Network addresses",
               "L'app elenca gli indirizzi utilizzabili: Wi-Fi di casa, Tailscale, hotspot.",
               "The app lists the usable addresses: home Wi-Fi, Tailscale, hotspot."),
            _n("Conversioni dal telefono", "Conversions from the phone",
               "Dal telefono si carica, si converte, si ascolta e si scarica la cover finita.",
               "From the phone you can upload, convert, listen and download the finished cover."),
        ],
    },
    {
        "v": "0.50-ALPHA",
        "date": "2026-07",
        "title": ["Aspetto e suoni", "Looks and sounds"],
        "notes": [
            _n("Tema chiaro e scuro", "Light and dark theme",
               "L'interfaccia si adatta a chi preferisce uno stile chiaro, con contrasto regolabile.",
               "The interface adapts to a light style, with adjustable contrast."),
            _n("Vetro smerigliato", "Frosted glass",
               "Dock, pannelli e finestre diventano vetro: si puo' spegnere se la grafica fa fatica.",
               "Dock, panels and windows become glass: you can switch it off if the graphics struggle."),
            _n("Suoni dell'interfaccia", "Interface sounds",
               "Segnali brevi e morbidi per l'avvio, la fine del lavoro e gli errori.",
               "Short and soft signals for the start, the end of a job and the errors."),
            _n("Lingua italiano/inglese", "Italian/English language",
               "Tutta l'interfaccia si traduce, compresi i messaggi di errore.",
               "The whole interface is translated, error messages included."),
        ],
    },
    {
        "v": "0.40-ALPHA",
        "date": "2026-07",
        "title": ["Duetto e mixer", "Duet and mixer"],
        "notes": [
            _n("Duetto con due voci", "Duet with two voices",
               "Due modelli cantano la stessa linea: con tono, ritardo e bilanciamento regolabili.",
               "Two models sing the same line: with adjustable pitch, delay and balance."),
            _n("Sezioni con voci diverse", "Sections with different voices",
               "La canzone si divide in sezioni e ogni sezione usa la voce che scegli tu.",
               "The song is split into sections and each one uses the voice you pick."),
            _n("Mixer rapido", "Quick mixer",
               "Tono, volume, riverbero e saturazione in un colpo solo, con l'anteprima immediata.",
               "Pitch, volume, reverb and saturation at once, with instant preview."),
            _n("Preset personali", "Personal presets",
               "Salvi la combinazione che preferisci e la ritrovi con un click.",
               "Save the combination you like and find it again with one click."),
        ],
    },
    {
        "v": "0.30-ALPHA",
        "date": "2026-06",
        "title": ["Coda e statistiche", "Queue and statistics"],
        "notes": [
            _n("Coda di lavorazione", "Work queue",
               "I lavori partono uno dopo l'altro e puoi annullarli: la GPU resta al massimo.",
               "The jobs run one after another and you can cancel them: the GPU stays at full load."),
            _n("Statistiche", "Statistics",
               "Copertine completate, tempo medio, errori e lavoro degli ultimi 14 giorni.",
               "Finished covers, average time, errors and the work of the last 14 days."),
            _n("Regole di coda", "Queue rules",
               "Regole automatiche: se il brano e' lungo si usa il modello veloce, e simili.",
               "Automatic rules: a long song uses the fast model, and so on."),
            _n("Cestino", "Trash",
               "Le canzoni eliminate restano qualche giorno e puoi ripristinarle.",
               "Deleted songs stay for a few days and you can restore them."),
        ],
    },
    {
        "v": "0.20-ALPHA",
        "date": "2026-05",
        "title": ["Modelli e allenamento", "Models and training"],
        "notes": [
            _n("Gestione dei modelli", "Model management",
               "Importa i modelli RVC, rinomina, cerca e ascolta un'anteprima prima di sceglierli.",
               "Import RVC models, rename, search and listen to a preview before choosing."),
            _n("Allenamento sul PC", "Training on your PC",
               "Allenare una voce dai tuoi registrazioni, con le impostazioni giuste per la tua scheda.",
               "Train a voice from your own recordings, with the right settings for your GPU."),
            _n("Seed-VC", "Seed-VC",
               "Un secondo motore che clona la voce da 10-30 secondi di registrazione, senza addestramento.",
               "A second engine that clones a voice from 10-30 seconds of audio, with no training."),
        ],
    },
    {
        "v": "0.10-ALPHA",
        "date": "2026-04",
        "title": ["Prima versione", "First version"],
        "notes": [
            _n("Conversione RVC", "RVC conversion",
               "La voce di una canzone viene trasformata con un modello, in locale, senza mandare nulla online.",
               "The voice of a song is transformed with a model, locally, with nothing sent online."),
            _n("Separazione voce e base", "Voice and backing separation",
               "La canzone viene divisa in voce e strumentale con Demucs, poi rimessa insieme.",
               "The song is split into voice and instrumental with Demucs, then mixed back together."),
            _n("Interfaccia a schede", "Tabbed interface",
               "Studio, coda, modelli, download e impostazioni: tutto ordinato in schede.",
               "Studio, queue, models, downloads and settings: everything ordered in tabs."),
        ],
    },
]


def history_for(version: str = ""):
    """Tutte le versioni, dalla piu' recente alla piu' vecchia."""
    hist = list(HISTORY)
    if version:
        for h in hist:
            if h["v"] == version:
                return [h]
    return hist


def release_notes(version: str = "", lang: int = 0) -> str:
    """Testo delle note di rilascio, pronto per GitHub (markdown).

    lang 0 = italiano, 1 = inglese. Se la versione non e' in cronologia
    si usano le note dell'ultima versione.
    """
    items = []
    for h in HISTORY:
        if h["v"] == version:
            items = h.get("notes") or []
            break
    if not items:
        items = NOTES
    out = []
    for it in items:
        t = it.get("t") or ["", ""]
        p = it.get("p") or ["", ""]
        out.append(f"**{t[lang] if lang < len(t) else t[0]}**\n\n{p[lang] if lang < len(p) else p[0]}")
    return "\n\n".join(out)
