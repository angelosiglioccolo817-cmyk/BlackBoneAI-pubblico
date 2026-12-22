"""Analisi musicale e generazione di basi strumentali con ACE-Step."""
from __future__ import annotations

import gc
import math
import importlib
import re
import shutil
import threading
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from music_model import is_music_model_complete


SAMPLE_RATE = 22050
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
STYLES = {
    "brazilian_phonk": "Brazilian phonk",
    "heavy_bass": "Heavy bass",
    "drift_phonk": "Drift phonk",
    "trap": "Trap",
    "lofi": "Lo-fi",
    "house": "House",
}
MUSIC_STYLES = {
    "auto": "Automatico",
    "brazilian_phonk": "Brazilian phonk",
    "drift_phonk": "Drift phonk",
    "heavy_bass": "Heavy bass",
    "trap": "Trap",
    "drill": "Drill",
    "hip_hop": "Hip hop",
    "pop": "Pop",
    "rnb": "R&B",
    "afrobeats": "Afrobeats",
    "edm": "EDM",
    "house": "House",
    "techno": "Techno",
    "synthwave": "Synthwave",
    "rock": "Rock",
    "indie": "Indie",
    "jazz": "Jazz",
    "lofi": "Lo-fi",
    "cinematic": "Cinematica",
    "ambient": "Ambient",
    "acoustic": "Acustica",
    "latin": "Latin",
    "orchestral": "Orchestrale",
}
MUSIC_PRESETS = {
    "balanced": "Produzione bilanciata",
    "cinematic_build": "Crescita cinematografica",
    "club_drop": "Drop da club",
    "dark_atmosphere": "Atmosfera scura",
    "live_band": "Band energica",
    "dreamy": "Sognante e melodica",
    "minimal": "Minimal e profonda",
    "anthem": "Ritornello anthem",
    "retro": "Retro analogica",
    "organic": "Organica e calda",
    "summer": "Estiva e luminosa",
    "underground": "Underground ruvida",
    "emotional": "Emotiva",
    "percussive": "Percussiva",
    "none": "Nessun preset aggiuntivo",
}
_STYLE_PROMPTS = {
    "brazilian_phonk": "Brazilian phonk, baile funk percussion, distorted cowbell lead and punchy low-end",
    "drift_phonk": "dark drift phonk, gritty cowbell motifs, driving kick and distorted 808 bass",
    "heavy_bass": "modern heavy bass music, deep sub-bass, powerful drums and wide cinematic synth layers",
    "trap": "modern trap, hard-hitting 808 bass, crisp hi-hats, layered keys and spacious atmosphere",
    "drill": "dark drill, sliding sub-bass, syncopated drums, tense strings and spacious production",
    "hip_hop": "modern hip hop, sampled-sounding textures, expressive drums, warm bass and melodic hooks",
    "pop": "polished contemporary pop, memorable instrumental hooks, live-sounding drums and wide layers",
    "rnb": "smooth contemporary R&B, warm chords, deep bass, expressive drums and intimate textures",
    "afrobeats": "Afrobeats, interlocking organic percussion, warm bass, bright guitar and melodic keys",
    "edm": "festival EDM, bright synthesizers, energetic drums, a wide melodic drop and strong bass",
    "house": "deep house, four-on-the-floor kick, warm synth chords, grooving bass and subtle percussion",
    "techno": "driving melodic techno, evolving synthesizers, firm kick, hypnotic bass and layered transitions",
    "synthwave": "cinematic 1980s synthwave, analog arpeggios, gated drums, warm pads and deep bass",
    "rock": "modern alternative rock, expressive electric guitars, live drums, bass and dynamic changes",
    "indie": "indie pop, organic drums, textured guitars, warm bass and an uplifting melodic hook",
    "jazz": "modern jazz fusion, expressive piano, live-sounding drums, rich harmony and warm bass",
    "lofi": "warm lo-fi hip hop, dusty drums, mellow electric piano, subtle vinyl texture and soft bass",
    "cinematic": "cinematic soundtrack, evolving orchestral layers, dramatic percussion and a clear emotional arc",
    "ambient": "atmospheric ambient, evolving pads, delicate textures, spacious reverb and restrained low-end",
    "acoustic": "acoustic pop, natural guitar or piano, organic percussion, warm bass and an intimate arrangement",
    "latin": "modern Latin pop, syncopated Latin percussion, warm bass, bright guitar and danceable rhythm",
    "orchestral": "modern orchestral score, expressive strings, brass accents, cinematic percussion and dynamic swells",
}
_PRESET_PROMPTS = {
    "balanced": "polished, balanced mix with a clear melody and a natural dynamic range",
    "cinematic_build": "gradually build from a restrained intro to a powerful final section with evolving layers",
    "club_drop": "create a memorable, high-energy drop with a clear build-up and impactful transitions",
    "dark_atmosphere": "use a dark, moody atmosphere, deep textures and controlled tension",
    "live_band": "use convincing live-band interplay, natural dynamics and expressive drum fills",
    "dreamy": "use dreamy harmonies, airy textures and a flowing, lyrical melodic arrangement",
    "minimal": "keep the arrangement spacious and minimal, with every rhythmic detail clearly defined",
    "anthem": "build toward a bold, memorable instrumental hook with a wide, uplifting final section",
    "retro": "use warm analog-style timbres, subtle saturation and a cohesive retro production",
    "organic": "favor warm, organic timbres and natural-sounding acoustic details",
    "summer": "use bright, uplifting harmony and an open, sunlit production",
    "underground": "use raw, gritty textures and a focused, underground mix",
    "emotional": "use expressive harmony and a strong emotional arc without overwhelming the melody",
    "percussive": "feature detailed, varied percussion and rhythmic fills while keeping the low-end controlled",
}
_PIPELINE_LOCK = threading.Lock()
_PIPELINE = None
_ACE_STEP_PROGRESS_LOCK = threading.Lock()
_KEY_RE = re.compile(r"^([A-G](?:#|b)?)(?:\s+(major|minor))?$", re.I)
_PITCH_CLASS = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
    "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _parse_key(value: str | None) -> tuple[int, str] | None:
    match = _KEY_RE.fullmatch((value or "").strip())
    if not match:
        return None
    tonic = _PITCH_CLASS.get(match.group(1).upper())
    if tonic is None:
        return None
    return tonic, (match.group(2) or "minor").lower()


def _detect_key(chroma: np.ndarray) -> tuple[int, str]:
    profile = chroma.mean(axis=1)
    centered = profile - profile.mean()
    best: tuple[float, int, str] = (-float("inf"), 0, "minor")
    for mode, template in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
        template = (template - template.mean()) / (template.std() + 1e-9)
        for tonic in range(12):
            candidate = np.roll(template, tonic)
            score = float(np.dot(centered, candidate) / (np.linalg.norm(centered) * np.linalg.norm(candidate) + 1e-9))
            if score > best[0]:
                best = score, tonic, mode
    return best[1], best[2]


def _load_mono(path: Path) -> tuple[np.ndarray, int]:
    import librosa

    audio, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=300)
    if audio.size < SAMPLE_RATE:
        raise ValueError("L'audio deve durare almeno un secondo.")
    if not np.isfinite(audio).all():
        raise ValueError("L'audio contiene valori non validi.")
    return audio.astype(np.float32, copy=False), sr


def analyze_audio(path: Path, detect_bpm: bool = True) -> dict:
    """Estrae tonalita', tempo e accordi da un file gia' strumentale."""
    import librosa

    audio, sr = _load_mono(path)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr, n_fft=4096, hop_length=1024)
    tonic, mode = _detect_key(chroma)
    bpm = 120.0
    groove = []
    if detect_bpm and len(audio) >= sr * 5:
        onset = librosa.onset.onset_strength(y=audio, sr=sr)
        tempo = librosa.feature.tempo(onset_envelope=onset, sr=sr, aggregate=np.median)
        if len(tempo) and np.isfinite(tempo[0]):
            bpm = float(np.clip(tempo[0], 60, 200))
        frame_per_slot = max(1, round((30.0 / bpm) * sr / 512))
        frame_per_bar = frame_per_slot * 8
        for slot in range(8):
            values = [
                float(np.mean(onset[start + slot * frame_per_slot:
                                    min(start + (slot + 1) * frame_per_slot, len(onset))]))
                for start in range(0, len(onset), frame_per_bar)
                if start + slot * frame_per_slot < len(onset)
            ]
            groove.append(float(np.mean(values)) if values else 0.0)
        maximum = max(groove, default=0.0)
        if maximum > 0:
            groove = [round(value / maximum, 4) for value in groove]

    chord_templates = []
    for quality, intervals in (("major", (0, 4, 7)), ("minor", (0, 3, 7))):
        for root in range(12):
            template = np.zeros(12)
            template[(root + np.array(intervals)) % 12] = 1
            chord_templates.append((root, quality, template / np.linalg.norm(template)))
    beats_per_bar = 4
    bar_frames = max(1, round(60.0 / bpm * beats_per_bar * sr / 1024))
    chords = []
    for start in range(0, chroma.shape[1], bar_frames):
        profile = chroma[:, start:min(start + bar_frames, chroma.shape[1])].mean(axis=1)
        if not profile.any():
            continue
        root, quality, _ = max(
            chord_templates,
            key=lambda item: float(np.dot(profile, item[2]) / (np.linalg.norm(profile) + 1e-9)),
        )
        degree = (root - tonic) % 12
        chords.append({"degree": degree, "quality": quality})
    return {
        "tonic": tonic,
        "mode": mode,
        "bpm": bpm,
        "groove": groove,
        "chords": chords[:16],
        "duration": min(len(audio) / sr, 300.0),
    }


def choose_music_style(style: str, description: str, bpm: float, seed: int) -> str:
    if style != "auto":
        return style
    text = (description or "").casefold()
    keywords = (
        (("phonk", "cowbell", "brasil"), "brazilian_phonk"),
        (("drift",), "drift_phonk"),
        (("heavy bass", "bass music"), "heavy_bass"),
        (("drill",), "drill"),
        (("trap", "808"), "trap"),
        (("afro", "afrobeats"), "afrobeats"),
        (("latin", "reggaeton"), "latin"),
        (("cinematic", "film", "orchestral"), "cinematic"),
        (("ambient", "atmosphere"), "ambient"),
        (("rock", "guitar"), "rock"),
        (("jazz",), "jazz"),
        (("house", "club"), "house"),
        (("techno",), "techno"),
        (("edm", "electronic"), "edm"),
        (("synthwave", "retro"), "synthwave"),
        (("indie",), "indie"),
        (("orchestral", "orchestra"), "orchestral"),
        (("acoustic",), "acoustic"),
        (("lo-fi", "lofi"), "lofi"),
        (("pop",), "pop"),
        (("r&b", "rnb"), "rnb"),
    )
    for terms, selected in keywords:
        if any(term in text for term in terms):
            return selected
    candidates = (
        ("lofi", "ambient", "acoustic") if bpm < 85
        else ("trap", "drill", "heavy_bass", "drift_phonk") if bpm >= 145
        else ("pop", "hip_hop", "rnb", "afrobeats", "house", "cinematic")
    )
    return candidates[np.random.default_rng(seed).integers(0, len(candidates))]


def build_music_prompt(*, style: str, preset: str, description: str, bpm: float,
                       key: str, has_vocal: bool, has_reference: bool, seed: int) -> tuple[str, str]:
    selected = choose_music_style(style, description, bpm, seed)
    parts = [
        "Create a complete, high-quality instrumental backing track.",
        _STYLE_PROMPTS[selected],
        "Professional studio production, detailed layered instruments, natural dynamics, clear low-end and stereo depth.",
        "Develop a varied arrangement with an intro, changing sections, melodic variations, fills, transitions and a resolved ending; do not repeat one short loop.",
        "Instrumental only: no singing, no voice, no spoken words and no vocal samples.",
        f"Target tempo approximately {round(bpm)} BPM.",
        f"Target key {key}.",
    ]
    if preset != "none":
        parts.insert(2, _PRESET_PROMPTS.get(preset, _PRESET_PROMPTS["balanced"]))
    if description.strip():
        parts.append(f"Additional direction: {description.strip()[:400]}")
    if has_vocal:
        parts.append("Use the supplied vocal only as a guide for its melodic contour and emotional phrasing; create instrumental accompaniment and do not reproduce the voice.")
    if has_reference:
        parts.append("Use the supplied audio reference only for instrumental arrangement, groove and harmonic character; create a fresh instrumental composition without copying vocals.")
    return ", ".join(parts), selected


def _get_ace_step_pipeline(checkpoint_dir: Path):
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            import torch
            from acestep.pipeline_ace_step import ACEStepPipeline

            use_cuda = torch.cuda.is_available()
            _PIPELINE = ACEStepPipeline(
                checkpoint_dir=str(checkpoint_dir),
                device_id=0,
                dtype="bfloat16" if use_cuda and torch.cuda.is_bf16_supported() else "float32",
                cpu_offload=use_cuda,
                overlapped_decode=True,
            )
    return _PIPELINE


def unload_ace_step_pipeline() -> None:
    """Release ACE-Step weights before another music engine uses the GPU."""
    global _PIPELINE
    with _PIPELINE_LOCK:
        pipeline = _PIPELINE
        _PIPELINE = None
    if pipeline is not None:
        del pipeline
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_ace_step_with_progress(pipeline, arguments: dict, report, cancel_event) -> None:
    ace_step_module = importlib.import_module("acestep.pipeline_ace_step")
    with _ACE_STEP_PROGRESS_LOCK:
        original_tqdm = ace_step_module.tqdm

        def progress_tqdm(iterable, *args, **kwargs):
            total = kwargs.get("total")
            if total is None:
                try:
                    total = len(iterable)
                except TypeError:
                    return original_tqdm(iterable, *args, **kwargs)
            if not isinstance(total, int) or total <= 1:
                return original_tqdm(iterable, *args, **kwargs)

            def tracked():
                progress = original_tqdm(iterable, *args, total=total, **{
                    key: value for key, value in kwargs.items() if key != "total"
                })
                for step, item in enumerate(progress, 1):
                    if cancel_event.is_set():
                        raise InterruptedError("Generazione annullata.")
                    yield item
                    if cancel_event.is_set():
                        raise InterruptedError("Generazione annullata.")
                    report(
                        1,
                        0.08 + 0.84 * step / total,
                        f"Generazione AI della base musicale con ACE-Step · passaggio {step}/{total}",
                    )

            return tracked()

        ace_step_module.tqdm = progress_tqdm
        try:
            pipeline(**arguments)
        finally:
            ace_step_module.tqdm = original_tqdm


def _normalized(audio: np.ndarray, level: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0
    return (audio * (level / max(rms, 1e-6))).astype(np.float32, copy=False)


def _fit_audio(audio: np.ndarray, target_samples: int, repeat: bool = False) -> np.ndarray:
    if len(audio) >= target_samples:
        return audio[:target_samples]
    if repeat and len(audio):
        return np.tile(audio, int(np.ceil(target_samples / len(audio))))[:target_samples]
    return np.pad(audio, (0, target_samples - len(audio)))


def _write_conditioning_audio(path: Path, vocal_path: Path | None, instrumental_path: Path | None,
                              duration: float, similarity: int) -> None:
    import librosa

    sample_rate = 48000
    target_samples = int(duration * sample_rate)
    parts = []
    for source, level, repeat in (
        (instrumental_path, 0.72 + 0.22 * similarity / 100, True),
        (vocal_path, 0.38, False),
    ):
        if source is None:
            continue
        audio, _ = librosa.load(str(source), sr=sample_rate, mono=True, duration=duration)
        if audio.size < sample_rate:
            raise ValueError("La voce o la reference deve durare almeno un secondo.")
        fitted = _fit_audio(audio, target_samples, repeat)
        parts.append(_normalized(fitted, 0.12) * level)
    if not parts:
        raise ValueError("Non ci sono tracce per preparare l'audio di riferimento.")
    condition = np.sum(parts, axis=0)
    peak = float(np.max(np.abs(condition)))
    if peak > 0.9:
        condition *= 0.9 / peak
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), condition, sample_rate, subtype="PCM_16")


def _mix_original_vocal(vocal_path: Path, instrumental_path: Path, output_path: Path) -> float:
    import librosa

    vocal, vocal_rate = librosa.load(str(vocal_path), sr=None, mono=False)
    vocal = np.asarray(vocal, dtype=np.float32)
    if vocal.ndim == 1:
        vocal = vocal[:, np.newaxis]
    else:
        vocal = vocal.T
    instrumental, instrumental_rate = sf.read(
        str(instrumental_path), dtype="float32", always_2d=True
    )
    if instrumental_rate != vocal_rate:
        instrumental = librosa.resample(
            instrumental.T, orig_sr=instrumental_rate, target_sr=vocal_rate, axis=-1
        ).T

    if instrumental.shape[1] == 1 and vocal.shape[1] > 1:
        instrumental = np.repeat(instrumental, vocal.shape[1], axis=1)
    elif vocal.shape[1] == 1 and instrumental.shape[1] > 1:
        instrumental = instrumental.mean(axis=1, keepdims=True)
    elif instrumental.shape[1] != vocal.shape[1]:
        raise RuntimeError("Non riesco ad abbinare i canali della voce e della base.")

    length = max(len(vocal), len(instrumental))
    vocal = np.pad(vocal, ((0, length - len(vocal)), (0, 0)))
    instrumental = np.pad(instrumental, ((0, length - len(instrumental)), (0, 0)))
    if not np.all(np.isfinite(vocal)) or not np.all(np.isfinite(instrumental)):
        raise RuntimeError("La voce o la base contiene campioni audio non validi.")
    if not np.any(np.abs(instrumental) > 1e-7):
        raise RuntimeError("La base generata non contiene audio strumentale.")

    vocal_rms = float(np.sqrt(np.mean(np.square(vocal, dtype=np.float64))))
    instrumental_rms = float(np.sqrt(np.mean(np.square(instrumental, dtype=np.float64))))
    target_instrumental_rms = max(vocal_rms * 0.35, 0.03)
    gain = min(0.25, target_instrumental_rms / instrumental_rms)
    mixed = vocal + instrumental * gain
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mixed, vocal_rate, subtype="FLOAT")
    return length / vocal_rate


def _fit_instrumental(path: Path, duration: float) -> None:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    target_samples = int(round(float(duration) * sample_rate))
    if target_samples <= 0 or not len(audio):
        raise RuntimeError("YuE2 non ha prodotto una base strumentale valida.")
    if len(audio) >= target_samples:
        fitted = audio[:target_samples]
    else:
        overlap = min(int(sample_rate * 1.5), len(audio) // 4)
        fitted = audio
        while len(fitted) < target_samples:
            if overlap:
                fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]
                fitted = np.concatenate((
                    fitted[:-overlap],
                    fitted[-overlap:] * (1.0 - fade) + audio[:overlap] * fade,
                    audio[overlap:],
                ))
            else:
                fitted = np.concatenate((fitted, audio))
        fitted = fitted[:target_samples]
    sf.write(str(path), fitted, sample_rate, subtype="PCM_16")


def generate_yue2(*, job_id: str, vocal_path: Path | None, reference_path: Path | None,
                  options: dict, output_dir: Path, studio, report, cancel_event) -> dict:
    """Use YuE2 for the arrangement, separate generated vocals, then preserve the source vocal."""
    if options["style"] not in MUSIC_STYLES:
        raise ValueError("Stile musicale non valido.")
    if options["preset"] not in MUSIC_PRESETS:
        raise ValueError("Preset musicale non valido.")
    if not 15 <= float(options["duration"]) <= 240:
        raise ValueError("La durata deve essere compresa tra 15 e 240 secondi.")

    duration = float(options["duration"])
    vocal_analysis = None
    reference_analysis = None
    job_dir = Path(output_dir).parent / "music" / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source_path = job_dir / "yue2-song.flac"
    output_path = Path(output_dir) / f"{job_id}_final.wav"
    succeeded = False
    try:
        if vocal_path:
            report(0, 0.04, "Analisi della voce originale per tonalita' e durata")
            vocal_analysis = analyze_audio(Path(vocal_path), detect_bpm=False)
            if options["match_vocal_duration"]:
                duration = min(float(vocal_analysis["duration"]), 240.0)
                if duration < 15:
                    raise ValueError("La voce deve durare almeno 15 secondi.")

        if reference_path:
            report(0, 0.08, "Separazione e analisi della reference")
            from pipeline.separate import separate_track

            stems = separate_track(
                Path(reference_path),
                f"{job_id}-reference",
                model="htdemucs",
                device="cpu",
                progress_cb=lambda fraction: report(
                    0, 0.08 + 0.3 * float(fraction), "Separazione e analisi della reference"
                ),
            )
            reference_analysis = analyze_audio(Path(stems["instrumental"]))

        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")

        key = options["key"]
        if key == "auto":
            analysis = vocal_analysis or reference_analysis
            key = (
                f"{NOTE_NAMES[analysis['tonic']]} {analysis['mode']}"
                if analysis else "C minor"
            )
        bpm = float(options["bpm"])
        if options["follow_reference_tempo"] and reference_analysis:
            weight = int(options["similarity"]) / 100
            bpm = bpm * (1 - weight) + float(reference_analysis["bpm"]) * weight

        style = _STYLE_PROMPTS.get(
            options["style"], f"{MUSIC_STYLES[options['style']]} instrumental arrangement"
        )
        preset = _PRESET_PROMPTS.get(options["preset"], "")
        description = options.get("description", "").strip()
        reference_hint = ""
        if reference_analysis and int(options["similarity"]) > 0:
            reference_hint = (
                f" Use a similar musical feel, chord movement and rhythm, without copying "
                f"the recording; approximate {reference_analysis['bpm']:.0f} BPM."
            )
        style_prompt = (
            f"Instrumental backing track only; no lyrics, singing, humming, or vocal sounds. "
            f"{style}. {preset}. {description}. Target approximately {duration:.0f} seconds, "
            f"{bpm:.0f} BPM, key {key}. Keep the arrangement cohesive and support a lead singer."
            f"{reference_hint}"
        )
        lyrics = "[Verse]\n\n\n[Chorus]\n\n\n[Bridge]\n\n\n[Outro]\n\n\n"
        report(1, 0.12, "Generazione della base con YuE2 Groove")
        studio.generate(
            style=style_prompt,
            lyrics=lyrics,
            seed=int(options.get("seed") or 1),
            job_id=job_id,
            output_path=source_path,
            cancel_event=cancel_event,
        )
        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")
        if not source_path.is_file() or source_path.stat().st_size < 44:
            raise RuntimeError("YuE2 non ha prodotto un file audio valido.")

        report(1, 0.68, "Rimozione delle voci eventualmente generate da YuE2")
        from pipeline.separate import separate_track

        stems = separate_track(
            source_path,
            f"{job_id}-yue2-vocals",
            progress_cb=lambda fraction: report(
                1, 0.68 + 0.25 * float(fraction),
                "Rimozione delle voci eventualmente generate da YuE2",
            ),
            cancel_event=cancel_event,
            model="htdemucs",
            device="cpu",
            use_cache=False,
        )
        instrumental_path = Path(stems["instrumental"])
        _fit_instrumental(instrumental_path, duration)
        if vocal_path:
            report(1, 0.95, "Mix della registrazione vocale originale, senza trasformazioni")
            duration = _mix_original_vocal(
                Path(vocal_path), instrumental_path, output_path
            )
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(instrumental_path, output_path)
        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")

        report(2, 1.0, "Base musicale completata con YuE2")
        succeeded = True
        return {
            "download_url": f"/download/{job_id}",
            "output_ext": "wav",
            "duration": round(duration, 1),
            "music_generation": True,
            "music_result": {
                "engine": "YuE2 Groove",
                "style": MUSIC_STYLES[options["style"]],
                "preset": MUSIC_PRESETS[options["preset"]],
                "bpm": round(bpm, 1),
                "key": key,
                "duration": round(duration, 1),
                "similarity": int(options["similarity"]) if reference_path else 0,
                "reference_used": bool(reference_path),
                "vocal_separation": True,
            },
        }
    finally:
        if not succeeded:
            output_path.unlink(missing_ok=True)
        source_path.unlink(missing_ok=True)
        for path in (vocal_path, reference_path):
            if path:
                Path(path).unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass


SONG_PLAN_MODES = ("full", "melody", "off")
SONG_PHASE_KEYS = (
    "temperature", "top_p", "top_k", "repetition_penalty",
    "penalty_window", "min_tokens", "max_tokens",
)


def _clean_phase(values: dict | None) -> dict:
    """Solo i sette parametri di campionamento noti, senza valori vuoti."""
    values = values or {}
    return {key: values[key] for key in SONG_PHASE_KEYS if values.get(key) is not None}


def generate_yue2_song(*, job_id: str, options: dict, output_dir: Path, studio, report,
                       cancel_event) -> dict:
    """Canzone completa con YuE2 Groove: stile, testo e parametri scelti dall'interfaccia.

    A differenza della base strumentale la voce generata fa parte del risultato, quindi non
    c'e' nessuna separazione: il file prodotto da YuE2 e' quello che arriva in Coda.
    """
    style = (options.get("style") or "").strip()
    lyrics = (options.get("lyrics") or "").strip()
    if not style or not lyrics:
        raise ValueError("Servono sia lo stile sia il testo della canzone.")
    cot = options.get("cot") or "full"
    if cot not in SONG_PLAN_MODES:
        raise ValueError("Modalita' di piano non valida.")
    abc = (options.get("abc") or "").strip()
    if abc and cot == "off":
        raise ValueError("Uno spartito ABC richiede il piano 'full' o 'melody'.")
    seed = int(options.get("seed") or 1)

    params = {
        "cot": cot,
        "cfg_scale": float(options.get("cfg_scale") or 0),
        "abc": abc,
        "abc_sampling": _clean_phase(options.get("abc_sampling")),
        "semantic_sampling": _clean_phase(options.get("semantic_sampling")),
    }
    job_dir = Path(output_dir).parent / "music" / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source_path = job_dir / "yue2-song.flac"
    output_path = Path(output_dir) / f"{job_id}_final.flac"
    succeeded = False

    def on_progress(fraction: float, desc: str) -> None:
        label = f"YuE2 Groove · {desc}" if desc else "Generazione della canzone con YuE2 Groove"
        report(1, max(0.0, min(1.0, fraction)), label)

    try:
        report(0, 0.1, "Avvio di YuE2 Groove")
        studio.generate(
            style=style,
            lyrics=lyrics,
            seed=seed,
            job_id=job_id,
            output_path=source_path,
            cancel_event=cancel_event,
            params=params,
            progress_cb=on_progress,
        )
        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")
        if not source_path.is_file() or source_path.stat().st_size < 44:
            raise RuntimeError("YuE2 non ha prodotto un file audio valido.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, output_path)
        try:
            duration = float(sf.info(str(output_path)).duration)
        except Exception:
            duration = 0.0
        report(2, 1.0, "Canzone completata con YuE2")
        succeeded = True
        return {
            "download_url": f"/download/{job_id}",
            "output_ext": "flac",
            "duration": round(duration, 1),
            "music_generation": True,
            "music_song": True,
            "music_result": {
                "engine": "YuE2 Groove",
                "plan": cot,
                "seed": seed,
                "cfg_scale": params["cfg_scale"],
                "score_used": bool(abc),
                "duration": round(duration, 1),
            },
        }
    finally:
        if not succeeded:
            output_path.unlink(missing_ok=True)
        source_path.unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass


def generate_ace_step(*, job_id: str, vocal_path: Path | None, reference_path: Path | None,
                      options: dict, checkpoint_dir: Path, output_dir: Path, report, cancel_event) -> dict:
    """Generate one instrumental track; model and separator errors are returned to the queue."""
    if not 15 <= float(options["duration"]) <= 240:
        raise ValueError("La durata deve essere compresa tra 15 e 240 secondi.")
    if options["style"] not in MUSIC_STYLES:
        raise ValueError("Stile musicale non valido.")
    if options["preset"] not in MUSIC_PRESETS:
        raise ValueError("Preset musicale non valido.")
    if not is_music_model_complete(checkpoint_dir):
        raise RuntimeError(
            "Il modello ACE-Step non e' installato o il download e' incompleto. "
            "Vai a Scarica > Componenti e avvia di nuovo il download."
        )

    duration = float(options["duration"])
    vocal_analysis = None
    reference_analysis = None
    instrumental_path = None
    job_dir = Path(output_dir).parent / "music" / "jobs" / job_id
    condition_path = job_dir / "conditioning.wav"
    output_path = Path(output_dir) / f"{job_id}_final.wav"
    succeeded = False
    output_duration = duration
    try:
        if vocal_path:
            report(0, 0.05, "Analisi della tonalita' della voce")
            vocal_analysis = analyze_audio(Path(vocal_path), detect_bpm=False)
            if options["match_vocal_duration"]:
                duration = min(float(vocal_analysis["duration"]), 240.0)
                if duration < 15:
                    raise ValueError("La voce deve durare almeno 15 secondi per adattare la base.")

        if reference_path:
            report(0, 0.1, "Separazione della sola base strumentale dalla reference")
            from pipeline.separate import separate_track

            stems = separate_track(
                Path(reference_path),
                job_id,
                progress_cb=lambda fraction: report(
                    0, 0.1 + 0.65 * float(fraction), "Separazione della sola base strumentale dalla reference"
                ),
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                raise InterruptedError("Generazione annullata.")
            instrumental_path = Path(stems["instrumental"])
            report(0, 0.8, "Analisi della base reference senza voci")
            reference_analysis = analyze_audio(instrumental_path)

        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")
        bpm = float(options["bpm"])
        if options["follow_reference_tempo"] and reference_analysis:
            similarity = int(options["similarity"])
            bpm = bpm * (1 - similarity / 100) + float(reference_analysis["bpm"]) * (similarity / 100)

        key = options["key"]
        if key == "auto":
            analysis = vocal_analysis or reference_analysis
            key = f"{NOTE_NAMES[analysis['tonic']]} {analysis['mode']}" if analysis else "C minor"
        seed = int(options.get("seed") or np.random.default_rng().integers(1, 2**31 - 1))
        prompt, selected_style = build_music_prompt(
            style=options["style"],
            preset=options["preset"],
            description=options.get("description", ""),
            bpm=bpm,
            key=key,
            has_vocal=bool(vocal_path),
            has_reference=bool(reference_path),
            seed=seed,
        )

        use_reference = instrumental_path if int(options["similarity"]) > 0 else None
        use_vocal = Path(vocal_path) if vocal_path else None
        if use_reference or use_vocal:
            _write_conditioning_audio(
                condition_path, use_vocal, use_reference, duration, int(options["similarity"])
            )
        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")

        report(1, 0.02, "Caricamento del modello musicale ACE-Step")
        pipeline = _get_ace_step_pipeline(Path(checkpoint_dir))
        report(1, 0.08, "Generazione AI della base musicale con ACE-Step")
        _run_ace_step_with_progress(pipeline, {
            "format": "wav",
            "audio_duration": duration,
            "prompt": prompt,
            "lyrics": "",
            "infer_step": 60,
            "guidance_scale": 12.0,
            "manual_seeds": [seed],
            "audio2audio_enable": condition_path.is_file(),
            "ref_audio_strength": (
                0.2 + 0.7 * int(options["similarity"]) / 100
                if use_reference else 0.48
            ),
            "ref_audio_input": str(condition_path) if condition_path.is_file() else None,
            "save_path": str(output_path),
        }, report, cancel_event)
        if cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")
        if not output_path.is_file() or output_path.stat().st_size < 44:
            raise RuntimeError("ACE-Step non ha prodotto un file audio valido.")
        if vocal_path:
            report(1, 0.93, "Rimozione delle eventuali voci generate dalla base")
            from pipeline.separate import separate_track

            stems = separate_track(
                output_path,
                f"{job_id}-ai-vocal",
                progress_cb=lambda fraction: report(
                    1, 0.93 + 0.04 * float(fraction), "Rimozione delle eventuali voci generate dalla base"
                ),
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                raise InterruptedError("Generazione annullata.")
            report(1, 0.98, "Mix della voce originale, senza modificarla, con la base su misura")
            output_duration = _mix_original_vocal(
                Path(vocal_path), Path(stems["instrumental"]), output_path
            )
        report(2, 1.0, "Base musicale completata")
        succeeded = True
        return {
            "download_url": f"/download/{job_id}",
            "output_ext": "wav",
            "duration": round(output_duration, 1),
            "music_generation": True,
            "music_result": {
                "style": MUSIC_STYLES[selected_style],
                "preset": MUSIC_PRESETS[options["preset"]],
                "bpm": round(bpm, 1),
                "key": key,
                "duration": round(output_duration, 1),
                "similarity": int(options["similarity"]) if reference_path else 0,
                "reference_used": bool(reference_path),
            },
        }
    finally:
        if not succeeded:
            output_path.unlink(missing_ok=True)
        condition_path.unlink(missing_ok=True)
        for path in (vocal_path, reference_path):
            if path:
                Path(path).unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass


def _add_sample(mix: np.ndarray, sample: np.ndarray, start: int, gain: float, pan: float = 0.0) -> None:
    end = min(len(mix), start + len(sample))
    if start >= end:
        return
    sample = sample[:end - start] * gain
    left = math.sqrt((1.0 - pan) * 0.5)
    right = math.sqrt((1.0 + pan) * 0.5)
    mix[start:end, 0] += sample * left
    mix[start:end, 1] += sample * right


def _drum(kind: str, length: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    if kind == "kick":
        frequency = 48 + 110 * np.exp(-t * 28)
        phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE
        sound = np.sin(phase) * np.exp(-t * 17)
        return (np.tanh(sound * 2.6) * 0.85).astype(np.float32)
    noise = rng.standard_normal(length).astype(np.float32)
    if kind == "snare":
        noise[1:] -= noise[:-1] * 0.76
        tone = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30)
        return (noise * np.exp(-t * 22) * 0.55 + tone * 0.35).astype(np.float32)
    noise[1:] -= noise[:-1] * 0.92
    return (noise * np.exp(-t * 85) * 0.34).astype(np.float32)


def _add_note(mix: np.ndarray, start: int, duration: float, midi: int, gain: float,
              waveform: str = "bass", pan: float = 0.0) -> None:
    n = min(int(duration * SAMPLE_RATE), len(mix) - start)
    if n <= 0:
        return
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    frequency = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    phase = 2 * np.pi * frequency * t
    if waveform == "pad":
        signal = (np.sin(phase) + 0.32 * np.sin(phase * 2) + 0.16 * np.sin(phase * 3)) / 1.48
        attack = min(1.0, duration * 5)
        envelope = np.minimum(t / max(0.01, attack), 1.0) * np.exp(-t / max(duration * 1.4, 0.1))
    elif waveform == "cowbell":
        signal = np.sin(phase) + 0.7 * np.sin(phase * 2.4) + 0.25 * np.sin(phase * 3.8)
        signal = np.tanh(signal * 1.4)
        envelope = np.exp(-t * 11.0)
    else:
        signal = np.sin(phase) + 0.24 * np.sin(phase * 2) + 0.12 * np.sin(phase * 3)
        signal = np.tanh(signal * 1.6)
        envelope = np.exp(-t * (4.5 if waveform == "bass" else 7.0))
    _add_sample(mix, (signal * envelope).astype(np.float32), start, gain, pan)


def render_base(output_path: Path, *, bpm: float, key: str, style: str, duration: float,
                similarity: int = 0, reference: dict | None = None,
                follow_reference_tempo: bool = True, seed: int | None = None,
                cancel_event=None, progress_cb=None) -> dict:
    if style not in STYLES:
        raise ValueError("Stile musicale non valido.")
    if not 60 <= bpm <= 200:
        raise ValueError("Il BPM deve essere compreso tra 60 e 200.")
    if not 15 <= duration <= 300:
        raise ValueError("La durata deve essere compresa tra 15 e 300 secondi.")
    if not 0 <= similarity <= 100:
        raise ValueError("La somiglianza deve essere compresa tra 0 e 100.")

    target_key = _parse_key(key)
    if target_key is None:
        target_key = (0, "minor")
    tonic, mode = target_key
    similarity_ratio = similarity / 100.0
    if reference:
        if follow_reference_tempo:
            bpm = bpm * (1 - similarity_ratio) + float(reference["bpm"]) * similarity_ratio
        source_chords = reference.get("chords") or []
    else:
        source_chords = []
    bpm = float(np.clip(bpm, 60, 200))

    default_progressions = {
        "major": ((0, "major"), (7, "major"), (9, "minor"), (5, "major")),
        "minor": ((0, "minor"), (8, "major"), (3, "major"), (10, "major")),
    }
    progression = [((tonic + degree) % 12, quality) for degree, quality in default_progressions[mode]]
    if source_chords and similarity > 0:
        for i, chord in enumerate(source_chords[:4]):
            if i < 4 and (seed is None or (i * 37 + seed) % 100 < similarity):
                root = (tonic + int(chord["degree"])) % 12
                progression[i] = (root, chord["quality"])
    if progress_cb:
        progress_cb(0.0, "Composizione della base")

    rng = np.random.default_rng(seed)
    sample_count = int(round(duration * SAMPLE_RATE))
    mix = np.zeros((sample_count, 2), dtype=np.float32)
    beat = 60.0 / bpm
    bar = beat * 4
    hats_per_beat = 4 if style in ("trap", "brazilian_phonk", "heavy_bass") else 2
    kick_patterns = {
        "brazilian_phonk": (0.0, 2.0, 3.5),
        "heavy_bass": (0.0, 2.0),
        "drift_phonk": (0.0, 2.0, 2.75),
        "trap": (0.0, 1.5, 2.75),
        "lofi": (0.0, 2.5),
        "house": (0.0, 1.0, 2.0, 3.0),
    }
    kick_samples = _drum("kick", int(0.28 * SAMPLE_RATE), rng)
    snare_samples = _drum("snare", int(0.20 * SAMPLE_RATE), rng)
    hat_samples = _drum("hat", int(0.055 * SAMPLE_RATE), rng)
    total_bars = math.ceil(duration / bar)
    reference_kicks = []
    if reference and reference.get("groove"):
        groove_profile = np.asarray(reference["groove"], dtype=np.float32)
        if groove_profile.size == 8 and float(np.max(groove_profile)) > 0:
            reference_kicks = sorted((int(slot) / 2 for slot in np.argsort(groove_profile)[-3:]))
    for bar_index in range(total_bars):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Generazione annullata.")
        start_time = bar_index * bar
        chord_root, quality = progression[bar_index % len(progression)]
        intervals = (0, 4, 7) if quality == "major" else (0, 3, 7)
        chord_start = int(start_time * SAMPLE_RATE)
        pad_gain = 0.12 if style == "lofi" else 0.08
        for i, interval in enumerate(intervals):
            _add_note(mix, chord_start, min(bar * 0.94, duration - start_time),
                      48 + chord_root + interval, pad_gain, "pad", pan=(-0.22 if i == 0 else 0.22))

        if reference_kicks and similarity > 0:
            kick_positions = [
                position for position in kick_patterns[style]
                if rng.random() * 100 >= similarity
            ]
            kick_positions.extend(
                position for position in reference_kicks
                if rng.random() * 100 < similarity and position not in kick_positions
            )
        else:
            kick_positions = list(kick_patterns[style])
        for position in kick_positions:
            kick_time = start_time + position * beat
            kick_start = int(kick_time * SAMPLE_RATE)
            _add_sample(mix, kick_samples, kick_start, 0.80 if style == "heavy_bass" else 0.70)
            bass_note = chord_root + (7 if position >= 2.0 else 0)
            bass_gain = 0.45 if style in ("heavy_bass", "brazilian_phonk") else 0.32
            _add_note(mix, kick_start, beat * 0.78, 36 + bass_note, bass_gain, "bass")

        for beat_index in range(4):
            beat_time = start_time + beat_index * beat
            beat_start = int(beat_time * SAMPLE_RATE)
            if (style == "house" and beat_index in (1, 3)) or (style != "house" and beat_index in (1, 3)):
                _add_sample(mix, snare_samples, beat_start, 0.30 if style == "lofi" else 0.43, 0.08)

            for subdivision in range(hats_per_beat):
                hat_time = beat_time + beat * subdivision / hats_per_beat
                hat_start = int(hat_time * SAMPLE_RATE)
                pan = float(rng.uniform(-0.55, 0.55))
                gain = 0.10 if style == "lofi" else 0.16
                _add_sample(mix, hat_samples, hat_start, gain, pan)

        if style in ("brazilian_phonk", "drift_phonk"):
            for step, position in enumerate((0.5, 1.5, 2.5, 3.5)):
                note = 72 + chord_root + (3 if step == 1 else 7 if step == 3 else 0)
                _add_note(mix, int((start_time + position * beat) * SAMPLE_RATE),
                          min(0.18, beat * 0.35), note, 0.16, "cowbell",
                          pan=-0.1 if step % 2 else 0.1)

        if progress_cb and (bar_index % 4 == 0 or bar_index + 1 == total_bars):
            progress_cb(0.1 + 0.85 * (bar_index + 1) / total_bars, "Composizione della base")

    fade = min(int(0.08 * SAMPLE_RATE), sample_count // 2)
    if fade:
        mix[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.94:
        mix *= 0.94 / peak
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mix, SAMPLE_RATE, subtype="PCM_16")
    if progress_cb:
        progress_cb(1.0, "Base pronta")
    return {
        "bpm": round(bpm, 1),
        "key": f"{NOTE_NAMES[tonic]} {'major' if mode == 'major' else 'minor'}",
        "style": STYLES[style],
        "duration": round(duration, 1),
        "similarity": similarity if reference else 0,
        "reference_used": bool(reference),
        "groove_used": bool(reference and reference.get("groove")),
    }


class MusicGenerationManager:
    def __init__(self, storage_dir: Path, output_dir: Path):
        self.storage_dir = Path(storage_dir)
        self.output_dir = Path(output_dir)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._active: str | None = None

    def create(self, *, vocal_path: Path | None, reference_path: Path | None, options: dict) -> dict:
        with self._lock:
            if self._active:
                raise RuntimeError("Un'altra base musicale e' gia' in generazione.")
            job_id = uuid.uuid4().hex[:8]
            job_dir = self.storage_dir / "music" / "jobs" / job_id
            result_path = self.output_dir / f"base_{job_id}.wav"
            job = {
                "id": job_id, "status": "running", "progress": 0.01, "stage": "Preparazione",
                "result": None, "error": None, "cancel_event": threading.Event(),
                "vocal_path": vocal_path, "reference_path": reference_path,
                "job_dir": job_dir, "result_path": result_path, "options": dict(options),
            }
            self._jobs[job_id] = job
            self._active = job_id
            threading.Thread(target=self._run, args=(job_id,), daemon=True,
                             name=f"music-generation-{job_id}").start()
            return self._public(job)

    def _update(self, job_id: str, progress: float, stage: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job["progress"] = round(float(np.clip(progress, 0.0, 1.0)), 3)
                job["stage"] = stage

    def _run(self, job_id: str) -> None:
        job = self._jobs[job_id]
        try:
            vocal_key = None
            duration = float(job["options"]["duration"])
            if job["vocal_path"]:
                self._update(job_id, 0.04, "Analisi della tonalita' della voce")
                vocal_analysis = analyze_audio(job["vocal_path"], detect_bpm=False)
                vocal_key = f"{NOTE_NAMES[vocal_analysis['tonic']]} {vocal_analysis['mode']}"
                if job["options"]["match_vocal_duration"]:
                    duration = vocal_analysis["duration"]

            reference = None
            if job["reference_path"]:
                self._update(job_id, 0.12, "Separazione voce dalla reference")
                from pipeline.separate import separate_track

                stems = separate_track(
                    job["reference_path"], job_id,
                    progress_cb=lambda fraction: self._update(
                        job_id, 0.12 + 0.48 * float(fraction), "Separazione voce dalla reference"
                    ),
                    cancel_event=job["cancel_event"],
                )
                if job["cancel_event"].is_set():
                    raise InterruptedError("Generazione annullata.")
                self._update(job_id, 0.62, "Analisi della sola base strumentale")
                reference = analyze_audio(Path(stems["instrumental"]))

            if job["cancel_event"].is_set():
                raise InterruptedError("Generazione annullata.")
            options = job["options"]
            key = vocal_key if options["key"] == "auto" and vocal_key else options["key"]
            if key == "auto":
                key = f"{NOTE_NAMES[reference['tonic']]} {reference['mode']}" if reference else "C minor"
            result = render_base(
                job["result_path"], bpm=options["bpm"], key=key, style=options["style"],
                duration=duration, similarity=options["similarity"], reference=reference,
                follow_reference_tempo=options["follow_reference_tempo"],
                seed=int(job_id, 16), cancel_event=job["cancel_event"],
                progress_cb=lambda fraction, stage: self._update(
                    job_id, 0.62 + 0.38 * float(fraction), stage
                ),
            )
            if job["cancel_event"].is_set():
                raise InterruptedError("Generazione annullata.")
            with self._lock:
                job["status"] = "done"
                job["result"] = result
        except InterruptedError:
            with self._lock:
                job["status"] = "cancelled"
                job["stage"] = "Generazione annullata"
            job["result_path"].unlink(missing_ok=True)
        except Exception as exc:
            with self._lock:
                if job["cancel_event"].is_set():
                    job["status"] = "cancelled"
                    job["stage"] = "Generazione annullata"
                else:
                    job["status"] = "error"
                    job["error"] = str(exc) or type(exc).__name__
                    job["stage"] = "Generazione non riuscita"
            job["result_path"].unlink(missing_ok=True)
        finally:
            for source in (job["vocal_path"], job["reference_path"]):
                if source:
                    Path(source).unlink(missing_ok=True)
            try:
                job["job_dir"].rmdir()
            except OSError:
                pass
            with self._lock:
                if self._active == job_id:
                    self._active = None

    @staticmethod
    def _public(job: dict) -> dict:
        return {
            "id": job["id"], "status": job["status"], "progress": job["progress"],
            "stage": job["stage"], "result": job["result"], "error": job["error"],
            "download_url": f"/music/generate/{job['id']}/download" if job["status"] == "done" else None,
        }

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._public(job) if job else None

    def result_path(self, job_id: str) -> Path | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job["status"] == "done" and job["result_path"].is_file():
                return job["result_path"]
            return None

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] != "running":
                return False
            job["cancel_event"].set()
            return True
