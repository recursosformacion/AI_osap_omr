"""Inferencia neuronal DiffSinger ONNX (CHiAKi v1.8.1 + vocoder NSF-HiFiGAN Apache-2.0).

Sintetiza voces humanas cantando la letra real en español, catalán, latín, italiano e inglés
directamente en CPU usando `onnxruntime` (sin PyTorch ni GPU).

Crédito requerido por los términos de CHiAKi: "Vocal: CHiAKi (DiffSinger)".
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

DS_SR = 44100
DS_HOP = 512
DS_FPS = DS_SR / DS_HOP  # 86.1328125 frames/s
DS_MAX_DEPTH = 0.3

# Desplazamiento de formantes (`gender` = key_shift en semitonos, rango CHiAKi [-12, +5])
# Negativo = timbre más adulto/cálido/grave; positivo = más agudo/infantil
_GENDER_BY_ROLE: dict[str, float] = {
    "soprano": -2.5,
    "contralto": -4.5,
    "alto": -4.5,
    "tenor": -7.5,
    "bajo": -10.5,
    "bass": -10.5,
    "voz": -2.5,
}

_VOWEL_BASES = frozenset({"a", "e", "i", "o", "u", "ee", "oo", "ax", "ih", "uh", "I", "U", "ae", "aa", "ao", "eh", "er", "ey", "iy", "ow", "oy", "uw", "eu", "oe"})
_OPEN_VOWEL_BASES = frozenset({"a", "e", "o", "ee", "oo", "aa", "ao", "eh", "ow"})
_UNVOICED_FRIC_BASES = frozenset({"s", "f", "sh", "ch", "x", "ts", "ss", "h", "th"})
_UNVOICED_STOP_BASES = frozenset({"p", "t", "k"})

# Marcadores frecuentes para autodetección rápida de idioma sobre la letra completa de la partitura
_LANG_HINTS: dict[str, set[str]] = {
    "ca": {"amb", "els", "les", "dels", "pel", "pels", "com", "mes", "aquest", "aquesta", "tots", "totes", "cor", "nit", "cel", "dolc", "joven", "joventut", "vida", "tendre", "tendra", "prec", "sions", "llun", "yeu"},
    "es": {"los", "las", "del", "por", "para", "con", "una", "como", "mas", "pero", "todo", "corazon", "noche", "cielo", "amor", "alma", "siempre", "cantar", "dios", "senor"},
    "la": {"et", "est", "cum", "in", "ad", "ex", "per", "deus", "domine", "dominus", "kyrie", "eleison", "gloria", "sanctus", "agnus", "dei", "amen", "alleluia", "ave", "maria", "pater", "noster", "qui", "quae", "quod"},
    "it": {"che", "chi", "gli", "della", "delle", "degli", "nel", "nella", "con", "per", "cuore", "notte", "cielo", "amore", "sempre", "questo", "questa", "sono", "mio", "mia"},
    "fr": {"les", "des", "une", "dans", "pour", "avec", "tout", "tous", "coeur", "nuit", "ciel", "amour", "toujours", "vous", "nous", "mais", "qui", "que", "est", "aux"},
    "de": {"der", "die", "das", "und", "den", "dem", "ein", "eine", "ich", "nicht", "mit", "auf", "aus", "ist", "sind", "herz", "nacht", "liebe", "mein", "dein", "wie", "schon"},
    "en": {"the", "and", "for", "with", "that", "this", "from", "your", "have", "will", "not", "all", "are", "you", "our", "love", "heart", "night", "light", "sing", "lord", "god"},
}


def _ph_base(ph: str) -> str:
    return ph.split("/", 1)[-1]


def _is_vowel_ph(ph: str) -> bool:
    return _ph_base(ph) in _VOWEL_BASES


def detect_lyrics_language(syllables: list[str]) -> str:
    """Detecta automáticamente el idioma de la letra (`ca`, `es`, `la`, `it`, `fr`, `de`, `en`)."""
    raw_joined = " ".join(s for s in syllables if s).lower()
    if not raw_joined.strip():
        return "es"
    # En MusicXML las palabras vienen partidas en sílabas ("Ky", "ri", "e", "Do", "mi", "ne"):
    # unir también sin espacios para reconocer raíces completas.
    compact = re.sub(r"[\s\-–—]+", "", raw_joined)

    scores: dict[str, float] = dict.fromkeys(_LANG_HINTS, 0.0)
    # Pistas ortográficas fuertes (dígrafos / apóstrofos / caracteres propios)
    if "l·l" in raw_joined or "ny" in compact or "tx" in compact or "ix" in compact:
        scores["ca"] += 4.0
    if "ç" in raw_joined:
        scores["ca"] += 2.5
        scores["fr"] += 1.5
    if "ñ" in raw_joined:
        scores["es"] += 5.0
    if any(tok in raw_joined for tok in ("m'", "l'", "d'", "s'", "n'")):
        scores["ca"] += 2.0
        scores["fr"] += 1.5
        scores["it"] += 1.5
    if any(ch in raw_joined for ch in ("ä", "ö", "ü", "ß")) or "sch" in compact:
        scores["de"] += 4.0
    if "eau" in compact or "aux" in raw_joined or "œ" in raw_joined:
        scores["fr"] += 3.5
    if "th" in compact or "wh" in compact:
        scores["en"] += 3.0
    if any(w in compact for w in ("kyrie", "eleison", "domine", "dominus", "sanctus", "agnus", "alleluia", "gloria", "benedictus", "miserere")):
        scores["la"] += 5.0
    if "ae" in compact or "oe" in compact:
        scores["la"] += 2.0
    if any(w in compact for w in ("joventut", "allunyeu", "dolciren", "aquest", "sempre")):
        scores["ca"] += 3.0

    # Puntuación por palabras / sílabas normalizadas
    tokens = re.findall(r"[a-z]+", _norm_syl(raw_joined).replace("ç", "c").replace("ñ", "n"))
    for tok in tokens:
        for lang, hints in _LANG_HINTS.items():
            if tok in hints:
                scores[lang] += 1.5

    best_lang = max(scores, key=lambda k: scores[k])
    return best_lang if scores[best_lang] >= 1.5 else "es"


def default_chiaki_dir() -> Path:
    env = os.getenv("OSAP_DIFFSINGER_DIR", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models" / "chiaki" / "Chiaki"


def is_diffsinger_available(model_dir: Path | None = None) -> bool:
    base = model_dir or default_chiaki_dir()
    return (
        (base / "files" / "acoustic.onnx").is_file()
        and (base / "dsvocoder" / "chiaki_vocoder_2026.12.1.onnx").is_file()
        and (base / "files" / "phonemes.json").is_file()
        and (base / "embeds" / "chiaki.emb").is_file()
    )


def _norm_syl(text: str) -> str:
    # Conservar ç y ñ antes de quitar tildes y punt volats (l·l -> ll)
    s = text.lower().replace("l·l", "l").replace("l.l", "l").replace("'", "").replace("’", "")
    s = s.replace("ç", "\x01").replace("ñ", "\x02")
    nfkd = unicodedata.normalize("NFKD", s)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return stripped.replace("\x01", "ç").replace("\x02", "ñ")


def syllable_to_phonemes(
    syllable: str,
    lang: str = "es",
    dict_lookup: dict[str, list[str]] | None = None,
) -> list[str]:
    """Convierte una sílaba a fonemas nativos de CHiAKi según el idioma (`ca`, `es`, `la`, `it`, `fr`, `de`, `en`)."""
    clean = re.sub(r"[^a-zçñ]", "", _norm_syl(syllable))
    if not clean:
        return []

    eff_lang = (lang or "es").strip().lower()
    if eff_lang not in ("ca", "es", "la", "it", "fr", "de", "en"):
        eff_lang = "es"

    # Si hay diccionario nativo de CHiAKi (en/fr/de/it/es), consultar primero la sílaba/palabra exacta
    if dict_lookup and clean in dict_lookup:
        return list(dict_lookup[clean])

    # Prefijo de fonemas nativos en phonemes.json
    pref = eff_lang if eff_lang in ("ca", "es", "la") else ("ca" if eff_lang == "it" else "es")
    ll_ph = "ca/ly" if pref == "ca" else ("es/lh" if pref == "es" else f"{pref}/l")
    ny_ph = "ca/ny" if pref == "ca" else ("la/ny" if pref == "la" else "es/nJ")
    soft_g_ph = "ca/dj" if pref == "ca" else ("la/dj" if pref == "la" else "es/x")
    j_ph = "ca/dj" if pref == "ca" else ("la/j" if pref == "la" else "es/x")
    v_ph = f"{pref}/v" if pref in ("ca", "la") else "es/b"
    c_soft_ph = "la/ch" if pref == "la" else f"{pref}/s"

    out: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        two = clean[i : i + 2]
        ch = clean[i]

        # Dígrafos románicos / latín
        if two in ("ch", "tx"):
            out.append("la/k" if (eff_lang == "la" and two == "ch") else f"{pref}/ch")
            i += 2
            continue
        if two == "ll":
            out.append(ll_ph)
            i += 2
            continue
        if two in ("ny", "gn"):
            out.append(ny_ph)
            i += 2
            continue
        if two == "gl" and eff_lang == "it" and i + 2 < n and clean[i + 2] == "i":
            out.append("ca/ly")
            i += 2
            continue
        if two == "rr":
            out.append(f"{pref}/rr")
            i += 2
            continue
        if two == "qu":
            out.append(f"{pref}/k")
            i += 2
            continue
        if two == "gu" and i + 2 < n and clean[i + 2] in "ei":
            out.append(f"{pref}/g")
            i += 2
            continue
        if two == "ix":
            out.append(f"{pref}/sh")
            i += 2
            continue
        if two == "ph" and eff_lang == "la":
            out.append(f"{pref}/f")
            i += 2
            continue
        if two in ("ae", "oe") and eff_lang == "la":
            out.append(f"{pref}/e")
            i += 2
            continue

        # Caracteres simples
        if ch == "h":
            i += 1
            continue
        if ch in "aeiou":
            out.append(f"{pref}/{ch}")
        elif ch == "y":
            out.append(f"{pref}/i" if (i == n - 1 or clean[i + 1] not in "aeiou") else ("ca/i" if pref != "es" else "es/y"))
        elif ch == "ñ":
            out.append(ny_ph)
        elif ch in ("ç", "z", "s"):
            out.append("la/dz" if (eff_lang == "la" and ch == "z") else f"{pref}/s")
        elif ch == "c":
            if i + 1 < n and clean[i + 1] in "ei":
                out.append(c_soft_ph)
            else:
                out.append(f"{pref}/k")
        elif ch == "g":
            if i + 1 < n and clean[i + 1] in "ei":
                out.append(soft_g_ph)
            else:
                out.append(f"{pref}/g")
        elif ch == "j":
            out.append(j_ph)
        elif ch == "x":
            out.append(f"{pref}/sh")
        elif ch == "v":
            out.append(v_ph)
        elif ch == "w":
            out.append(f"{pref}/w")
        elif ch in ("b", "d", "f", "k", "l", "m", "n", "p", "r", "t"):
            out.append(f"{pref}/{ch}")
        i += 1

    if not any(_is_vowel_ph(p) for p in out):
        out.append(f"{pref}/a")
    return out


def syllable_to_es_phonemes(syllable: str) -> list[str]:
    """Compatibilidad: convierte una sílaba a fonemas `es/*` de CHiAKi."""
    return syllable_to_phonemes(syllable, lang="es") or ["es/a"]


class _ChiakiRunner:
    """Sesiones ONNX persistentes en memoria para CHiAKi (acoustic + NSF-HiFiGAN vocoder)."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        opts = ort.SessionOptions()
        cores = os.cpu_count() or 2
        # Usar solo núcleos físicos (cores // 2) para evitar contención HyperThreading en Conv1D
        opts.intra_op_num_threads = max(1, min(4, cores // 2 if cores >= 4 else cores))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.model_dir = model_dir
        self.phonemes: dict[str, int] = json.loads((model_dir / "files" / "phonemes.json").read_text(encoding="utf-8"))
        self.languages: dict[str, int] = json.loads((model_dir / "files" / "languages.json").read_text(encoding="utf-8"))
        self._dicts: dict[str, dict[str, list[str]]] = {}
        self.spk_emb: np.ndarray = np.frombuffer(
            (model_dir / "embeds" / "chiaki.emb").read_bytes(), dtype=np.float32
        ).copy()
        self.acoustic = ort.InferenceSession(
            str(model_dir / "files" / "acoustic.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.vocoder = ort.InferenceSession(
            str(model_dir / "dsvocoder" / "chiaki_vocoder_2026.12.1.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._lock = threading.Lock()

    def _get_dict(self, lang: str) -> dict[str, list[str]] | None:
        if lang not in ("en", "fr", "de"):
            return None
        if lang in self._dicts:
            return self._dicts[lang]
        dpath = self.model_dir / "files" / f"dictionary-{lang}.txt"
        table: dict[str, list[str]] = {}
        if dpath.is_file():
            for line in dpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                word = parts[0].strip().lower()
                phs = [f"{lang}/{p}" for p in parts[1].strip().split() if f"{lang}/{p}" in self.phonemes]
                if word and phs:
                    table[word] = phs
        self._dicts[lang] = table
        return table

    def render_phrase(
        self,
        notes: list[tuple[float, float, float, str]],  # (start_s, dur_s, midi, syllable)
        *,
        gender: float = -2.5,
        steps: int = 5,
        lang: str = "es",
    ) -> tuple[float, np.ndarray]:
        """Sintetiza una frase vocal continua (legato coral) y devuelve `(start_s, waveform_44k)`."""
        if not notes:
            return 0.0, np.zeros(0, dtype=np.float32)

        phrase_start = notes[0][0]
        sp_id = int(self.phonemes["SP"])
        eff_lang = lang if lang in self.languages else "es"
        lang_id = int(self.languages[eff_lang])
        dict_lookup = self._get_dict(eff_lang)
        default_vowel = f"{eff_lang}/a" if f"{eff_lang}/a" in self.phonemes else "es/a"

        # Evitar saltos de octava dentro de la frase: solo transponer la frase entera si su mediana está fuera de rango
        midis = [n[2] for n in notes]
        med_midi = float(np.median(midis))
        phrase_shift = 0.0
        while med_midi + phrase_shift < 44.0:
            phrase_shift += 12.0
        while med_midi + phrase_shift > 82.0:
            phrase_shift -= 12.0

        tokens: list[int] = [sp_id]
        langs: list[int] = [0]
        durs: list[int] = [6]  # breve silencio inicial (~70ms)
        first_midi = float(np.clip(notes[0][2] + phrase_shift, 40.0, 86.0))
        f0_frames: list[np.ndarray] = [np.full(6, _midi_to_hz(first_midi), dtype=np.float32)]
        br_frames: list[np.ndarray] = [np.full(6, -48.0, dtype=np.float32)]
        tn_frames: list[np.ndarray] = [np.full(6, 0.0, dtype=np.float32)]

        cursor_s = phrase_start
        last_midi = first_midi
        last_vowel_ph = default_vowel

        for idx_n, (start_s, dur_s, midi, syl) in enumerate(notes):
            # Legato coral: solo insertar SP (silencio) en pausas reales >= 0.22s.
            gap_s = start_s - cursor_s
            if gap_s >= 0.22:
                gap_f = max(4, round(gap_s * DS_FPS))
                tokens.append(sp_id)
                langs.append(0)
                durs.append(gap_f)
                f0_frames.append(np.full(gap_f, _midi_to_hz(last_midi), dtype=np.float32))
                br_frames.append(np.full(gap_f, -48.0, dtype=np.float32))
                tn_frames.append(np.full(gap_f, 0.0, dtype=np.float32))
                cursor_s += gap_f / DS_FPS
            elif gap_s > 0.0 and idx_n > 0:
                extra_f = round(gap_s * DS_FPS)
                if extra_f > 0:
                    durs[-1] += extra_f
                    f0_frames.append(np.full(extra_f, _midi_to_hz(last_midi), dtype=np.float32))
                    br_frames.append(np.full(extra_f, -36.0, dtype=np.float32))
                    tn_frames.append(np.full(extra_f, 1.8, dtype=np.float32))
                    cursor_s += extra_f / DS_FPS

            note_f = max(5, round(dur_s * DS_FPS))
            eff_midi = float(np.clip(midi + phrase_shift, 40.0, 86.0))

            phs = syllable_to_phonemes(syl, lang=eff_lang, dict_lookup=dict_lookup)
            if not phs:
                # Melisma (nota sin sílaba nueva): prolongar la vocal de la sílaba anterior en vez de cantar "a"
                phs = [last_vowel_ph]

            # Elegir el núcleo vocálico real: en diptongos crecientes (io, ia, ie, ua, ue) sostener la vocal abierta
            vowel_indices = [idx for idx, p in enumerate(phs) if _is_vowel_ph(p)]
            open_indices = [idx for idx in vowel_indices if _ph_base(phs[idx]) in _OPEN_VOWEL_BASES]
            if open_indices:
                main_v = open_indices[0]
            elif vowel_indices:
                main_v = vowel_indices[0]
            else:
                main_v = len(phs) - 1
            last_vowel_ph = phs[main_v]

            # Duración realista por tipo de consonante para que la pronunciación sea nítida
            non_main_durs: list[int] = []
            for p_idx, p_name in enumerate(phs):
                if p_idx == main_v:
                    non_main_durs.append(0)
                    continue
                base = _ph_base(p_name)
                if base in _UNVOICED_FRIC_BASES:
                    non_main_durs.append(7)
                elif base in _UNVOICED_STOP_BASES:
                    non_main_durs.append(5)
                elif base in _VOWEL_BASES:
                    non_main_durs.append(6)  # semivocal de diptongo (ej. 'i' en 'sions')
                else:
                    non_main_durs.append(5)

            sum_non_main = sum(non_main_durs)
            max_cons_budget = max(2, int(note_f * 0.45))
            if sum_non_main > max_cons_budget and sum_non_main > 0:
                scale = max_cons_budget / sum_non_main
                non_main_durs = [max(1, round(d * scale)) if d > 0 else 0 for d in non_main_durs]
                sum_non_main = sum(non_main_durs)
            vowel_f = max(3, note_f - sum_non_main)

            # En notas agudas (>= E5 = MIDI 76) reducir tensión progresivamente para evitar "pitos" (voz de cabeza)
            high_ratio = float(np.clip((eff_midi - 74.0) / 8.0, 0.0, 1.0))
            vow_tension = 2.2 - 1.6 * high_ratio  # 2.2 en registro medio -> 0.6 en agudos
            vow_breath = -36.0 + 5.0 * high_ratio  # -36 dB -> -31 dB suave en cabeza

            allocated = 0
            for p_idx, p_name in enumerate(phs):
                p_id = int(self.phonemes.get(p_name, self.phonemes[default_vowel]))
                pf = vowel_f if p_idx == main_v else non_main_durs[p_idx]
                tokens.append(p_id)
                langs.append(lang_id)
                durs.append(pf)

                base = _ph_base(p_name)
                if base in _VOWEL_BASES:
                    b_val, t_val = vow_breath, vow_tension
                elif base in _UNVOICED_FRIC_BASES:
                    # Fricativas sordas (s, f, sh, ch, x) necesitan aire controlado (-20 dB) para ser inteligibles
                    b_val, t_val = -20.0, 0.0
                elif base in _UNVOICED_STOP_BASES:
                    b_val, t_val = -23.0, 0.2
                else:
                    b_val, t_val = -32.0, max(0.6, vow_tension * 0.75)
                br_frames.append(np.full(pf, b_val, dtype=np.float32))
                tn_frames.append(np.full(pf, t_val, dtype=np.float32))
                allocated += pf

            # Curva F0 suave con vibrato natural coral + portamento breve desde la nota anterior
            t_f = np.arange(allocated, dtype=np.float32) / DS_FPS
            base_hz = _midi_to_hz(eff_midi)
            prev_hz = _midi_to_hz(last_midi)
            vib_env = np.clip((t_f - 0.16) / 0.22, 0.0, 1.0)
            vib = 2.0 ** ((11.0 / 1200.0) * vib_env * np.sin(2.0 * math.pi * 5.2 * t_f))
            f0_seg = (base_hz * vib).astype(np.float32)
            glide = min(3, allocated)
            if glide > 1 and abs(eff_midi - last_midi) <= 12.0:
                f0_seg[:glide] = np.linspace(prev_hz, f0_seg[glide - 1], glide, dtype=np.float32)
            f0_frames.append(f0_seg)

            cursor_s = start_s + allocated / DS_FPS
            last_midi = eff_midi

        # Breve silencio final (~90ms) para cierre limpio de consonante
        tokens.append(sp_id)
        langs.append(0)
        durs.append(8)
        f0_frames.append(np.full(8, _midi_to_hz(last_midi), dtype=np.float32))
        br_frames.append(np.full(8, -48.0, dtype=np.float32))
        tn_frames.append(np.full(8, 0.0, dtype=np.float32))

        n_frames = sum(durs)
        f0 = np.concatenate(f0_frames)[:n_frames].reshape(1, n_frames).astype(np.float32)
        br = np.concatenate(br_frames)[:n_frames].reshape(1, n_frames).astype(np.float32)
        tn = np.concatenate(tn_frames)[:n_frames].reshape(1, n_frames).astype(np.float32)
        spk = np.broadcast_to(self.spk_emb.reshape(1, 1, 384), (1, n_frames, 384)).copy()

        feeds: dict[str, Any] = {
            "tokens": np.array([tokens], dtype=np.int64),
            "languages": np.array([langs], dtype=np.int64),
            "durations": np.array([durs], dtype=np.int64),
            "f0": f0,
            "tension": tn,
            "breathiness": br,
            "gender": np.full((1, n_frames), float(gender), dtype=np.float32),
            "velocity": np.ones((1, n_frames), dtype=np.float32),
            "spk_embed": spk,
            "depth": np.array(DS_MAX_DEPTH, dtype=np.float32),
            "steps": np.array(max(4, int(steps)), dtype=np.int64),
        }

        with self._lock:
            mel = self.acoustic.run(None, feeds)[0]
            wav = self.vocoder.run(None, {"mel": mel, "f0": f0})[0]

        audio = wav.reshape(-1).astype(np.float32)
        # Recortar los 6 frames iniciales de silencio para alinear exactamente con `phrase_start`
        lead_samples = 6 * DS_HOP
        if len(audio) > lead_samples:
            audio = audio[lead_samples:]
        return phrase_start, audio


_RUNNER_SINGLETON: _ChiakiRunner | None = None
_RUNNER_LOCK = threading.Lock()


def _get_runner(model_dir: Path | None = None) -> _ChiakiRunner:
    global _RUNNER_SINGLETON
    with _RUNNER_LOCK:
        if _RUNNER_SINGLETON is None:
            _RUNNER_SINGLETON = _ChiakiRunner(model_dir or default_chiaki_dir())
        return _RUNNER_SINGLETON


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def gender_for_part_name(part_name: str) -> float:
    low = (part_name or "").lower()
    for k, val in _GENDER_BY_ROLE.items():
        if k in low:
            return val
    return 0.0


def synthesize_vocal_track_diffsinger(
    notes: list[tuple[float, float, float, str]],  # (start_s, dur_s, midi, syllable)
    total_samples: int,
    *,
    part_name: str = "Soprano",
    steps: int = 5,
    lang: str = "auto",
    model_dir: Path | None = None,
) -> np.ndarray:
    """Sintetiza una pista vocal completa a 44.1 kHz usando CHiAKi DiffSinger ONNX por frases."""
    buf = np.zeros(total_samples, dtype=np.float32)
    if not notes:
        return buf

    runner = _get_runner(model_dir)
    gender = gender_for_part_name(part_name)
    eff_lang = detect_lyrics_language([n[3] for n in notes]) if (not lang or lang == "auto") else lang.strip().lower()

    # Agrupar en frases (cortar en silencios >= 0.35s o cada <= 12s para mantener ONNX ágil en CPU)
    phrases: list[list[tuple[float, float, float, str]]] = []
    cur: list[tuple[float, float, float, str]] = []
    for item in notes:
        if not cur:
            cur.append(item)
            continue
        prev_end = cur[-1][0] + cur[-1][1]
        phrase_len = (item[0] + item[1]) - cur[0][0]
        if (item[0] - prev_end) >= 0.35 or phrase_len > 12.0:
            phrases.append(cur)
            cur = [item]
        else:
            cur.append(item)
    if cur:
        phrases.append(cur)

    for phrase in phrases:
        p_start, wav = runner.render_phrase(phrase, gender=gender, steps=steps, lang=eff_lang)
        if len(wav) == 0:
            continue
        i0 = max(0, round(p_start * DS_SR))
        i1 = min(total_samples, i0 + len(wav))
        if i1 > i0:
            buf[i0:i1] += wav[: i1 - i0]

    return buf
