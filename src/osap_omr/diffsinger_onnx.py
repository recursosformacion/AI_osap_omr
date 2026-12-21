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

_VOWEL_PH = frozenset({"es/a", "es/e", "es/i", "es/o", "es/u"})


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


def syllable_to_es_phonemes(syllable: str) -> list[str]:
    """Convierte una sílaba en español/catalán/latín/italiano a fonemas `es/*` de CHiAKi."""
    clean = re.sub(r"[^a-zçñ]", "", _norm_syl(syllable))
    if not clean:
        return ["es/a"]

    out: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        two = clean[i : i + 2]
        ch = clean[i]

        # Dígrafos románicos (ES/CA/IT)
        if two == "ch" or two == "tx":
            out.append("es/ch")
            i += 2
            continue
        if two == "ll":
            out.append("es/lh")
            i += 2
            continue
        if two == "ny":
            out.append("es/nJ")
            i += 2
            continue
        if two == "rr":
            out.append("es/rr")
            i += 2
            continue
        if two == "qu":
            out.append("es/k")
            i += 2
            continue
        if two == "gu" and i + 2 < n and clean[i + 2] in "ei":
            out.append("es/g")
            i += 2
            continue
        if two == "ix":
            out.append("es/sh")
            i += 2
            continue

        # Caracteres simples
        if ch == "h":
            i += 1
            continue
        if ch in "aeiou":
            out.append(f"es/{ch}")
        elif ch == "y":
            out.append("es/i" if (i == n - 1 or clean[i + 1] not in "aeiou") else "es/y")
        elif ch == "ñ":
            out.append("es/nJ")
        elif ch in ("ç", "z", "s"):
            out.append("es/s")
        elif ch == "c":
            if i + 1 < n and clean[i + 1] in "ei":
                out.append("es/s")
            else:
                out.append("es/k")
        elif ch == "g":
            if i + 1 < n and clean[i + 1] in "ei":
                out.append("es/sh")
            else:
                out.append("es/g")
        elif ch == "j":
            out.append("es/x")
        elif ch == "x":
            out.append("es/sh")
        elif ch == "v":
            out.append("es/b")
        elif ch == "w":
            out.append("es/w")
        elif ch in ("b", "d", "f", "k", "l", "m", "n", "p", "r", "t"):
            out.append(f"es/{ch}")
        i += 1

    # Garantizar al menos una vocal núcleo
    if not any(p in _VOWEL_PH for p in out):
        out.append("es/a")
    return out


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

        self.phonemes: dict[str, int] = json.loads((model_dir / "files" / "phonemes.json").read_text(encoding="utf-8"))
        self.languages: dict[str, int] = json.loads((model_dir / "files" / "languages.json").read_text(encoding="utf-8"))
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

    def render_phrase(
        self,
        notes: list[tuple[float, float, float, str]],  # (start_s, dur_s, midi, syllable)
        *,
        gender: float = -2.5,
        steps: int = 5,
    ) -> tuple[float, np.ndarray]:
        """Sintetiza una frase vocal continua (legato coral) y devuelve `(start_s, waveform_44k)`."""
        if not notes:
            return 0.0, np.zeros(0, dtype=np.float32)

        phrase_start = notes[0][0]
        sp_id = int(self.phonemes["SP"])
        es_lang = int(self.languages["es"])

        tokens: list[int] = [sp_id]
        langs: list[int] = [0]
        durs: list[int] = [6]  # breve silencio inicial (~70ms)
        f0_frames: list[np.ndarray] = [np.full(6, _midi_to_hz(notes[0][2]), dtype=np.float32)]
        br_frames: list[np.ndarray] = [np.full(6, -48.0, dtype=np.float32)]
        tn_frames: list[np.ndarray] = [np.full(6, 0.0, dtype=np.float32)]

        cursor_s = phrase_start
        last_midi = notes[0][2]

        for idx_n, (start_s, dur_s, midi, syl) in enumerate(notes):
            # Legato coral: solo insertar SP (respiración/silencio) en pausas reales >= 0.22s.
            # En huecos menores se prolonga la nota anterior para evitar soplidos entre sílabas.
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
                    br_frames.append(np.full(extra_f, -38.0, dtype=np.float32))
                    tn_frames.append(np.full(extra_f, 2.6, dtype=np.float32))
                    cursor_s += extra_f / DS_FPS

            note_f = max(5, round(dur_s * DS_FPS))
            # Mantener f0 en el rango óptimo de CHiAKi (G#2=44 .. G#5=80)
            eff_midi = midi
            while eff_midi < 44.0:
                eff_midi += 12.0
            while eff_midi > 80.0:
                eff_midi -= 12.0

            phs = syllable_to_es_phonemes(syl)
            # Repartir frames entre consonantes (~3-4 frames) y vocal núcleo (resto)
            vowel_indices = [idx for idx, p in enumerate(phs) if p in _VOWEL_PH]
            main_v = vowel_indices[0] if vowel_indices else len(phs) - 1
            n_cons = len(phs) - 1
            cons_f = min(4, max(2, (note_f - 3) // max(1, n_cons + 1))) if n_cons > 0 else 0
            if n_cons > 0 and cons_f * n_cons > int(note_f * 0.40):
                cons_f = max(1, int(note_f * 0.40) // n_cons)
            vowel_f = max(2, note_f - cons_f * n_cons)

            allocated = 0
            for p_idx, p_name in enumerate(phs):
                p_id = int(self.phonemes.get(p_name, self.phonemes["es/a"]))
                pf = vowel_f if p_idx == main_v else max(1, cons_f)
                tokens.append(p_id)
                langs.append(es_lang)
                durs.append(pf)
                is_vow = p_name in _VOWEL_PH
                # Curva coral limpia: baja breathiness (-38 dB vocal, -32 dB consonante) sin soplidos
                br_frames.append(np.full(pf, -38.0 if is_vow else -32.0, dtype=np.float32))
                tn_frames.append(np.full(pf, 2.8 if is_vow else 1.5, dtype=np.float32))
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
    steps: int = 10,
    model_dir: Path | None = None,
) -> np.ndarray:
    """Sintetiza una pista vocal completa a 44.1 kHz usando CHiAKi DiffSinger ONNX por frases."""
    buf = np.zeros(total_samples, dtype=np.float32)
    if not notes:
        return buf

    runner = _get_runner(model_dir)
    gender = gender_for_part_name(part_name)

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
        p_start, wav = runner.render_phrase(phrase, gender=gender, steps=steps)
        if len(wav) == 0:
            continue
        i0 = max(0, round(p_start * DS_SR))
        i1 = min(total_samples, i0 + len(wav))
        if i1 > i0:
            buf[i0:i1] += wav[: i1 - i0]

    return buf
