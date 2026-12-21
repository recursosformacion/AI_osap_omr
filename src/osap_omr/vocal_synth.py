"""Síntesis vocal con letra y pistas de ensayo coral por voz (100 % open-source en CPU).

Convierte un MusicXML (con letras alineadas `<lyric>`) en audio WAV o MP3:
- Motor principal neuronal **CHiAKi (DiffSinger ONNX + NSF-HiFiGAN Apache-2.0)** a 44,1 kHz
  cuando el modelo está instalado localmente (`models/chiaki/Chiaki`): canta realmente la letra
  en español, catalán, latín, italiano e inglés con diferenciación Soprano/Contralto/Tenor/Bajo.
- Motor ligero de respaldo por **formantes acústicos** (22,05 kHz, NumPy puro) si se solicita
  `engine="formant"` o el modelo neuronal no está instalado (p. ej. en CI).
- Soporta modos de ensayo coral (`tutti`, `focus`, `solo`) y caché por voz en disco para que
  cambiar entre Tutti / Solo / Voz destacada sea instantáneo.
"""

from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from music21 import chord, converter, note, stream, tempo

from .diffsinger_onnx import DS_SR, detect_lyrics_language, is_diffsinger_available, synthesize_vocal_track_diffsinger

SR = 22050  # 22.05 kHz para modo ligero por formantes

# Formantes vocálicos (F1, F2, F3 en Hz) y anchos de banda (BW1, BW2, BW3)
_VOWEL_FORMANTS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "a": ((730.0, 1090.0, 2440.0), (80.0, 100.0, 140.0)),
    "e": ((530.0, 1840.0, 2480.0), (70.0, 100.0, 140.0)),
    "i": ((270.0, 2290.0, 3010.0), (60.0, 90.0, 140.0)),
    "o": ((570.0, 840.0, 2410.0), (75.0, 90.0, 140.0)),
    "u": ((300.0, 870.0, 2240.0), (65.0, 85.0, 140.0)),
}

# Factor de escala de formantes y formante del cantante por cuerda vocal
_VOICE_PROFILES: dict[str, dict[str, float]] = {
    "soprano": {"f_scale": 1.15, "vib_hz": 5.6, "vib_cents": 16.0, "pan": -0.45, "gain": 1.0},
    "contralto": {"f_scale": 1.06, "vib_hz": 5.3, "vib_cents": 15.0, "pan": -0.18, "gain": 0.96},
    "alto": {"f_scale": 1.06, "vib_hz": 5.3, "vib_cents": 15.0, "pan": -0.18, "gain": 0.96},
    "tenor": {"f_scale": 0.94, "vib_hz": 5.2, "vib_cents": 14.0, "pan": 0.18, "gain": 0.98},
    "bajo": {"f_scale": 0.86, "vib_hz": 4.9, "vib_cents": 13.0, "pan": 0.45, "gain": 1.05},
    "bass": {"f_scale": 0.86, "vib_hz": 4.9, "vib_cents": 13.0, "pan": 0.45, "gain": 1.05},
    "voz": {"f_scale": 1.08, "vib_hz": 5.4, "vib_cents": 15.0, "pan": 0.0, "gain": 1.0},
    "instrument": {"f_scale": 1.0, "vib_hz": 0.0, "vib_cents": 0.0, "pan": 0.0, "gain": 0.72},
}

_FRICATIVES = set("sfzxcçj")
_PLOSIVES = set("ptkbdgq")
_NASALS = set("mnñ")


@dataclass
class SynthPartInfo:
    part_index: int  # 1-based
    part_name: str
    is_vocal: bool
    has_lyrics: bool
    notes_count: int


def _strip_accents(text: str) -> str:
    # Conservar ç (fricativa catalana/francesa) y ñ (nasal) antes de descomponer tildes
    protected = text.lower().replace("ç", "\x01").replace("ñ", "\x02")
    nfkd = unicodedata.normalize("NFKD", protected)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return stripped.replace("\x01", "ç").replace("\x02", "ñ")


def _parse_syllable_phonetics(syllable: str) -> tuple[str, str, str]:
    """Descompone una sílaba románica (ES/CA/LA/IT/EN) en `(ataque, vocal, cierre)`."""
    clean = re.sub(r"[^a-zçñ]", "", _strip_accents(syllable))
    if not clean:
        return ("", "a", "")
    # Encontrar vocales (y -> i)
    clean_v = clean.replace("y", "i")
    m = re.search(r"[aeiou]", clean_v)
    if not m:
        return (clean_v[:1], "a", "")
    v_idx = m.start()
    onset = clean_v[:v_idx]
    vowel = clean_v[v_idx]
    # Si hay diptongo (ej. 'au', 'eu', 'ai', 'oi', 'ei'), priorizar la vocal abierta (a, e, o)
    if v_idx + 1 < len(clean_v) and clean_v[v_idx + 1] in "aeiou":
        v2 = clean_v[v_idx + 1]
        if vowel in "iu" and v2 in "aeo":
            vowel = v2
        coda = clean_v[v_idx + 2 :]
    else:
        coda = clean_v[v_idx + 1 :]
    return (onset[:2], vowel, coda[:2])


def _voice_profile_for_part(part_name: str, has_lyrics: bool) -> tuple[dict[str, float], bool]:
    low = (part_name or "").lower()
    if any(k in low for k in ("piano", "pno", "teclado", "org", "flauta", "viol", "cello", "acomp")):
        return _VOICE_PROFILES["instrument"], False
    for key_name in ("soprano", "contralto", "alto", "tenor", "bajo", "bass"):
        if key_name in low:
            return _VOICE_PROFILES[key_name], True
    if "voz" in low or has_lyrics:
        return _VOICE_PROFILES["voz"], True
    return _VOICE_PROFILES["instrument"], False


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _biquad_bandpass(x: np.ndarray, freq: float, bw: float, sr: int = SR) -> np.ndarray:
    """Filtro resonante de 2º orden (formante vocal) en NumPy puro."""
    if freq <= 40.0 or freq >= sr * 0.45:
        return np.zeros_like(x)
    r = math.exp(-math.pi * bw / sr)
    w0 = 2.0 * math.pi * freq / sr
    a1 = -2.0 * r * math.cos(w0)
    a2 = r * r
    gain = 1.0 - r
    # Filtro IIR en bloques cortos vectorizados usando FFT (exacto y 50x más rápido que bucle Python)
    n = len(x)
    n_fft = 1 << (n - 1).bit_length()
    n_fft = max(n_fft, 256)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    z_inv = np.exp(-2j * np.pi * freqs / sr)
    h = gain / (1.0 + a1 * z_inv + a2 * (z_inv * z_inv))
    y = np.fft.irfft(np.fft.rfft(x, n=n_fft) * h, n=n_fft)[:n]
    return y.astype(np.float32)


def _synth_vocal_note(
    midi: float,
    dur_sec: float,
    syllable: str,
    profile: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sintetiza una nota cantada con formantes vocálicos reales + consonantes + vibrato."""
    n = max(64, round(dur_sec * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f0 = _midi_to_hz(midi)

    # Vibrato natural que entra suavemente tras 0.14s
    vib_env = np.clip((t - 0.14) / 0.20, 0.0, 1.0)
    vib_ratio = 2.0 ** ((profile["vib_cents"] / 1200.0) * vib_env * np.sin(2.0 * math.pi * profile["vib_hz"] * t))
    inst_freq = f0 * vib_ratio
    phase = np.cumsum(2.0 * math.pi * inst_freq / SR, dtype=np.float64)

    # Fuente glotal rica en armónicos (pulso suave tipo Rosenberg/diente de sierra atenuado)
    src = np.zeros(n, dtype=np.float32)
    max_harm = min(22, int((SR * 0.42) / max(f0, 50.0)))
    for h_k in range(1, max_harm + 1):
        amp = 1.0 / (h_k**1.15)
        src += (amp * np.sin(h_k * phase)).astype(np.float32)
    # Ligero aire aspirado glotal para naturalidad
    src += (0.015 * rng.standard_normal(n)).astype(np.float32)

    onset, vowel, coda = _parse_syllable_phonetics(syllable)
    (f1, f2, f3), (bw1, bw2, bw3) = _VOWEL_FORMANTS.get(vowel, _VOWEL_FORMANTS["a"])
    fs = profile["f_scale"]

    # Tres formantes paralelos calibrados por vocal + timbre de cuerda
    y = (
        1.00 * _biquad_bandpass(src, f1 * fs, bw1)
        + 0.65 * _biquad_bandpass(src, f2 * fs, bw2)
        + 0.30 * _biquad_bandpass(src, f3 * fs, bw3)
    )

    # Articulación de consonante inicial (onset) y final (coda)
    if onset:
        c0 = onset[0]
        c_len = min(n // 3, int(0.045 * SR))
        if c_len > 16:
            noise = rng.standard_normal(c_len).astype(np.float32)
            if c0 in _FRICATIVES:
                fric = _biquad_bandpass(noise, 4800.0, 1600.0) * np.hanning(c_len).astype(np.float32) * 0.35
                y[:c_len] = y[:c_len] * 0.25 + fric
            elif c0 in _PLOSIVES:
                burst = _biquad_bandpass(noise, 1800.0, 900.0) * np.exp(-np.linspace(0, 6, c_len)).astype(np.float32) * 0.30
                y[:c_len] = y[:c_len] * 0.15 + burst
            elif c0 in _NASALS:
                nasal = _biquad_bandpass(src[:c_len], 300.0, 90.0) * 0.8
                y[:c_len] = y[:c_len] * 0.3 + nasal
    if coda and any(ch in _FRICATIVES for ch in coda):
        c_len = min(n // 4, int(0.05 * SR))
        if c_len > 16:
            noise = rng.standard_normal(c_len).astype(np.float32)
            fric = _biquad_bandpass(noise, 5200.0, 1800.0) * np.hanning(c_len).astype(np.float32) * 0.28
            y[-c_len:] = y[-c_len:] * 0.4 + fric

    # Envolvente de ataque y caída suave (evita clics entre notas)
    att = min(n // 3, int(0.035 * SR))
    rel = min(n // 3, int(0.055 * SR))
    env = np.ones(n, dtype=np.float32)
    if att > 1:
        env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
    if rel > 1:
        env[-rel:] = np.linspace(1.0, 0.0, rel, dtype=np.float32)
    y *= env

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak * 0.55
    return y


def _synth_instrument_note(midi: float, dur_sec: float, sr: int = SR) -> np.ndarray:
    """Sintetiza una nota de piano/órgano suave para acompañamiento."""
    n = max(64, round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    f0 = _midi_to_hz(midi)
    y = (
        0.60 * np.sin(2.0 * math.pi * f0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0 * t) * np.exp(-1.5 * t)
        + 0.10 * np.sin(2.0 * math.pi * 3.0 * f0 * t) * np.exp(-3.0 * t)
        + 0.05 * np.sin(2.0 * math.pi * 4.0 * f0 * t) * np.exp(-4.5 * t)
    ).astype(np.float32)
    decay = np.exp(-1.4 * t).astype(np.float32)
    att = min(n // 4, int(0.012 * sr))
    rel = min(n // 4, int(0.04 * sr))
    env = decay
    if att > 1:
        env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    if rel > 1:
        env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return (y * env * 0.42).astype(np.float32)


def list_synth_parts(xml_path: Path) -> list[SynthPartInfo]:
    """Devuelve la lista de partes sintetizables de un MusicXML."""
    score = converter.parse(str(xml_path), forceSource=True)
    out: list[SynthPartInfo] = []
    for idx, p in enumerate(score.parts, start=1):
        pname = str(p.partName or f"Parte {idx}")
        notes = [el for el in p.recurse().notes if isinstance(el, (note.Note, chord.Chord))]
        has_lyr = any(bool(getattr(el, "lyrics", None)) for el in notes)
        _prof, is_vocal = _voice_profile_for_part(pname, has_lyr)
        out.append(
            SynthPartInfo(
                part_index=idx,
                part_name=pname,
                is_vocal=is_vocal,
                has_lyrics=has_lyr,
                notes_count=len(notes),
            )
        )
    return out


def _detect_bpm(score: stream.Score) -> float:
    for mm in score.recurse().getElementsByClass(tempo.MetronomeMark):
        bpm = mm.getQuarterBPM()
        if bpm and 30.0 <= float(bpm) <= 220.0:
            return float(bpm)
    return 88.0


def _resolve_engine(engine: str) -> str:
    req = (engine or "auto").strip().lower()
    if req == "formant":
        return "formant"
    if req == "diffsinger":
        return "diffsinger" if is_diffsinger_available() else "formant"
    return "diffsinger" if is_diffsinger_available() else "formant"


def synthesize_score_audio(
    xml_path: Path,
    out_path: Path,
    *,
    mode: str = "tutti",  # "tutti" | "focus" | "solo"
    part_index: int | None = None,  # 1-based para focus/solo
    audio_format: str = "mp3",  # "mp3" | "wav"
    bpm_override: float | None = None,
    engine: str = "auto",  # "auto" | "diffsinger" | "formant"
    part_cache_dir: Path | None = None,
) -> Path:
    """Genera audio WAV o MP3 cantando las letras del MusicXML en modo `tutti`, `focus` o `solo`."""
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene partes para sintetizar.")

    eff_engine = _resolve_engine(engine)
    sr = DS_SR if eff_engine == "diffsinger" else SR

    bpm = bpm_override if (bpm_override and 30.0 <= bpm_override <= 220.0) else _detect_bpm(score)
    sec_per_ql = 60.0 / bpm
    total_ql = max(float(p.highestTime) for p in parts)
    total_samples = max(sr, math.ceil((total_ql * sec_per_ql + 0.8) * sr))

    mix_l = np.zeros(total_samples, dtype=np.float32)
    mix_r = np.zeros(total_samples, dtype=np.float32)
    rng = np.random.default_rng(42)

    eff_mode = mode.strip().lower()
    if eff_mode not in ("tutti", "focus", "solo"):
        eff_mode = "tutti"

    xml_mtime = xml_path.stat().st_mtime if xml_path.is_file() else 0.0
    if part_cache_dir is not None:
        part_cache_dir.mkdir(parents=True, exist_ok=True)

    # Detectar el idioma global de la partitura con las letras de todas las voces
    all_score_syls: list[str] = []
    for p_item in parts:
        for el in p_item.recurse().notes:
            if getattr(el, "lyrics", None):
                all_score_syls.append(str(el.lyrics[0].text or ""))
    detected_lang = detect_lyrics_language(all_score_syls)

    for p_idx, p in enumerate(parts, start=1):
        if eff_mode == "solo" and part_index is not None and p_idx != part_index:
            continue

        pname = str(p.partName or f"Parte {p_idx}")
        # Unir notas ligadas (tie) para que el cantante sostenga la vocal sin reatacar
        try:
            clean_part = p.stripTies(inPlace=False)
        except (AttributeError, TypeError, ValueError):
            clean_part = p
        flat_notes = list(clean_part.flatten().notes)
        has_lyr = any(bool(getattr(el, "lyrics", None)) for el in flat_notes)
        profile, is_vocal = _voice_profile_for_part(pname, has_lyr)

        if eff_mode == "focus" and part_index is not None:
            weight = 1.15 if p_idx == part_index else 0.25
        else:
            weight = profile["gain"]

        pan = 0.0 if (eff_mode in ("focus", "solo") and p_idx == part_index) else profile["pan"]
        gain_l = weight * math.sqrt(0.5 * (1.0 - pan))
        gain_r = weight * math.sqrt(0.5 * (1.0 + pan))

        part_buf: np.ndarray | None = None
        cache_file: Path | None = None
        if eff_engine == "diffsinger" and is_vocal and part_cache_dir is not None:
            cache_file = part_cache_dir / f"{xml_path.stem}_p{p_idx}_ds4_{detected_lang}_b{round(bpm)}.npy"
            if cache_file.is_file() and cache_file.stat().st_mtime >= xml_mtime:
                try:
                    cached = np.load(str(cache_file))
                    if len(cached) == total_samples:
                        part_buf = cached.astype(np.float32, copy=False)
                except (OSError, ValueError):
                    part_buf = None

        if part_buf is None:
            if eff_engine == "diffsinger" and is_vocal:
                vocal_events: list[tuple[float, float, float, str]] = []
                for el in flat_notes:
                    if el.tie is not None and el.tie.type in ("stop", "continue"):
                        continue
                    dur_ql = float(el.duration.quarterLength)
                    if dur_ql <= 0:
                        continue
                    start_s = float(el.offset) * sec_per_ql
                    dur_s = max(0.06, dur_ql * sec_per_ql)
                    syl = str(el.lyrics[0].text or "") if getattr(el, "lyrics", None) else ""
                    if isinstance(el, note.Note):
                        midi_val = float(el.pitch.midi)
                    elif isinstance(el, chord.Chord) and el.notes:
                        # En un divisi coral breve, tomar la nota superior para la línea melódica
                        midi_val = float(max(n_obj.pitch.midi for n_obj in el.notes))
                    else:
                        continue
                    vocal_events.append((start_s, dur_s, midi_val, syl))

                part_buf = synthesize_vocal_track_diffsinger(
                    vocal_events,
                    total_samples,
                    part_name=pname,
                    steps=5,
                    lang=detected_lang,
                )
                if cache_file is not None:
                    try:
                        np.save(str(cache_file), part_buf)
                    except OSError:
                        cache_file = None
            else:
                part_buf = np.zeros(total_samples, dtype=np.float32)
                for el in flat_notes:
                    if el.tie is not None and el.tie.type in ("stop", "continue"):
                        continue
                    start_s = float(el.offset) * sec_per_ql
                    dur_ql = float(el.duration.quarterLength)
                    if dur_ql <= 0:
                        continue
                    dur_s = max(0.06, dur_ql * sec_per_ql)
                    i0 = round(start_s * sr)
                    if i0 >= total_samples:
                        continue

                    syl = str(el.lyrics[0].text or "") if getattr(el, "lyrics", None) else ""
                    if isinstance(el, note.Note):
                        midi_val = float(el.pitch.midi)
                        seg = (
                            _synth_vocal_note(midi_val, dur_s, syl, profile, rng)
                            if is_vocal
                            else _synth_instrument_note(midi_val, dur_s, sr=sr)
                        )
                    elif isinstance(el, chord.Chord):
                        seg = np.zeros(max(64, round(dur_s * sr)), dtype=np.float32)
                        for n_obj in el.notes:
                            m_v = float(n_obj.pitch.midi)
                            sub = (
                                _synth_vocal_note(m_v, dur_s, syl, profile, rng)
                                if is_vocal
                                else _synth_instrument_note(m_v, dur_s, sr=sr)
                            )
                            seg[: len(sub)] += sub[: len(seg)]
                        seg /= max(1.0, math.sqrt(len(el.notes)))
                    else:
                        continue

                    i1 = min(total_samples, i0 + len(seg))
                    part_buf[i0:i1] += seg[: i1 - i0]

        mix_l += part_buf * gain_l
        mix_r += part_buf * gain_r

    # Normalización suave (evita saturación)
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    scale = 0.88 / peak
    pcm_l = np.clip(mix_l * scale, -1.0, 1.0)
    pcm_r = np.clip(mix_r * scale, -1.0, 1.0)
    stereo = np.empty(total_samples * 2, dtype=np.int16)
    stereo[0::2] = (pcm_l * 32767.0).astype(np.int16)
    stereo[1::2] = (pcm_r * 32767.0).astype(np.int16)

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    wav_bytes = wav_buf.getvalue()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = audio_format.strip().lower()
    ffmpeg_exe = shutil.which("ffmpeg")
    if fmt == "mp3" and ffmpeg_exe:
        proc = subprocess.run(
            [ffmpeg_exe, "-y", "-f", "wav", "-i", "pipe:0", "-codec:a", "libmp3lame", "-qscale:a", "4", str(out_path)],
            input=wav_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and out_path.is_file():
            return out_path

    # Fallback limpio a WAV si ffmpeg no está disponible o se pidió WAV
    wav_out = out_path.with_suffix(".wav") if out_path.suffix.lower() != ".wav" else out_path
    wav_out.write_bytes(wav_bytes)
    return wav_out
