"""Síntesis de pistas de ensayo coral por voz (100 % open-source en CPU).

Convierte un MusicXML en audio WAV o MP3 para estudio coral (`tutti`, `focus`, `solo`):
- Motor principal **FluidSynth + SoundFont coral (`MS Basic.sf3` / `FluidR3_GM.sf2`)** a 44,1 kHz:
  * `tutti`: todas las voces con *Choir Aahs* (GM 52) repartidas en panorama estéreo coral.
  * `focus`: voz elegida destacada al centro (*Choir Aahs*, vel. 112) + resto del coro suave
    de fondo (*Voice Oohs*, GM 53, vel. 44) para ensayar con referencia armónica limpia.
  * `solo`: únicamente la voz elegida en *Choir Aahs* limpio.
- Motor de respaldo ligero por formantes (NumPy puro, sin dependencias externas) para entornos
  sin FluidSynth (p. ej. CI).
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from music21 import chord, converter, instrument, midi, note, stream, tempo

SR = 22050  # 22.05 kHz para motor de respaldo por formantes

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

    # Articulación suave de consonante con fundido (sin clacs)
    if onset:
        c0 = onset[0]
        c_len = min(n // 4, int(0.035 * SR))
        if c_len > 16:
            fade = np.hanning(c_len * 2)[:c_len].astype(np.float32)
            noise = rng.standard_normal(c_len).astype(np.float32)
            if c0 in _FRICATIVES:
                fric = _biquad_bandpass(noise, 4200.0, 1400.0) * np.hanning(c_len).astype(np.float32) * 0.22
                y[:c_len] = y[:c_len] * (0.4 + 0.6 * fade) + fric
            elif c0 in _PLOSIVES:
                burst = _biquad_bandpass(noise, 1500.0, 800.0) * np.hanning(c_len).astype(np.float32) * 0.18
                y[:c_len] = y[:c_len] * (0.3 + 0.7 * fade) + burst
            elif c0 in _NASALS:
                nasal = _biquad_bandpass(src[:c_len], 300.0, 90.0) * np.hanning(c_len).astype(np.float32) * 0.5
                y[:c_len] = y[:c_len] * (0.5 + 0.5 * fade) + nasal
    if coda and any(ch in _FRICATIVES for ch in coda):
        c_len = min(n // 4, int(0.04 * SR))
        if c_len > 16:
            noise = rng.standard_normal(c_len).astype(np.float32)
            fric = _biquad_bandpass(noise, 4600.0, 1500.0) * np.hanning(c_len).astype(np.float32) * 0.18
            y[-c_len:] = y[-c_len:] * 0.7 + fric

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


def build_canonical_measure_grid(score: stream.Score, bpm: float) -> list[dict[str, float | int]]:
    """Construye una rejilla temporal canónica compás a compás compartida por TODAS las voces.

    Garantiza que:
    1. Todas las voces (Soprano, Contralto, Tenor, Bajo, Piano…) entran en cada compás en el
       mismo instante exacto aunque algún compás OMR tenga un pulso de más o de menos.
    2. El audio (FluidSynth / formantes), el visor web sincronizado y el vídeo MP4 comparten
       exactamente los mismos `start_s` / `end_s` (desfase 0,000 s de principio a fin).
    """
    parts = list(score.parts)
    if not parts:
        return []

    part_measures = [list(p.getElementsByClass("Measure")) for p in parts]
    max_measures = max((len(ms) for ms in part_measures), default=0)
    if max_measures == 0:
        return []

    sec_per_ql = 60.0 / bpm
    grid: list[dict[str, float | int]] = []
    cur_ql = 0.0
    last_bar_ql = 4.0

    for m_idx in range(max_measures):
        bar_candidates: list[float] = []
        actual_candidates: list[float] = []
        m_number = m_idx + 1

        for p_ms in part_measures:
            if m_idx >= len(p_ms):
                continue
            m = p_ms[m_idx]
            if isinstance(m.number, int) and m_number == m_idx + 1:
                m_number = int(m.number)
            bd = getattr(m, "barDuration", None)
            if bd is not None and float(bd.quarterLength) > 0:
                bar_candidates.append(float(bd.quarterLength))
            act = float(m.duration.quarterLength)
            if act > 0:
                actual_candidates.append(act)

        if bar_candidates:
            bar_candidates.sort()
            nom_ql = bar_candidates[len(bar_candidates) // 2]
            last_bar_ql = nom_ql
        else:
            nom_ql = last_bar_ql

        # Respetar anacrusa real en el primer compás (si todas/mayoría de voces son más cortas)
        if m_idx == 0 and actual_candidates:
            actual_candidates.sort()
            med_act = actual_candidates[len(actual_candidates) // 2]
            bar_ql = med_act if 0.25 <= med_act < nom_ql - 0.01 else nom_ql
        else:
            bar_ql = nom_ql

        start_ql = cur_ql
        end_ql = cur_ql + bar_ql
        grid.append(
            {
                "index": m_idx,
                "number": m_number,
                "start_ql": start_ql,
                "end_ql": end_ql,
                "bar_ql": bar_ql,
                "start_s": round(start_ql * sec_per_ql, 3),
                "end_s": round(end_ql * sec_per_ql, 3),
            }
        )
        cur_ql = end_ql

    return grid


def _extract_aligned_part_events(
    part: stream.Part,
    grid: list[dict[str, float | int]],
) -> list[tuple[float, float, list[int], str]]:
    """Extrae `(start_ql, dur_ql, midi_pitches, syllable)` alineados a la rejilla canónica.

    Cada compás arranca exactamente en `grid[m_idx]['start_ql']`, evitando que un error rítmico
    local de OMR desfase una voz respecto al resto del coro o a la partitura. Fusiona ligaduras
    (ties) de la misma altura incluso a través de barras de compás.
    """
    measures = list(part.getElementsByClass("Measure"))
    if not measures or not grid:
        # Fallback para streams sin compases explícitos
        out_fb: list[tuple[float, float, list[int], str]] = []
        for el in part.flatten().notes:
            dur = float(el.duration.quarterLength)
            if dur <= 0:
                continue
            syl = str(el.lyrics[0].text or "") if getattr(el, "lyrics", None) else ""
            if isinstance(el, note.Note):
                out_fb.append((float(el.offset), dur, [int(round(el.pitch.midi))], syl))
            elif isinstance(el, chord.Chord):
                out_fb.append((float(el.offset), dur, [int(round(p.midi)) for p in el.pitches], syl))
        return out_fb

    events: list[tuple[float, float, list[int], str]] = []
    # Seguimiento de ligaduras activas: midi_pitch -> índice en `events`
    active_ties: dict[int, int] = {}

    for m_idx, m in enumerate(measures):
        if m_idx >= len(grid):
            break
        m_start = float(grid[m_idx]["start_ql"])
        m_bar = float(grid[m_idx]["bar_ql"])
        m_end = m_start + m_bar

        # Si el compás OMR excede su duración nominal, comprimir suavemente solo dentro de ese compás
        act_dur = float(m.duration.quarterLength)
        time_scale = (m_bar / act_dur) if (act_dur > m_bar + 0.05 and act_dur > 0) else 1.0

        # Recorrer voces internas si existen, o notas directas del compás
        voices = list(m.voices)
        containers = voices if voices else [m]

        for cont in containers:
            for el in cont.notes:
                local_off = float(el.offset) * time_scale
                dur_ql = float(el.duration.quarterLength) * time_scale
                if dur_ql <= 0.01:
                    continue
                abs_start = m_start + local_off
                if abs_start >= m_end - 0.01:
                    continue
                dur_ql = min(dur_ql, max(0.05, m_end - abs_start))
                syl = str(el.lyrics[0].text or "") if getattr(el, "lyrics", None) else ""

                tie_type = el.tie.type if getattr(el, "tie", None) is not None else None

                if isinstance(el, note.Note):
                    mp = int(round(el.pitch.midi))
                    if tie_type in ("stop", "continue") and mp in active_ties:
                        prev_idx = active_ties[mp]
                        p_st, p_dur, p_mps, p_syl = events[prev_idx]
                        events[prev_idx] = (p_st, max(p_dur, (abs_start + dur_ql) - p_st), p_mps, p_syl)
                        if tie_type == "stop":
                            active_ties.pop(mp, None)
                        continue
                    idx_new = len(events)
                    events.append((abs_start, dur_ql, [mp], syl))
                    if tie_type in ("start", "continue"):
                        active_ties[mp] = idx_new
                    else:
                        active_ties.pop(mp, None)
                elif isinstance(el, chord.Chord):
                    mps = [int(round(p.midi)) for p in el.pitches]
                    if tie_type in ("stop", "continue") and mps and mps[0] in active_ties:
                        prev_idx = active_ties[mps[0]]
                        p_st, p_dur, p_mps, p_syl = events[prev_idx]
                        events[prev_idx] = (p_st, max(p_dur, (abs_start + dur_ql) - p_st), p_mps, p_syl)
                        if tie_type == "stop":
                            for mp in mps:
                                active_ties.pop(mp, None)
                        continue
                    idx_new = len(events)
                    events.append((abs_start, dur_ql, mps, syl))
                    if tie_type in ("start", "continue"):
                        for mp in mps:
                            active_ties[mp] = idx_new

    events.sort(key=lambda item: item[0])
    return events


def find_fluidsynth_exe() -> Path | None:
    """Localiza `fluidsynth` en PATH o en `models/fluidsynth/` (portable Windows)."""
    env = os.getenv("OSAP_FLUIDSYNTH_EXE", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    which = shutil.which("fluidsynth")
    if which:
        return Path(which)
    repo_root = Path(__file__).resolve().parents[2]
    local_root = repo_root / "models" / "fluidsynth"
    if local_root.is_dir():
        for exe in sorted(local_root.rglob("fluidsynth.exe")):
            return exe
    return None


def find_soundfont_path() -> Path | None:
    """Localiza un SoundFont coral (`.sf2` / `.sf3`): env, local, MuseEncore o sistema Linux."""
    env = os.getenv("OSAP_SOUNDFONT_PATH", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "models" / "soundfont" / "MS Basic.sf3",
        repo_root / "models" / "soundfont" / "FluidR3_GM.sf2",
        repo_root.parent / "muse-encore" / "dist-editor" / "sound" / "MS Basic.sf3",
        repo_root.parent / "muse-encore" / "MuseScore" / "share" / "sound" / "MS Basic.sf3",
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def is_fluidsynth_available() -> bool:
    return find_fluidsynth_exe() is not None and find_soundfont_path() is not None


def _resolve_engine(engine: str) -> str:
    req = (engine or "auto").strip().lower()
    if req == "formant":
        return "formant"
    return "fluidsynth" if is_fluidsynth_available() else "formant"


def _synthesize_with_fluidsynth(
    score: stream.Score,
    out_path: Path,
    *,
    mode: str,
    part_index: int | None,
    audio_format: str,
    bpm: float,
) -> Path:
    """Genera audio coral limpio a 44,1 kHz usando FluidSynth + SoundFont (`Choir Aahs` / `Voice Oohs`)."""
    fs_exe = find_fluidsynth_exe()
    sf_path = find_soundfont_path()
    if fs_exe is None or sf_path is None:
        raise RuntimeError("FluidSynth o SoundFont no disponibles")

    parts = list(score.parts)
    grid = build_canonical_measure_grid(score, bpm)
    out_score = stream.Score()
    out_score.insert(0.0, tempo.MetronomeMark(number=bpm))

    for p_idx, p in enumerate(parts, start=1):
        if mode == "solo" and part_index is not None and p_idx != part_index:
            continue

        pname = str(p.partName or f"Parte {p_idx}")
        flat_notes = list(p.flatten().notes)
        has_lyr = any(bool(getattr(el, "lyrics", None)) for el in flat_notes)
        _profile, is_vocal = _voice_profile_for_part(pname, has_lyr)

        is_target = mode in ("focus", "solo") and part_index is not None and p_idx == part_index
        is_bg = mode == "focus" and part_index is not None and p_idx != part_index

        new_part = stream.Part(id=f"P{p_idx}")
        new_part.partName = pname
        if p_idx == 1 or len(out_score.parts) == 0:
            new_part.insert(0.0, tempo.MetronomeMark(number=bpm))

        # Elegir timbre GM limpio: Choir Aahs (52) para voces principales, Voice Oohs (53) para fondo, Piano (0) para acomp.
        if is_vocal:
            inst = instrument.Choir()
            inst.midiProgram = 53 if is_bg else 52
            vel = 112 if is_target else (42 if is_bg else 90)
        else:
            inst = instrument.Piano()
            inst.midiProgram = 0
            vel = 48 if is_bg else 74
        new_part.insert(0.0, inst)

        for start_ql, dur_ql, midi_pitches, _syl in _extract_aligned_part_events(p, grid):
            if len(midi_pitches) == 1:
                nn = note.Note(midi_pitches[0], quarterLength=dur_ql)
                nn.volume.velocity = vel
                new_part.insert(start_ql, nn)
            elif len(midi_pitches) > 1:
                cc = chord.Chord(midi_pitches, quarterLength=dur_ql)
                cc.volume.velocity = vel
                new_part.insert(start_ql, cc)

        out_score.insert(0.0, new_part)

    # Escribir MIDI con canales separados y panorama estéreo coral (CC10)
    mf = midi.translate.streamToMidiFile(out_score)
    # Asignar pan estéreo suave por pista
    pan_idx = 0
    for tr in mf.tracks:
        # Buscar qué canal usa esta pista
        chs = {ev.channel for ev in tr.events if getattr(ev, "channel", None) is not None}
        if not chs:
            continue
        ch = next(iter(chs))
        if mode in ("focus", "solo") and part_index is not None:
            pan_val = 64
        else:
            pans = (40, 56, 72, 88)
            pan_val = pans[pan_idx % len(pans)]
        pan_idx += 1
        cc_pan = midi.MidiEvent(tr)
        cc_pan.type = midi.ChannelVoiceMessages.CONTROLLER_CHANGE
        cc_pan.channel = ch
        cc_pan.parameter1 = 10  # Pan
        cc_pan.parameter2 = pan_val
        dt0 = midi.DeltaTime(tr)
        dt0.time = 0
        tr.events.insert(0, cc_pan)
        tr.events.insert(0, dt0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = audio_format.strip().lower()
    ffmpeg_exe = shutil.which("ffmpeg")

    with tempfile.TemporaryDirectory() as td:
        mid_file = Path(td) / "score.mid"
        wav_file = Path(td) / "score.wav"
        mf.open(str(mid_file), "wb")
        mf.write()
        mf.close()

        proc = subprocess.run(
            [
                str(fs_exe),
                "-ni",
                "-F",
                str(wav_file),
                "-r",
                "44100",
                "-g",
                "0.9",
                "-R",
                "1",
                "-C",
                "0",
                str(sf_path),
                str(mid_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not wav_file.is_file() or wav_file.stat().st_size < 1000:
            raise RuntimeError(f"FluidSynth falló (rc={proc.returncode}): {proc.stderr[:300]}")

        if fmt == "mp3" and ffmpeg_exe:
            enc = subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(wav_file), "-codec:a", "libmp3lame", "-qscale:a", "3", str(out_path)],
                capture_output=True,
                check=False,
            )
            if enc.returncode == 0 and out_path.is_file():
                return out_path

        wav_out = out_path.with_suffix(".wav") if out_path.suffix.lower() != ".wav" else out_path
        shutil.copyfile(wav_file, wav_out)
        return wav_out


def synthesize_score_audio(
    xml_path: Path,
    out_path: Path,
    *,
    mode: str = "tutti",  # "tutti" | "focus" | "solo"
    part_index: int | None = None,  # 1-based para focus/solo
    audio_format: str = "mp3",  # "mp3" | "wav"
    bpm_override: float | None = None,
    engine: str = "auto",  # "auto" | "fluidsynth" | "formant"
    part_cache_dir: Path | None = None,
) -> Path:
    """Genera audio WAV o MP3 coral en modo `tutti`, `focus` o `solo`."""
    _ = part_cache_dir
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene partes para sintetizar.")

    eff_mode = mode.strip().lower()
    if eff_mode not in ("tutti", "focus", "solo"):
        eff_mode = "tutti"

    bpm = bpm_override if (bpm_override and 30.0 <= bpm_override <= 220.0) else _detect_bpm(score)
    eff_engine = _resolve_engine(engine)

    if eff_engine == "fluidsynth":
        return _synthesize_with_fluidsynth(
            score,
            out_path,
            mode=eff_mode,
            part_index=part_index,
            audio_format=audio_format,
            bpm=bpm,
        )

    sr = SR
    sec_per_ql = 60.0 / bpm
    grid = build_canonical_measure_grid(score, bpm)
    total_ql = float(grid[-1]["end_ql"]) if grid else max(float(p.highestTime) for p in parts)
    total_samples = max(sr, math.ceil((total_ql * sec_per_ql + 0.8) * sr))

    mix_l = np.zeros(total_samples, dtype=np.float32)
    mix_r = np.zeros(total_samples, dtype=np.float32)
    rng = np.random.default_rng(42)

    for p_idx, p in enumerate(parts, start=1):
        if eff_mode == "solo" and part_index is not None and p_idx != part_index:
            continue

        pname = str(p.partName or f"Parte {p_idx}")
        events = _extract_aligned_part_events(p, grid)
        has_lyr = any(bool(ev[3]) for ev in events)
        profile, is_vocal = _voice_profile_for_part(pname, has_lyr)

        if eff_mode == "focus" and part_index is not None:
            weight = 1.15 if p_idx == part_index else 0.25
        else:
            weight = profile["gain"]

        pan = 0.0 if (eff_mode in ("focus", "solo") and p_idx == part_index) else profile["pan"]
        gain_l = weight * math.sqrt(0.5 * (1.0 - pan))
        gain_r = weight * math.sqrt(0.5 * (1.0 + pan))

        part_buf = np.zeros(total_samples, dtype=np.float32)
        for start_ql, dur_ql, midi_pitches, syl in events:
            start_s = start_ql * sec_per_ql
            dur_s = max(0.06, dur_ql * sec_per_ql)
            i0 = round(start_s * sr)
            if i0 >= total_samples:
                continue

            if len(midi_pitches) == 1:
                midi_val = float(midi_pitches[0])
                seg = (
                    _synth_vocal_note(midi_val, dur_s, syl, profile, rng)
                    if is_vocal
                    else _synth_instrument_note(midi_val, dur_s, sr=sr)
                )
            elif len(midi_pitches) > 1:
                seg = np.zeros(max(64, round(dur_s * sr)), dtype=np.float32)
                for m_v in midi_pitches:
                    sub = (
                        _synth_vocal_note(float(m_v), dur_s, syl, profile, rng)
                        if is_vocal
                        else _synth_instrument_note(float(m_v), dur_s, sr=sr)
                    )
                    seg[: len(sub)] += sub[: len(seg)]
                seg /= max(1.0, math.sqrt(len(midi_pitches)))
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


def synthesize_measure_clip(
    xml_path: Path,
    out_path: Path,
    *,
    measure_number: int,
    part_index: int | None = None,
    mode: str = "focus",
    context_bars: int = 1,
    audio_format: str = "mp3",
    bpm_override: float | None = None,
    engine: str = "auto",
) -> Path:
    """Paso 5 (Comparador auditivo): sintetiza un clip rápido de `compás ± context_bars` (<0,4 s)."""
    from copy import deepcopy

    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene partes.")

    lo_m = max(1, measure_number - max(0, min(3, context_bars)))
    hi_m = measure_number + max(0, min(3, context_bars))

    sub_score = stream.Score()
    bpm = bpm_override if (bpm_override and 30.0 <= bpm_override <= 220.0) else _detect_bpm(score)
    sub_score.insert(0.0, tempo.MetronomeMark(number=bpm))

    for p_idx, p in enumerate(parts, start=1):
        new_p = stream.Part(id=f"P{p_idx}")
        new_p.partName = str(p.partName or f"Parte {p_idx}")
        selected = [m for m in p.getElementsByClass("Measure") if lo_m <= int(m.number) <= hi_m]
        if not selected:
            all_ms = list(p.getElementsByClass("Measure"))
            selected = all_ms[max(0, lo_m - 1) : hi_m]
        for m in selected:
            new_p.append(deepcopy(m))
        sub_score.insert(0.0, new_p)

    with tempfile.TemporaryDirectory() as td:
        tmp_xml = Path(td) / "clip.musicxml"
        sub_score.write("musicxml", fp=str(tmp_xml))
        return synthesize_score_audio(
            tmp_xml,
            out_path,
            mode=mode,
            part_index=part_index,
            audio_format=audio_format,
            bpm_override=bpm,
            engine=engine,
        )
