"""Arreglista coral creativo multi-voz (2 a 6 voces + divisi) con dramaturgia formal.

A partir de un MusicXML (.mxl / .musicxml):
1. Diagnostica partes, tesituras reales, tonalidad, compás, letra y mapa formal por secciones.
2. Soporta plantillas de 2, 3, 4, 5 y 6 voces (unísono/octavas, SA, S+B, SSA, SAB, SATB, TTBB,
   SSATB divisi, SSATTB divisi) y 3 niveles de movimiento (`sobrio`, `dinamico`, `contrapuntistico`).
3. Genera 3–5 propuestas creativas diferenciadas en textura (no solo voicings):
   - `bloque_limpio`: homofonía coral limpia y segura (referencia).
   - `antifonal`: pregunta/respuesta por bloques con ecos y tutti en clímax.
   - `rotatoria_colchon`: melodía rotatoria entre cuerdas sobre colchón `mm`/`oooh` y silencios.
   - `contramelodia_imitacion`: entradas escalonadas y contramelodía cantable en huecos de frase.
   - `ostinato_ritmico`: base rítmica/ostinato en voces graves + melodía flotante y clímax abierto.
4. Valida ergonomía vocal (tesitura cómoda, saltos, cruces) e inserta trazabilidad en el .mxl
   (etiquetas de sección, articulación vocal y marcas `[Rev]` en compases revisables).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music21 import (
    chord,
    clef,
    converter,
    expressions,
    instrument,
    interval,
    key,
    metadata,
    meter,
    note,
    pitch,
    stream,
)

from osap_omr.arrange_satb import (
    _diatonic_triads,
    _midi_to_note,
    _pitches_at_offset,
    pick_chord_for_span,
)
from osap_omr.assembler import _postprocess_musicxml_layout


@dataclass(frozen=True)
class VoiceSpec:
    id: str
    name: str
    abbr: str
    clef_kind: str  # "treble" | "treble8vb" | "bass"
    comfort_min: int
    comfort_max: int
    hard_min: int
    hard_max: int
    group: str  # "high" | "low" (para antifonía / bloques)
    role_priority: int  # 0=melodía/aguda, mayor=más grave


@dataclass(frozen=True)
class VoiceTemplate:
    id: str
    label: str
    voices_count: int
    description: str
    voices: tuple[VoiceSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "voices_count": self.voices_count,
            "description": self.description,
            "parts": [v.name for v in self.voices],
        }


# Especificaciones estándar de cuerdas corales con rangos cómodos y límites absolutos (MIDI)
_S1 = VoiceSpec("s1", "Soprano I", "S.I", "treble", 62, 79, 60, 81, "high", 0)
_S2 = VoiceSpec("s2", "Soprano II", "S.II", "treble", 60, 76, 58, 79, "high", 1)
_S = VoiceSpec("s", "Soprano", "S.", "treble", 60, 77, 58, 81, "high", 0)
_A = VoiceSpec("a", "Contralto", "C.", "treble", 55, 72, 53, 74, "high", 2)
_T1 = VoiceSpec("t1", "Tenor I", "T.I", "treble8vb", 50, 67, 48, 69, "low", 3)
_T2 = VoiceSpec("t2", "Tenor II", "T.II", "treble8vb", 48, 65, 46, 67, "low", 4)
_T = VoiceSpec("t", "Tenor", "T.", "treble8vb", 48, 67, 46, 69, "low", 3)
_BAR = VoiceSpec("bar", "Barítono", "Bar.", "bass", 45, 62, 43, 64, "low", 4)
_B = VoiceSpec("b", "Bajo", "B.", "bass", 41, 60, 38, 62, "low", 5)
_HIGH_U = VoiceSpec("high", "Voces agudas", "Ag.", "treble", 60, 76, 57, 79, "high", 0)
_LOW_U = VoiceSpec("low", "Voces graves", "Gr.", "bass", 48, 64, 45, 67, "low", 5)

VOICE_TEMPLATES: dict[str, VoiceTemplate] = {
    "unison_octaves": VoiceTemplate(
        id="unison_octaves",
        label="Unísono / Octavas (2 líneas)",
        voices_count=2,
        description="Máxima claridad textual en octavas cómodas (voces agudas + graves).",
        voices=(_HIGH_U, _LOW_U),
    ),
    "2v_sa": VoiceTemplate(
        id="2v_sa",
        label="2 voces iguales (S + C)",
        voices_count=2,
        description="Dúo de voces blancas o femeninas (Soprano y Contralto).",
        voices=(_S, _A),
    ),
    "2v_sb": VoiceTemplate(
        id="2v_sb",
        label="2 voces mixtas (Agudas + Graves)",
        voices_count=2,
        description="Coro mixto sencillo a 2 cuerdas con armonía abierta.",
        voices=(_S, _BAR),
    ),
    "3v_ssa": VoiceTemplate(
        id="3v_ssa",
        label="3 voces iguales (SSA)",
        voices_count=3,
        description="Soprano I, Soprano II y Contralto.",
        voices=(_S1, _S2, _A),
    ),
    "3v_sab": VoiceTemplate(
        id="3v_sab",
        label="3 voces mixtas (SAB)",
        voices_count=3,
        description="Soprano, Contralto y Barítono/Bajo (muy práctico para coros medianos).",
        voices=(_S, _A, _BAR),
    ),
    "4v_satb": VoiceTemplate(
        id="4v_satb",
        label="4 voces mixtas (SATB)",
        voices_count=4,
        description="Plantilla coral estándar: Soprano, Contralto, Tenor y Bajo.",
        voices=(_S, _A, _T, _B),
    ),
    "4v_ttbb": VoiceTemplate(
        id="4v_ttbb",
        label="4 voces graves (TTBB)",
        voices_count=4,
        description="Coro masculino: Tenor I, Tenor II, Barítono y Bajo.",
        voices=(_T1, _T2, _BAR, _B),
    ),
    "5v_ssatb": VoiceTemplate(
        id="5v_ssatb",
        label="5 voces con divisi (SSATB)",
        voices_count=5,
        description="SATB con Soprano dividida (S I, S II, C, T, B) para armonías más ricas.",
        voices=(_S1, _S2, _A, _T, _B),
    ),
    "6v_ssattb": VoiceTemplate(
        id="6v_ssattb",
        label="6 voces con divisi (SSATTB)",
        voices_count=6,
        description="Gran textura coral con divisi en Soprano y Tenor (S I, S II, C, T I, T II, B).",
        voices=(_S1, _S2, _A, _T1, _T2, _B),
    ),
}

MOVEMENT_LEVELS: dict[str, dict[str, str]] = {
    "sobrio": {
        "id": "sobrio",
        "label": "Sobrio / Litúrgico",
        "description": "Valores amplios, respiración sosegada y armonía estable.",
    },
    "dinamico": {
        "id": "dinamico",
        "label": "Dinámico / Coral",
        "description": "Alternancia de texturas, silencios con intención y clímax progresivo.",
    },
    "contrapuntistico": {
        "id": "contrapuntistico",
        "label": "Contrapuntístico",
        "description": "Mayor independencia entre cuerdas, ecos y entradas escalonadas.",
    },
}

CREATIVE_VARIANTS: dict[str, dict[str, str]] = {
    "bloque_limpio": {
        "id": "bloque_limpio",
        "label": "Bloque limpio (referencia)",
        "short": "Homofonía clara y cómoda",
        "description": "Conducción vocal cómoda y letra alineada en todas las cuerdas; ideal como base segura o ensayo rápido.",
    },
    "antifonal": {
        "id": "antifonal",
        "label": "Respuesta antifonal (pregunta / respuesta)",
        "short": "Diálogo entre bloques + ecos",
        "description": "Alternancia entre bloques (p. ej. graves contra agudas) con respuestas y cierre en tutti.",
    },
    "rotatoria_colchon": {
        "id": "rotatoria_colchon",
        "label": "Melodía rotatoria + colchón (mm / oooh)",
        "short": "Cambia la cuerda líder por sección",
        "description": "La melodía rota de cuerda según la sección mientras el resto sostiene colchones en bocca chiusa o calla para dar impacto.",
    },
    "contramelodia_imitacion": {
        "id": "contramelodia_imitacion",
        "label": "Contramelodía y entradas escalonadas",
        "short": "Entradas imitativas + contracanto",
        "description": "Entradas escalonadas al inicio de sección y contramelodía cantable en los descansos o notas largas de la melodía.",
    },
    "ostinato_ritmico": {
        "id": "ostinato_ritmico",
        "label": "Polifonía rítmica / ostinato",
        "short": "Pulso rítmico grave + clímax abierto",
        "description": "Base rítmica repetitiva en las voces graves mientras la melodía flota encima y abre en el clímax.",
    },
}


def list_creative_options() -> dict[str, Any]:
    return {
        "templates": [t.to_dict() for t in VOICE_TEMPLATES.values()],
        "movement_levels": list(MOVEMENT_LEVELS.values()),
        "variants": list(CREATIVE_VARIANTS.values()),
    }


def _midi_label(m: int) -> str:
    p = pitch.Pitch(midi=int(m))
    return p.nameWithOctave


def _build_clef(clef_kind: str) -> clef.Clef:
    if clef_kind == "treble8vb":
        return clef.Treble8vbClef()
    if clef_kind == "bass":
        return clef.BassClef()
    return clef.TrebleClef()


def _detect_sections(measures_count: int, melody_measures: list[stream.Measure]) -> list[dict[str, Any]]:
    """Segmenta la obra en un guion dramático de secciones musicales.

    Detecta silencios de frase y proporciones formales típicas (Intro / Estrofa / Estribillo /
    Puente / Clímax-Coda) para que el arreglo tenga arco narrativo y no sea plano.
    """
    n = max(1, measures_count)
    if n <= 6:
        return [
            {"index": 0, "name": "Exposición", "role": "verse", "start_measure": 1, "end_measure": max(1, n // 2)},
            {"index": 1, "name": "Cierre / Clímax", "role": "climax", "start_measure": max(1, n // 2) + 1, "end_measure": n},
        ] if n >= 2 else [
            {"index": 0, "name": "Tema único", "role": "climax", "start_measure": 1, "end_measure": 1},
        ]

    # Detectar posible introducción sin voz al principio
    intro_end = 0
    for idx, m in enumerate(melody_measures[: min(8, n // 3)]):
        has_note = any(True for _ in m.recurse().notes)
        if not has_note:
            intro_end = idx + 1
        else:
            break

    sections: list[dict[str, Any]] = []
    cur = 1
    if intro_end >= 2:
        sections.append({
            "index": len(sections),
            "name": "Introducción",
            "role": "intro",
            "start_measure": 1,
            "end_measure": intro_end,
        })
        cur = intro_end + 1

    rem = n - cur + 1
    # Dividir el cuerpo en 3, 4 o 5 secciones de ~4–8 compases
    if rem <= 12:
        splits = [rem // 2, rem - rem // 2]
        roles = [("Estrofa", "verse"), ("Estribillo / Final", "climax")]
    elif rem <= 24:
        q = max(4, rem // 3)
        splits = [q, q, rem - 2 * q]
        roles = [("Estrofa 1", "verse"), ("Puente / Desarrollo", "bridge"), ("Estribillo final", "climax")]
    else:
        q = max(4, rem // 4)
        splits = [q, q, q, rem - 3 * q]
        roles = [
            ("Estrofa 1", "verse"),
            ("Estribillo 1", "chorus"),
            ("Puente / Contraste", "bridge"),
            ("Clímax y Coda", "climax"),
        ]

    for (sec_name, sec_role), length in zip(roles, splits, strict=False):
        if length <= 0:
            continue
        end_m = min(n, cur + length - 1)
        sections.append({
            "index": len(sections),
            "name": sec_name,
            "role": sec_role,
            "start_measure": cur,
            "end_measure": end_m,
        })
        cur = end_m + 1

    if sections and sections[-1]["end_measure"] < n:
        sections[-1]["end_measure"] = n
    return sections


def _pick_melody_and_accomp(score: stream.Score) -> tuple[stream.Part, list[stream.Part]]:
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene ninguna parte musical.")
    # Preferir parte con letra o melodía más alta monofónica
    scored: list[tuple[float, int, stream.Part]] = []
    for idx, p in enumerate(parts):
        notes_list = list(p.recurse().notes)
        lyrics_cnt = sum(1 for n in notes_list if getattr(n, "lyrics", None))
        chords_cnt = sum(1 for n in notes_list if isinstance(n, chord.Chord))
        midis = [
            int(n.pitch.midi) if isinstance(n, note.Note) else max(int(pp.midi) for pp in n.pitches)
            for n in notes_list
        ]
        avg_midi = sum(midis) / len(midis) if midis else 60.0
        # Penalizar partes que son puramente acordes (piano) frente a voz con letra
        sc = lyrics_cnt * 5.0 + avg_midi * 0.2 - chords_cnt * 1.5 - idx * 0.5
        scored.append((sc, idx, p))
    scored.sort(key=lambda t: t[0], reverse=True)
    melody = scored[0][2]
    others = [p for p in parts if p is not melody]
    return melody, others


def diagnose_score(input_xml: Path | str) -> dict[str, Any]:
    """Paso 1: diagnóstico musical rápido de un .mxl / .musicxml."""
    score = converter.parse(str(input_xml))
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene partes.")

    try:
        detected_key = score.analyze("key")
    except Exception:
        detected_key = key.Key("C")

    ts_list = list(score.recurse().getElementsByClass(meter.TimeSignature))
    time_sig = ts_list[0].ratioString if ts_list else "4/4"

    melody_part, _ = _pick_melody_and_accomp(score)
    mel_measures = list(melody_part.getElementsByClass(stream.Measure))
    measures_count = len(mel_measures)

    parts_info: list[dict[str, Any]] = []
    total_lyrics = 0
    for idx, p in enumerate(parts):
        midis: list[int] = []
        p_lyrics = 0
        for el in p.recurse().notes:
            if getattr(el, "lyrics", None):
                p_lyrics += 1
            if isinstance(el, note.Note):
                midis.append(int(el.pitch.midi))
            elif isinstance(el, chord.Chord):
                midis.extend(int(pp.midi) for pp in el.pitches)
        total_lyrics += p_lyrics
        parts_info.append({
            "index": idx,
            "name": p.partName or f"Parte {idx + 1}",
            "notes_count": len(midis),
            "lyrics_count": p_lyrics,
            "min_pitch": _midi_label(min(midis)) if midis else None,
            "max_pitch": _midi_label(max(midis)) if midis else None,
        })

    sections = _detect_sections(measures_count, mel_measures)
    title = ""
    if score.metadata:
        title = str(score.metadata.title or score.metadata.movementName or "").strip()

    return {
        "title": title or Path(input_xml).stem,
        "detected_key": str(detected_key),
        "time_signature": time_sig,
        "measures_count": measures_count,
        "parts_count": len(parts),
        "parts": parts_info,
        "has_lyrics": total_lyrics > 0,
        "lyrics_count": total_lyrics,
        "sections": sections,
    }


def _fit_pitch_to_voice(
    target_pc: int,
    spec: VoiceSpec,
    *,
    prev_midi: int | None,
    upper_bound: int | None = None,
    lower_bound: int | None = None,
) -> int:
    """Elige la altura MIDI con clase de altura `target_pc` más cómoda y cercana a `prev_midi`."""
    candidates: list[int] = []
    lo = max(spec.hard_min, lower_bound if lower_bound is not None else spec.hard_min)
    hi = min(spec.hard_max, upper_bound if upper_bound is not None else spec.hard_max)
    if lo > hi:
        lo, hi = spec.hard_min, spec.hard_max

    for m in range(lo, hi + 1):
        if m % 12 == target_pc % 12:
            candidates.append(m)
    if not candidates:
        # Relajar cotas de cruce antes que salir del rango absoluto
        for m in range(spec.hard_min, spec.hard_max + 1):
            if m % 12 == target_pc % 12:
                candidates.append(m)
    if not candidates:
        return (spec.comfort_min + spec.comfort_max) // 2

    center = (spec.comfort_min + spec.comfort_max) / 2.0

    def _cost(m: int) -> float:
        c = 0.0
        if m < spec.comfort_min:
            c += (spec.comfort_min - m) * 3.5
        elif m > spec.comfort_max:
            c += (m - spec.comfort_max) * 3.5
        if prev_midi is not None:
            leap = abs(m - prev_midi)
            c += leap * 0.9
            if leap > 7:
                c += (leap - 7) * 2.5
            if leap == 6:  # tritono
                c += 5.0
        else:
            c += abs(m - center) * 0.4
        return c

    return min(candidates, key=_cost)


def _fit_melody_to_voice(midi_val: int, spec: VoiceSpec) -> int:
    """Transporta por octavas una nota de la melodía para que encaje cómodamente en `spec`."""
    best = midi_val
    center = (spec.comfort_min + spec.comfort_max) / 2.0
    best_cost = 1e9
    for oct_shift in (-24, -12, 0, 12, 24):
        cand = midi_val + oct_shift
        cost = abs(cand - center) * 0.15
        if cand < spec.comfort_min:
            cost += (spec.comfort_min - cand) * 4.0
        elif cand > spec.comfort_max:
            cost += (cand - spec.comfort_max) * 4.0
        if cand < spec.hard_min or cand > spec.hard_max:
            cost += 60.0
        if cost < best_cost:
            best_cost = cost
            best = cand
    return best


def _extract_measure_harmony(
    mel_measures: list[stream.Measure],
    accomp_parts: list[stream.Part],
    score_key: key.Key,
    sections: list[dict[str, Any]],
) -> list[tuple[set[int], int, int]]:
    """Calcula `(chord_pcs, bass_pc, deg_idx)` por compás con cadencias en finales de sección."""
    triads = _diatonic_triads(score_key)
    accomp_measures_list = [list(p.getElementsByClass(stream.Measure)) for p in accomp_parts]
    section_ends = {int(s["end_measure"]) for s in sections}
    n = len(mel_measures)
    harmony: list[tuple[set[int], int, int]] = []
    prev_deg: int | None = None

    for i, m in enumerate(mel_measures):
        m_num = i + 1
        span_notes: list[tuple[float, float, int]] = []
        for el in m.recurse().notes:
            ql = float(el.duration.quarterLength)
            off = float(el.offset)
            if isinstance(el, note.Note):
                span_notes.append((off, ql, int(el.pitch.midi)))
            elif isinstance(el, chord.Chord):
                span_notes.append((off, ql, max(int(p.midi) for p in el.pitches)))

        extra_pcs: set[int] = set()
        for ams in accomp_measures_list:
            if i < len(ams):
                for mp in _pitches_at_offset(ams[i], 0.0):
                    extra_pcs.add(mp % 12)

        cadence_role: str | None = None
        if m_num in section_ends or m_num == n:
            cadence_role = "tonic"
        elif (m_num + 1) in section_ends or m_num == n - 1:
            cadence_role = "dominant"

        pcs, bass_pc, deg_idx = pick_chord_for_span(
            span_notes,
            triads,
            prev_deg_idx=prev_deg,
            cadence_role=cadence_role,
            extra_pcs=extra_pcs or None,
        )
        harmony.append((pcs, bass_pc, deg_idx))
        prev_deg = deg_idx

    return harmony


def _section_for_measure(m_num: int, sections: list[dict[str, Any]]) -> dict[str, Any]:
    for s in sections:
        if int(s["start_measure"]) <= m_num <= int(s["end_measure"]):
            return s
    return sections[-1]


def _copy_melody_measure(
    src_m: stream.Measure,
    spec: VoiceSpec,
    score_key: key.Key,
    *,
    keep_lyrics: bool = True,
    fallback_syllable: str | None = None,
) -> stream.Measure:
    """Copia la melodía adaptada por octavas a la tesitura de `spec`."""
    out = stream.Measure(number=src_m.number)
    first_note = True
    for el in src_m.notesAndRests:
        ql = float(el.duration.quarterLength)
        if ql <= 0:
            continue
        if isinstance(el, note.Rest):
            out.append(note.Rest(quarterLength=ql))
        elif isinstance(el, note.Note):
            m_val = _fit_melody_to_voice(int(el.pitch.midi), spec)
            nn = _midi_to_note(m_val, ql, score_key)
            if keep_lyrics and el.lyrics:
                for lyr in el.lyrics:
                    nn.lyrics.append(deepcopy(lyr))
            elif fallback_syllable and first_note:
                nn.lyric = fallback_syllable
            first_note = False
            out.append(nn)
        elif isinstance(el, chord.Chord):
            top = max(int(p.midi) for p in el.pitches)
            m_val = _fit_melody_to_voice(top, spec)
            nn = _midi_to_note(m_val, ql, score_key)
            if keep_lyrics and el.lyrics:
                for lyr in el.lyrics:
                    nn.lyrics.append(deepcopy(lyr))
            elif fallback_syllable and first_note:
                nn.lyric = fallback_syllable
            first_note = False
            out.append(nn)
    if len(out.notesAndRests) == 0:
        out.append(note.Rest(quarterLength=max(1.0, float(src_m.barDuration.quarterLength))))
    return out


def _assign_chord_pitches(
    chord_pcs: set[int],
    bass_pc: int,
    specs: list[VoiceSpec],
    prev_midis: dict[str, int],
    *,
    fixed_pitches: dict[str, int] | None = None,
) -> dict[str, int]:
    """Distribuye las notas del acorde entre `specs` (de grave a agudo) sin cruces."""
    fixed = dict(fixed_pitches or {})
    ordered_pcs = [bass_pc] + [pc for pc in sorted(chord_pcs) if pc != bass_pc]
    if not ordered_pcs:
        ordered_pcs = [0, 4, 7]

    result: dict[str, int] = dict(fixed)
    # Asignar de abajo hacia arriba para respetar fundamental en el bajo y evitar cruces
    specs_bottom_up = list(reversed(specs))
    used_pcs: set[int] = {m % 12 for m in fixed.values()}
    cur_lower: int | None = None

    for idx, sp in enumerate(specs_bottom_up):
        if sp.id in fixed:
            cur_lower = fixed[sp.id]
            continue
        if idx == 0:
            target_pc = bass_pc
        else:
            missing = [pc for pc in ordered_pcs if pc not in used_pcs]
            target_pc = missing[0] if missing else ordered_pcs[idx % len(ordered_pcs)]

        # Cota superior si hay una voz fija por encima
        upper_bound: int | None = None
        for higher_sp in specs_bottom_up[idx + 1 :]:
            if higher_sp.id in fixed:
                upper_bound = fixed[higher_sp.id]
                break

        chosen = _fit_pitch_to_voice(
            target_pc,
            sp,
            prev_midi=prev_midis.get(sp.id),
            upper_bound=upper_bound,
            lower_bound=cur_lower,
        )
        result[sp.id] = chosen
        used_pcs.add(chosen % 12)
        cur_lower = chosen

    return result


def _make_pad_measure(
    m_num: int,
    bar_ql: float,
    midi_val: int,
    score_key: key.Key,
    *,
    syllable: str | None = None,
    split_beats: bool = False,
) -> stream.Measure:
    m = stream.Measure(number=m_num)
    if split_beats and bar_ql >= 2.0:
        half = bar_ql / 2.0
        n1 = _midi_to_note(midi_val, half, score_key)
        if syllable:
            n1.lyric = syllable
        n2 = _midi_to_note(midi_val, bar_ql - half, score_key)
        m.append(n1)
        m.append(n2)
    else:
        n1 = _midi_to_note(midi_val, bar_ql, score_key)
        if syllable:
            n1.lyric = syllable
        m.append(n1)
    return m


def _make_ostinato_measure(
    m_num: int,
    bar_ql: float,
    root_midi: int,
    fifth_midi: int,
    score_key: key.Key,
    *,
    movement_level: str,
    syllable: str | None = None,
) -> stream.Measure:
    """Patrón rítmico coral cantable en voz grave (pulso de negras o alternancia tónica-quinta)."""
    m = stream.Measure(number=m_num)
    step = 1.0 if movement_level != "sobrio" else max(1.0, bar_ql / 2.0)
    rem = bar_ql
    idx = 0
    while rem > 0.05:
        dur = min(step, rem)
        # En contrapuntístico/dinámico alterna raíz y quinta o silencio ligero en el último pulso
        if movement_level == "contrapuntistico" and idx % 2 == 1 and rem <= step + 0.05 and bar_ql >= 3.0:
            m.append(note.Rest(quarterLength=dur))
        else:
            p_midi = root_midi if idx % 2 == 0 else fifth_midi
            nn = _midi_to_note(p_midi, dur, score_key)
            if idx == 0 and syllable:
                nn.lyric = syllable
            m.append(nn)
        rem -= dur
        idx += 1
    return m


def _make_countermelody_measure(
    m_num: int,
    bar_ql: float,
    chord_pcs: set[int],
    spec: VoiceSpec,
    prev_midi: int | None,
    score_key: key.Key,
    *,
    melody_is_resting_or_long: bool,
    scale_pcs: list[int],
    syllable: str | None = None,
) -> tuple[stream.Measure, int]:
    """Línea secundaria cantable por grados conjuntos cuando la melodía deja espacio."""
    m = stream.Measure(number=m_num)
    ordered = sorted(chord_pcs) or [0, 4, 7]
    start_midi = _fit_pitch_to_voice(ordered[min(1, len(ordered) - 1)], spec, prev_midi=prev_midi)

    if not melody_is_resting_or_long or bar_ql < 2.0:
        nn = _midi_to_note(start_midi, bar_ql, score_key)
        if syllable:
            nn.lyric = syllable
        m.append(nn)
        return m, start_midi

    # Dibujar 3 o 4 notas por grado conjunto diatónico hacia la siguiente nota del acorde
    beat_durs = [bar_ql / 2.0, bar_ql / 4.0, bar_ql - (bar_ql / 2.0 + bar_ql / 4.0)]
    cur = start_midi
    last_midi = cur
    for idx, dur in enumerate(beat_durs):
        if dur <= 0.05:
            continue
        if idx > 0:
            # Paso diatónico ascendente o descendente dentro del rango cómodo
            direction = 1 if (cur + 2) <= spec.comfort_max else -1
            step_cand = cur + direction
            while (step_cand % 12) not in scale_pcs and abs(step_cand - cur) < 4:
                step_cand += direction
            cur = max(spec.comfort_min, min(spec.comfort_max, step_cand))
        nn = _midi_to_note(cur, dur, score_key)
        if idx == 0 and syllable:
            nn.lyric = syllable
        m.append(nn)
        last_midi = cur
    return m, last_midi


def _evaluate_ergonomics(
    score: stream.Score,
    template: VoiceTemplate,
) -> dict[str, Any]:
    """Evalúa tesituras cómodas, saltos bruscos y cruces, y marca compases revisables."""
    total_notes = 0
    comfort_notes = 0
    awkward_leaps = 0
    voice_crossings = 0
    review_measures: set[int] = set()

    parts = list(score.parts)
    per_part_measures = [list(p.getElementsByClass(stream.Measure)) for p in parts]
    max_m = max((len(ms) for ms in per_part_measures), default=0)

    for p_idx, spec in enumerate(template.voices):
        if p_idx >= len(parts):
            continue
        prev_m: int | None = None
        for m_idx, meas in enumerate(per_part_measures[p_idx]):
            m_num = meas.number or (m_idx + 1)
            for el in meas.recurse().notes:
                if not isinstance(el, note.Note):
                    continue
                mv = int(el.pitch.midi)
                total_notes += 1
                if spec.comfort_min <= mv <= spec.comfort_max:
                    comfort_notes += 1
                elif mv < spec.hard_min or mv > spec.hard_max:
                    review_measures.add(int(m_num))
                if prev_m is not None:
                    leap = abs(mv - prev_m)
                    if leap >= 10 or leap == 6:
                        awkward_leaps += 1
                        review_measures.add(int(m_num))
                prev_m = mv

    # Cruces entre cuerdas adyacentes en el tiempo 1 de cada compás
    for m_idx in range(max_m):
        pitches_at_bar: list[int | None] = []
        for p_idx in range(len(parts)):
            if m_idx < len(per_part_measures[p_idx]):
                ns = [el for el in per_part_measures[p_idx][m_idx].recurse().notes if isinstance(el, note.Note)]
                pitches_at_bar.append(int(ns[0].pitch.midi) if ns else None)
            else:
                pitches_at_bar.append(None)
        for a, b in zip(pitches_at_bar, pitches_at_bar[1:], strict=False):
            if a is not None and b is not None and a < b - 2:
                voice_crossings += 1
                review_measures.add(m_idx + 1)

    comfort_pct = round((comfort_notes / total_notes) * 100.0, 1) if total_notes else 100.0
    penalty = (100.0 - comfort_pct) * 0.7 + awkward_leaps * 2.5 + voice_crossings * 3.0
    ergo_score = max(40, min(100, round(100.0 - penalty)))

    # Marcar discretamente en la primera parte los compases revisables (máximo 8 para no saturar)
    sorted_rev = sorted(review_measures)[:8]
    if parts and sorted_rev:
        top_measures = per_part_measures[0]
        for rev_m in sorted_rev:
            if 1 <= rev_m <= len(top_measures):
                top_measures[rev_m - 1].insert(0.0, expressions.TextExpression("[Rev]"))

    return {
        "ergonomics_score": ergo_score,
        "comfort_pct": comfort_pct,
        "awkward_leaps": awkward_leaps,
        "voice_crossings": voice_crossings,
        "review_measures": sorted_rev,
    }


def _generate_single_variant(
    base_score: stream.Score,
    *,
    template: VoiceTemplate,
    variant_id: str,
    movement_level: str,
    transpose_semitones: int,
    out_path: Path,
    base_title: str,
) -> dict[str, Any]:
    """Construye una variante creativa completa y escribe su MusicXML con trazabilidad."""
    work_score = deepcopy(base_score)
    if transpose_semitones != 0:
        work_score = work_score.transpose(interval.Interval(transpose_semitones))

    try:
        score_key = work_score.analyze("key")
    except Exception:
        score_key = key.Key("C")
    scale_pcs = [p.pitchClass for p in score_key.getPitches()[:7]]

    melody_part, accomp_parts = _pick_melody_and_accomp(work_score)
    mel_measures = list(melody_part.getElementsByClass(stream.Measure))
    ts_list = list(work_score.recurse().getElementsByClass(meter.TimeSignature))
    base_ts = ts_list[0] if ts_list else meter.TimeSignature("4/4")

    sections = _detect_sections(len(mel_measures), mel_measures)
    harmony = _extract_measure_harmony(mel_measures, accomp_parts, score_key, sections)
    variant_meta = CREATIVE_VARIANTS[variant_id]

    out_score = stream.Score()
    out_score.metadata = metadata.Metadata()
    out_score.metadata.title = f"{base_title} — {variant_meta['label']}"
    out_score.metadata.composer = (
        f"Arreglo {template.label} ({variant_id}, {movement_level}) · OSAP"
    )

    out_parts: dict[str, stream.Part] = {}
    for spec in template.voices:
        p = stream.Part(id=spec.id)
        p.partName = spec.name
        p.partAbbreviation = spec.abbr
        p.insert(0.0, instrument.Choir())
        out_parts[spec.id] = p

    prev_midis: dict[str, int] = {}
    section_starts = {int(s["start_measure"]): s for s in sections}
    section_plan: list[dict[str, Any]] = []
    specs = list(template.voices)
    high_specs = [s for s in specs if s.group == "high"] or specs[:1]
    low_specs = [s for s in specs if s.group == "low"] or specs[1:] or specs[:1]

    for m_idx, src_m in enumerate(mel_measures):
        m_num = m_idx + 1
        bar_ql = max(1.0, float(src_m.barDuration.quarterLength or base_ts.barDuration.quarterLength))
        chord_pcs, bass_pc, _deg = harmony[m_idx]
        sec = _section_for_measure(m_num, sections)
        sec_idx = int(sec["index"])
        sec_role = str(sec["role"])
        sec_offset = m_num - int(sec["start_measure"])

        mel_notes = [el for el in src_m.recurse().notes if isinstance(el, (note.Note, chord.Chord))]
        mel_is_rest = len(mel_notes) == 0
        mel_long = len(mel_notes) <= 1

        # Determinar rol de cada voz en este compás según la variante creativa
        leader_spec: VoiceSpec = specs[0]
        active_ids: set[str] = {s.id for s in specs}
        texture_tag = "Tutti"

        if variant_id == "bloque_limpio":
            leader_spec = specs[0]
            texture_tag = "Bloque coral"
        elif variant_id == "antifonal":
            if sec_role == "climax":
                active_ids = {s.id for s in specs}
                leader_spec = specs[0]
                texture_tag = "Tutti clímax"
            else:
                # Pregunta (2 compases graves) / Respuesta (2 compases agudas)
                phrase_block = (sec_offset // 2) % 2
                if phrase_block == 0:
                    active_ids = {s.id for s in low_specs}
                    leader_spec = low_specs[0]
                    texture_tag = "Pregunta (graves)"
                else:
                    active_ids = {s.id for s in high_specs}
                    leader_spec = high_specs[0]
                    texture_tag = "Respuesta (agudas)"
        elif variant_id == "rotatoria_colchon":
            # Rotar melodía por sección entre las cuerdas disponibles
            rot_order = [specs[min(1, len(specs) - 1)], specs[0], specs[-1], specs[0]]
            leader_spec = rot_order[sec_idx % len(rot_order)]
            if sec_role == "intro":
                active_ids = {specs[-1].id}
                texture_tag = "Pedal intro"
            elif sec_role == "verse":
                # Solo líder + 1 o 2 voces en colchón (silencio en el resto)
                pad_peers = [s.id for s in specs if s.id != leader_spec.id][: max(1, len(specs) - 2)]
                active_ids = {leader_spec.id, *pad_peers}
                texture_tag = f"Melodía {leader_spec.abbr} + colchón mm"
            elif sec_role == "bridge":
                active_ids = {s.id for s in specs}
                texture_tag = f"Melodía {leader_spec.abbr} + oooh"
            else:
                active_ids = {s.id for s in specs}
                texture_tag = "Clímax abierto"
        elif variant_id == "contramelodia_imitacion":
            leader_spec = specs[0]
            if sec_role in ("verse", "bridge") and sec_offset < len(specs) - 1:
                # Entradas escalonadas (de grave a agudo o de líder hacia abajo)
                entering = specs[: min(len(specs), sec_offset + 2)]
                active_ids = {s.id for s in entering}
                texture_tag = "Entradas escalonadas"
            else:
                active_ids = {s.id for s in specs}
                texture_tag = "Melodía + contramelodía"
        elif variant_id == "ostinato_ritmico":
            leader_spec = specs[0]
            if sec_role == "intro":
                active_ids = {low_specs[-1].id}
                texture_tag = "Ostinato inicial"
            elif sec_role == "climax":
                active_ids = {s.id for s in specs}
                texture_tag = "Ostinato + clímax tutti"
            else:
                active_ids = {specs[0].id, *{s.id for s in low_specs}}
                texture_tag = "Melodía + ostinato grave"

        if m_num in section_starts:
            section_plan.append({
                "section": sec["name"],
                "measures": f"{sec['start_measure']}–{sec['end_measure']}",
                "texture": texture_tag,
                "leader": leader_spec.name,
            })

        # Construir el compás para cada cuerda
        # 1) Si el compás de melodía tiene altura principal, fijar líder para el reparto armónico
        fixed_pitches: dict[str, int] = {}
        if not mel_is_rest:
            first_mel = mel_notes[0]
            raw_midi = (
                int(first_mel.pitch.midi)
                if isinstance(first_mel, note.Note)
                else max(int(p.midi) for p in first_mel.pitches)
            )
            fixed_pitches[leader_spec.id] = _fit_melody_to_voice(raw_midi, leader_spec)

        chord_voicing = _assign_chord_pitches(
            chord_pcs,
            bass_pc,
            specs,
            prev_midis,
            fixed_pitches=fixed_pitches,
        )

        # Seleccionar cuerda de contramelodía (la segunda voz más aguda o tenor)
        counter_spec = specs[min(2, len(specs) - 1)] if len(specs) >= 3 else specs[-1]

        for s_idx, spec in enumerate(specs):
            if spec.id not in active_ids:
                meas = stream.Measure(number=m_num)
                meas.append(note.Rest(quarterLength=bar_ql))
            elif spec.id == leader_spec.id and variant_id != "unison_octaves":
                meas = _copy_melody_measure(src_m, spec, score_key, keep_lyrics=True)
            elif template.id == "unison_octaves":
                meas = _copy_melody_measure(src_m, spec, score_key, keep_lyrics=(s_idx == 0))
            elif variant_id == "bloque_limpio":
                # Acompañar con el mismo ritmo que la melodía (homofonía en bloque)
                meas = stream.Measure(number=m_num)
                v_midi = chord_voicing[spec.id]
                for el in src_m.notesAndRests:
                    ql = float(el.duration.quarterLength)
                    if ql <= 0:
                        continue
                    if isinstance(el, note.Rest):
                        meas.append(note.Rest(quarterLength=ql))
                    else:
                        nn = _midi_to_note(v_midi, ql, score_key)
                        if getattr(el, "lyrics", None):
                            for lyr in el.lyrics:
                                nn.lyrics.append(deepcopy(lyr))
                        meas.append(nn)
                if len(meas.notesAndRests) == 0:
                    meas.append(note.Rest(quarterLength=bar_ql))
            elif variant_id == "antifonal":
                v_midi = chord_voicing[spec.id]
                meas = _make_pad_measure(
                    m_num,
                    bar_ql,
                    v_midi,
                    score_key,
                    syllable="oooh" if sec_role != "climax" and m_num in section_starts else None,
                    split_beats=(movement_level != "sobrio"),
                )
            elif variant_id == "rotatoria_colchon":
                v_midi = chord_voicing[spec.id]
                pad_syl = "mm" if sec_role == "verse" else ("oooh" if sec_role == "bridge" else "aah")
                meas = _make_pad_measure(
                    m_num,
                    bar_ql,
                    v_midi,
                    score_key,
                    syllable=pad_syl if (m_num in section_starts or sec_offset % 4 == 0) else None,
                    split_beats=(movement_level == "contrapuntistico"),
                )
            elif variant_id == "contramelodia_imitacion" and spec.id == counter_spec.id:
                meas, last_cm = _make_countermelody_measure(
                    m_num,
                    bar_ql,
                    chord_pcs,
                    spec,
                    prev_midis.get(spec.id),
                    score_key,
                    melody_is_resting_or_long=(mel_long or movement_level == "contrapuntistico"),
                    scale_pcs=scale_pcs,
                    syllable="aah" if (m_num in section_starts or sec_offset % 4 == 0) else None,
                )
                chord_voicing[spec.id] = last_cm
            elif variant_id == "ostinato_ritmico" and spec in low_specs:
                root_m = chord_voicing[spec.id]
                fifth_pc = (bass_pc + 7) % 12
                fifth_m = _fit_pitch_to_voice(fifth_pc, spec, prev_midi=root_m)
                meas = _make_ostinato_measure(
                    m_num,
                    bar_ql,
                    root_m,
                    fifth_m,
                    score_key,
                    movement_level=movement_level,
                    syllable="dum" if (m_num in section_starts or sec_offset % 4 == 0) else None,
                )
            else:
                v_midi = chord_voicing[spec.id]
                meas = _make_pad_measure(
                    m_num,
                    bar_ql,
                    v_midi,
                    score_key,
                    syllable="aah" if m_num in section_starts else None,
                    split_beats=(movement_level == "dinamico" and sec_role == "climax"),
                )

            if m_num == 1:
                meas.insert(0.0, _build_clef(spec.clef_kind))
                meas.insert(0.0, deepcopy(score_key))
                meas.insert(0.0, deepcopy(base_ts))
            if s_idx == 0 and m_num in section_starts:
                meas.insert(0.0, expressions.RehearsalMark(f"{sec['name']} · {texture_tag}"))

            out_parts[spec.id].append(meas)
            prev_midis[spec.id] = chord_voicing[spec.id]

    for spec in specs:
        out_score.insert(0.0, out_parts[spec.id])

    ergo = _evaluate_ergonomics(out_score, template)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_score.write("musicxml", fp=str(out_path))
    _postprocess_musicxml_layout(
        out_path,
        title=f"{base_title} — {variant_meta['label']}",
        subtitle=f"{template.label} · {movement_level}",
        composer=f"Arreglo {template.label} ({variant_id}) · OSAP",
        max_staves=len(specs),
        hidden_measures_by_part_idx={},
        shown_measures_by_part_idx={},
    )

    return {
        "variant_id": variant_id,
        "label": variant_meta["label"],
        "short": variant_meta["short"],
        "description": variant_meta["description"],
        "template_id": template.id,
        "template_label": template.label,
        "voices_count": template.voices_count,
        "movement_level": movement_level,
        "detected_key": str(score_key),
        "measures_count": len(mel_measures),
        "parts_count": len(specs),
        "parts": [s.name for s in specs],
        "section_plan": section_plan,
        "ergonomics": ergo,
        "out_xml": str(out_path),
    }


def generate_creative_proposals(
    input_xml: Path | str,
    out_dir: Path | str,
    *,
    template_id: str = "4v_satb",
    movement_level: str = "dinamico",
    transpose_semitones: int = 0,
    variant_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Genera 3–5 propuestas corales creativas en paralelo para una partitura."""
    template = VOICE_TEMPLATES.get(template_id)
    if template is None:
        raise ValueError(f"Plantilla desconocida: {template_id}")
    if movement_level not in MOVEMENT_LEVELS:
        movement_level = "dinamico"

    chosen_variants = [v for v in (variant_ids or list(CREATIVE_VARIANTS.keys())) if v in CREATIVE_VARIANTS]
    if not chosen_variants:
        chosen_variants = ["bloque_limpio", "antifonal", "rotatoria_colchon"]

    in_path = Path(input_xml)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    diagnosis = diagnose_score(in_path)
    base_score = converter.parse(str(in_path))
    base_title = str(diagnosis.get("title") or in_path.stem)

    def _run_one(vid: str) -> dict[str, Any]:
        out_xml = out_root / f"{in_path.stem}_{template.id}_{vid}.musicxml"
        return _generate_single_variant(
            base_score,
            template=template,
            variant_id=vid,
            movement_level=movement_level,
            transpose_semitones=int(transpose_semitones),
            out_path=out_xml,
            base_title=base_title,
        )

    proposals: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(chosen_variants))) as pool:
        futures = [pool.submit(_run_one, vid) for vid in chosen_variants]
        for fut in futures:
            proposals.append(fut.result())

    return {
        "diagnosis": diagnosis,
        "template": template.to_dict(),
        "movement_level": movement_level,
        "transpose_semitones": int(transpose_semitones),
        "proposals": proposals,
    }
