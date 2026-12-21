"""Revisión musical inteligente de partituras MusicXML (`.musicxml` / `.mxl`).

Evalúa 4 capas pensadas específicamente para música coral (SATB, SSA, TTBB) e instrumental,
respetando silencios de voces inactivas, solos, entradas imitativas y anacrusas:
1. Integridad rítmica y estructural (duración de compás, anacrusa, alineación entre partes, ligaduras rotas).
2. Tesitura y cantabilidad por cuerda (rango cómodo/extremo, saltos > 8ª, cruces de voces activas).
3. Armonía práctica sobre voces simultáneamente activas (choques de alteración, 2ªs menores crudas,
   y opcionalmente contrapunto clásico de 5ªs y 8ªs paralelas).
4. Letra coral y consistencia de repeticiones.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from music21 import chord, converter, meter, note, pitch, tempo

# Rangos vocales MIDI: (extremo_bajo, comodo_bajo, comodo_alto, extremo_alto)
_VOICE_RANGES: dict[str, tuple[int, int, int, int]] = {
    "soprano": (57, 60, 79, 84),  # A3 .. C4-G5 .. C6
    "mezzosoprano": (55, 57, 76, 81),  # G3 .. A3-E5 .. A5
    "contralto": (52, 55, 72, 77),  # E3 .. G3-C5 .. F5
    "alto": (52, 55, 72, 77),
    "tenor": (45, 48, 67, 72),  # A2 .. C3-G4 .. C5
    "baritono": (41, 45, 64, 69),
    "bajo": (36, 40, 62, 67),  # C2 .. E2-D4 .. G4
    "bass": (36, 40, 62, 67),
}

# Orden vertical esperado para detección de cruces de voces (menor = más agudo)
_VOICE_ORDER: dict[str, int] = {
    "soprano": 1,
    "mezzosoprano": 2,
    "contralto": 3,
    "alto": 3,
    "tenor": 4,
    "baritono": 5,
    "bajo": 6,
    "bass": 6,
}


@dataclass
class ReviewFinding:
    severity: str  # "error" | "warning" | "suggestion"
    category: str  # "rhythm" | "structure" | "range" | "harmony" | "lyrics"
    measure: int
    part: str
    title: str
    detail: str


def _detect_voice_role(part_name: str) -> str | None:
    low = (part_name or "").lower()
    if any(k in low for k in ("piano", "teclado", "org", "pno", "acomp", "viol", "cello", "flaut", "clar", "tromp")):
        return None
    if "mezzo" in low or "mzs" in low:
        return "mezzosoprano"
    if "soprano" in low or low in ("s", "s.", "s1", "s2"):
        return "soprano"
    if "contralt" in low or "alto" in low or low in ("a", "a.", "c", "c.", "contr."):
        return "contralto"
    if "tenor" in low or low in ("t", "t.", "t1", "t2"):
        return "tenor"
    if "barit" in low or "barít" in low:
        return "baritono"
    if "bajo" in low or "bass" in low or "baix" in low or low in ("b", "b."):
        return "bajo"
    return None


def _midi_label(midi_val: int) -> str:
    return pitch.Pitch(midi=midi_val).nameWithOctave


def _expected_bar_ql(ts: meter.TimeSignature | None) -> float:
    if ts is None:
        return 4.0
    try:
        return float(ts.barDuration.quarterLength)
    except (AttributeError, ValueError):
        return 4.0


def _sounding_midi_at(part_events: list[tuple[float, float, int]], t: float) -> int | None:
    """Devuelve la nota MIDI que suena en el instante `t` (o None si la voz está en silencio)."""
    for start_ql, end_ql, midi_val in part_events:
        if start_ql <= t < end_ql - 1e-4:
            return midi_val
        if start_ql > t + 1e-4:
            break
    return None


def review_musicxml(
    xml_path: Path,
    *,
    classical_counterpoint: bool = False,
) -> dict[str, Any]:
    """Ejecuta la revisión musical completa sobre un MusicXML y devuelve resumen + hallazgos."""
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts) if hasattr(score, "parts") else [score]
    if not parts:
        raise ValueError("La partitura no contiene partes.")

    findings: list[ReviewFinding] = []
    parts_summary: list[dict[str, Any]] = []

    # Detectar tonalidad global, compás y tempo
    try:
        analyzed_key = score.analyze("key")
        key_str = f"{analyzed_key.tonic.name} {'mayor' if analyzed_key.mode == 'major' else 'menor'}"
    except Exception:  # noqa: BLE001
        key_str = "—"

    bpm = 88.0
    for mm in score.recurse().getElementsByClass(tempo.MetronomeMark):
        val = mm.getQuarterBPM()
        if val and 30.0 <= float(val) <= 220.0:
            bpm = float(val)
            break

    first_ts_obj = next(iter(score.recurse().getElementsByClass(meter.TimeSignature)), None)
    meter_str = first_ts_obj.ratioString if first_ts_obj is not None else "4/4"
    total_ql = max((float(p.highestTime) for p in parts), default=0.0)
    duration_s = round(total_ql * (60.0 / bpm), 1)

    # Recolectar eventos por parte para análisis vertical/armónico (solo voces activas)
    part_names: list[str] = []
    part_roles: list[str | None] = []
    part_events: list[list[tuple[float, float, int]]] = []
    part_measure_counts: list[int] = []
    measure_lyrics_flags: dict[int, list[tuple[str, bool, bool]]] = {}  # m_num -> [(part, has_notes, has_lyrics)]
    measure_pitches_by_step: dict[int, list[tuple[str, str, int]]] = {}  # m_num -> [(part, step, alter)]
    measure_start_offsets: list[tuple[float, int]] = []

    for p_idx, p in enumerate(parts):
        pname = str(p.partName or f"Parte {p_idx + 1}")
        role = _detect_voice_role(pname)
        part_names.append(pname)
        part_roles.append(role)

        measures = list(p.getElementsByClass("Measure"))
        part_measure_counts.append(len(measures))
        cur_ts: meter.TimeSignature | None = first_ts_obj

        midis_in_part: list[int] = []
        events: list[tuple[float, float, int]] = []
        prev_note_midi: int | None = None
        prev_tie_start_midi: int | None = None

        # Comprobar si el primer compás es anacrusa y el último es complementario
        first_bar_ql = float(measures[0].duration.quarterLength) if measures else 0.0
        last_bar_ql = float(measures[-1].duration.quarterLength) if len(measures) >= 2 else 0.0
        exp_first = _expected_bar_ql(measures[0].timeSignature if measures and measures[0].timeSignature else cur_ts)
        has_anacrusis = 0.0 < first_bar_ql < exp_first - 0.05

        for m_i, m in enumerate(measures):
            m_num = int(m.number) if isinstance(m.number, int) else m_i + 1
            if m.timeSignature is not None:
                cur_ts = m.timeSignature
            exp_ql = _expected_bar_ql(cur_ts)
            actual_ql = float(m.duration.quarterLength)
            m_offset = float(m.offset)
            if p_idx == 0:
                measure_start_offsets.append((m_offset, m_num))

            # 1. Integridad rítmica (respetando anacrusa inicial, compás final y silencios completos)
            is_first = m_i == 0
            is_last = m_i == len(measures) - 1
            complementary_last = is_last and has_anacrusis and abs((first_bar_ql + last_bar_ql) - exp_ql) <= 0.15
            if not (is_first and has_anacrusis) and not complementary_last and actual_ql > 0.0:
                diff_ql = actual_ql - exp_ql
                if abs(diff_ql) > 0.15:
                    kind_txt = "sobran" if diff_ql > 0 else "faltan"
                    findings.append(
                        ReviewFinding(
                            severity="error",
                            category="rhythm",
                            measure=m_num,
                            part=pname,
                            title="Duración de compás descuadrada",
                            detail=f"Suma {actual_ql:.2f} negras en compás {cur_ts.ratioString if cur_ts else '4/4'} "
                            f"(esperado {exp_ql:.2f}; {kind_txt} {abs(diff_ql):.2f} tiempos).",
                        )
                    )

            m_notes = list(m.recurse().notes)
            has_notes = len(m_notes) > 0
            has_lyrics = any(bool(getattr(el, "lyrics", None)) for el in m_notes)
            measure_lyrics_flags.setdefault(m_num, []).append((pname, has_notes, has_lyrics))

            for el in m_notes:
                el_off = m_offset + float(el.offset)
                el_dur = float(el.duration.quarterLength)
                if el_dur <= 0:
                    continue
                if isinstance(el, note.Note):
                    p_obj = el.pitch
                    m_val = int(p_obj.midi)
                    midis_in_part.append(m_val)
                    events.append((el_off, el_off + el_dur, m_val))
                    alt = int(p_obj.accidental.alter) if p_obj.accidental is not None else 0
                    measure_pitches_by_step.setdefault(m_num, []).append((pname, p_obj.step, alt))

                    # 1b. Ligaduras rotas (tie)
                    if prev_tie_start_midi is not None:
                        if m_val != prev_tie_start_midi:
                            findings.append(
                                ReviewFinding(
                                    severity="error",
                                    category="structure",
                                    measure=m_num,
                                    part=pname,
                                    title="Ligadura de prolongación entre notas distintas",
                                    detail=f"Una ligadura iniciada en {_midi_label(prev_tie_start_midi)} continúa en {_midi_label(m_val)}.",
                                )
                            )
                        if el.tie is None or el.tie.type == "stop":
                            prev_tie_start_midi = None
                    if el.tie is not None and el.tie.type in ("start", "continue"):
                        prev_tie_start_midi = m_val

                    # 2a. Tesitura vocal (solo si la parte es vocal conocida)
                    if role and role in _VOICE_RANGES:
                        ext_lo, comf_lo, comf_hi, ext_hi = _VOICE_RANGES[role]
                        if m_val < ext_lo or m_val > ext_hi:
                            findings.append(
                                ReviewFinding(
                                    severity="error",
                                    category="range",
                                    measure=m_num,
                                    part=pname,
                                    title="Nota fuera de tesitura extrema (posible error de octava)",
                                    detail=f"{_midi_label(m_val)} queda fuera del rango habitual de {pname} "
                                    f"({_midi_label(comf_lo)}–{_midi_label(comf_hi)}).",
                                )
                            )
                        elif m_val < comf_lo or m_val > comf_hi:
                            findings.append(
                                ReviewFinding(
                                    severity="suggestion",
                                    category="range",
                                    measure=m_num,
                                    part=pname,
                                    title="Nota en extremo de tesitura",
                                    detail=f"{_midi_label(m_val)} está en el límite de la zona cómoda de {pname} "
                                    f"({_midi_label(comf_lo)}–{_midi_label(comf_hi)}).",
                                )
                            )

                    # 2b. Saltos melódicos > 8ª en voces corales
                    if role and prev_note_midi is not None:
                        leap = abs(m_val - prev_note_midi)
                        if leap > 12:
                            findings.append(
                                ReviewFinding(
                                    severity="warning",
                                    category="range",
                                    measure=m_num,
                                    part=pname,
                                    title=f"Salto melódico de {leap} semitonos",
                                    detail=f"Salto desde {_midi_label(prev_note_midi)} hasta {_midi_label(m_val)} "
                                    "(> octava; revisa si hay un error de octava o clave).",
                                )
                            )
                    prev_note_midi = m_val
                elif isinstance(el, chord.Chord) and el.notes:
                    top_m = max(int(n_o.pitch.midi) for n_o in el.notes)
                    midis_in_part.append(top_m)
                    events.append((el_off, el_off + el_dur, top_m))
                    prev_note_midi = top_m

            # Si el compás fue silencio completo, reiniciar salto melódico
            if not has_notes:
                prev_note_midi = None

        events.sort(key=lambda x: x[0])
        part_events.append(events)
        parts_summary.append(
            {
                "part_index": p_idx + 1,
                "part_name": pname,
                "role": role or "instrument",
                "measures": len(measures),
                "min_note": _midi_label(min(midis_in_part)) if midis_in_part else "—",
                "max_note": _midi_label(max(midis_in_part)) if midis_in_part else "—",
            }
        )

    # 1c. Desalineación del número de compases entre partes
    if len(set(part_measure_counts)) > 1:
        findings.append(
            ReviewFinding(
                severity="error",
                category="structure",
                measure=1,
                part="Todas las partes",
                title="Número distinto de compases entre voces",
                detail="Conteo por parte: "
                + ", ".join(f"{n}={c}" for n, c in zip(part_names, part_measure_counts, strict=True))
                + ".",
            )
        )

    # 3a. Choques de alteración en el mismo compás (ej. Fa# en Soprano vs Fa natural en Alto)
    for m_num, entries in measure_pitches_by_step.items():
        by_step: dict[str, set[tuple[str, int]]] = {}
        for pname, step, alt in entries:
            by_step.setdefault(step, set()).add((pname, alt))
        for step, pairs in by_step.items():
            alters = {alt for _, alt in pairs}
            involved_parts = {pn for pn, _ in pairs}
            if len(alters) > 1 and len(involved_parts) >= 2:
                desc = ", ".join(f"{pn} ({step}{'+' if a > 0 else ''}{a if a != 0 else '♮'})" for pn, a in sorted(pairs))
                findings.append(
                    ReviewFinding(
                        severity="warning",
                        category="harmony",
                        measure=m_num,
                        part=" · ".join(sorted(involved_parts)),
                        title=f"Posible choque de alteración en {step}",
                        detail=f"Distintas alteraciones de {step} en el mismo compás: {desc}. Revisa si falta un sostenido o bemol.",
                    )
                )

    # 2c & 3b. Análisis vertical por ataques (SOLO evaluando voces activas en cada instante)
    all_onsets = sorted({round(ev[0], 3) for evs in part_events for ev in evs})
    prev_active: dict[int, int] = {}
    reported_crossings: set[tuple[int, int, int]] = set()
    reported_clashes: set[tuple[int, int, int]] = set()
    reported_parallels: set[tuple[int, int, int]] = set()

    def _measure_for_offset(off: float) -> int:
        m_res = 1
        for m_off, m_num in measure_start_offsets:
            if off >= m_off - 1e-3:
                m_res = m_num
            else:
                break
        return m_res

    for t in all_onsets:
        active: dict[int, int] = {}
        for idx, evs in enumerate(part_events):
            mv = _sounding_midi_at(evs, t)
            if mv is not None:
                active[idx] = mv

        if len(active) < 2:
            prev_active = active
            continue

        m_num = _measure_for_offset(t)
        active_idxs = sorted(active.keys())
        for i_pos in range(len(active_idxs)):
            for j_pos in range(i_pos + 1, len(active_idxs)):
                i_p, j_p = active_idxs[i_pos], active_idxs[j_pos]
                mi, mj = active[i_p], active[j_p]

                # Cruce de voces vocales (solo si ambas están sonando a la vez)
                ri, rj = part_roles[i_p], part_roles[j_p]
                if ri and rj and _VOICE_ORDER.get(ri, 0) < _VOICE_ORDER.get(rj, 0) and mi < mj:
                    key_c = (m_num, i_p, j_p)
                    if key_c not in reported_crossings:
                        reported_crossings.add(key_c)
                        findings.append(
                            ReviewFinding(
                                severity="warning",
                                category="range",
                                measure=m_num,
                                part=f"{part_names[i_p]} / {part_names[j_p]}",
                                title="Cruce de voces",
                                detail=f"{part_names[j_p]} ({_midi_label(mj)}) suena por encima de {part_names[i_p]} ({_midi_label(mi)}).",
                            )
                        )

                # Choque de 2ª menor (1 semitono exacto)
                if abs(mi - mj) == 1:
                    key_s = (m_num, i_p, j_p)
                    if key_s not in reported_clashes:
                        reported_clashes.add(key_s)
                        findings.append(
                            ReviewFinding(
                                severity="warning",
                                category="harmony",
                                measure=m_num,
                                part=f"{part_names[i_p]} / {part_names[j_p]}",
                                title="Choque de semitono (2ª menor)",
                                detail=f"{part_names[i_p]} ({_midi_label(mi)}) y {part_names[j_p]} ({_midi_label(mj)}) "
                                "suenan simultáneamente a 1 semitono.",
                            )
                        )

                # Contrapunto clásico opcional (5ªs y 8ªs paralelas)
                if classical_counterpoint and i_p in prev_active and j_p in prev_active:
                    p_mi, p_mj = prev_active[i_p], prev_active[j_p]
                    if p_mi != mi and p_mj != mj and ((mi - p_mi) * (mj - p_mj) > 0):
                        prev_int = abs(p_mi - p_mj) % 12
                        curr_int = abs(mi - mj) % 12
                        if prev_int == curr_int and curr_int in (0, 7):
                            key_p = (m_num, i_p, j_p)
                            if key_p not in reported_parallels:
                                reported_parallels.add(key_p)
                                kind_int = "Octavas paralelas" if curr_int == 0 else "Quintas paralelas"
                                findings.append(
                                    ReviewFinding(
                                        severity="suggestion",
                                        category="harmony",
                                        measure=m_num,
                                        part=f"{part_names[i_p]} / {part_names[j_p]}",
                                        title=kind_int,
                                        detail=f"Movimiento paralelo entre {part_names[i_p]} y {part_names[j_p]} "
                                        f"({_midi_label(p_mi)}/{_midi_label(p_mj)} → {_midi_label(mi)}/{_midi_label(mj)}).",
                                    )
                                )
        prev_active = active

    # 4. Coherencia de letra en compases donde varias voces cantan con texto y otra voz activa quedó vacía
    for m_num, flags in measure_lyrics_flags.items():
        vocal_active = [(pn, hl) for pn, hn, hl in flags if hn and _detect_voice_role(pn) is not None]
        with_lyr = [pn for pn, hl in vocal_active if hl]
        without_lyr = [pn for pn, hl in vocal_active if not hl]
        if len(with_lyr) >= 2 and without_lyr:
            findings.append(
                ReviewFinding(
                    severity="suggestion",
                    category="lyrics",
                    measure=m_num,
                    part=", ".join(without_lyr),
                    title="Voz activa sin letra en compás con texto",
                    detail=f"En este compás tienen letra {', '.join(with_lyr)}, pero falta texto en {', '.join(without_lyr)}.",
                )
            )

    # Ordenar por gravedad (error > warning > suggestion) y compás, acotando sugerencias excesivas
    sev_order = {"error": 0, "warning": 1, "suggestion": 2}
    findings.sort(key=lambda f: (sev_order.get(f.severity, 3), f.measure, f.part))

    errors_n = sum(1 for f in findings if f.severity == "error")
    warnings_n = sum(1 for f in findings if f.severity == "warning")
    suggestions_n = sum(1 for f in findings if f.severity == "suggestion")
    total_bars = max(1, sum(part_measure_counts))
    # Puntuación proporcional al tamaño de la obra (justa tanto en obras de 20 como de 300 compases)
    penalty = ((errors_n * 3.0 + warnings_n * 0.6) / total_bars) * 100.0
    health_score = max(0, min(100, round(100.0 - penalty)))

    return {
        "key": key_str,
        "meter": meter_str,
        "bpm": round(bpm, 1),
        "duration_s": duration_s,
        "health_score": health_score,
        "counts": {
            "errors": errors_n,
            "warnings": warnings_n,
            "suggestions": suggestions_n,
            "total": len(findings),
        },
        "parts": parts_summary,
        "findings": [asdict(f) for f in findings[:120]],
    }
