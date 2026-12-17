"""Recomposición multipágina y multisistema de pentagramas OMR en un único MusicXML.

Alinea verticalmente los pentagramas de cada sistema (incluso cuando cambia el número
de voces entre sistemas, p. ej. 1 voz + órgano -> 2 voces + órgano, o solo piano -> SATB + piano),
rellena con silencios de compás completo las voces ausentes en un sistema, y unifica
numeración correlativa de compases en un único `Score` de `music21`.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from music21 import clef, converter, key, meter, note, stream


@dataclass
class StaffOmrResult:
    page_number: int
    system_index: int
    staff_index: int  # 0-based dentro del sistema
    xml_path: Path


def _extract_measures_from_xml(xml_path: Path) -> list[stream.Measure]:
    """Extrae los compases de la primera (y única) parte de un MusicXML de pentagrama individual."""
    parsed = converter.parse(str(xml_path))
    parts = list(parsed.parts) if hasattr(parsed, "parts") else [parsed]
    if not parts:
        return []
    return list(parts[0].getElementsByClass(stream.Measure))


def _slot_mapping(staff_count: int, max_staves: int) -> list[int]:
    """Asigna cada pentagrama del sistema a su parte global (0..max_staves-1).

    Convención coral + teclado:
    - Cuando un sistema tiene menos pentagramas que `max_staves` (y `max_staves >= 3`,
      `staff_count >= 2`), los 2 pentagramas inferiores son siempre el teclado/órgano
      (slots `max_staves - 2` y `max_staves - 1`) y los superiores son las voces activas.
    """
    if staff_count >= max_staves:
        return list(range(max_staves))
    if max_staves >= 3 and staff_count >= 2:
        voices = list(range(staff_count - 2))
        accompaniment = [max_staves - 2, max_staves - 1]
        return voices + accompaniment
    return list(range(staff_count))


def _part_label(slot: int, max_staves: int) -> str:
    if max_staves == 4:
        return ["Voz 1", "Voz 2", "Teclado (MD)", "Teclado (MI)"][slot]
    if max_staves == 6:
        return ["Soprano", "Contralto", "Tenor", "Bajo", "Piano (MD)", "Piano (MI)"][slot]
    if max_staves == 3:
        return ["Voz", "Teclado (MD)", "Teclado (MI)"][slot]
    if max_staves == 2:
        return ["Teclado (MD)", "Teclado (MI)"][slot]
    return f"Parte {slot + 1}"


def _dominant_measure_count(staff_measures: list[list[stream.Measure]]) -> int:
    counts = [len(ms) for ms in staff_measures if ms]
    if not counts:
        return 0
    return Counter(counts).most_common(1)[0][0]


def _make_rest_measure(number: int, bar_ql: float, *, include_ts: meter.TimeSignature | None = None) -> stream.Measure:
    m = stream.Measure(number=number)
    if include_ts is not None:
        m.append(deepcopy(include_ts))
    r = note.Rest(quarterLength=bar_ql if bar_ql > 0 else 4.0)
    m.append(r)
    return m


def assemble_score(
    staff_results: list[StaffOmrResult],
    out_xml: Path,
    *,
    title: str | None = None,
    key_override: str | None = None,
) -> Path:
    """Ensambla todos los pentagramas procesados en un único MusicXML alineado."""
    # Agrupar por (page_number, system_index) en orden de lectura
    grouped: dict[tuple[int, int], list[StaffOmrResult]] = {}
    for res in staff_results:
        grouped.setdefault((res.page_number, res.system_index), []).append(res)

    ordered_keys = sorted(grouped.keys())
    for k in ordered_keys:
        grouped[k].sort(key=lambda r: r.staff_index)

    max_staves = max((len(grouped[k]) for k in ordered_keys), default=0)
    if max_staves == 0:
        raise ValueError("No hay pentagramas procesados para ensamblar.")

    score = stream.Score()
    if title:
        from music21 import metadata

        score.metadata = metadata.Metadata(title=title)

    parts: list[stream.Part] = []
    for slot in range(max_staves):
        p = stream.Part(id=f"P{slot + 1}")
        p.partName = _part_label(slot, max_staves)
        parts.append(p)

    # Consenso de armadura global si no hay override
    override_ks: key.KeySignature | None = None
    if key_override:
        override_ks = key.KeySignature(key.Key(key_override).sharps)

    current_measure_no = 1
    last_ts: meter.TimeSignature = meter.TimeSignature("4/4")

    for sys_idx, sys_key in enumerate(ordered_keys):
        sys_items = grouped[sys_key]
        raw_measures = [_extract_measures_from_xml(item.xml_path) for item in sys_items]
        n_measures = _dominant_measure_count(raw_measures)
        if n_measures == 0:
            continue

        # Detectar compás dominante del sistema
        sys_ts: meter.TimeSignature | None = None
        for ms in raw_measures:
            for m in ms[:1]:
                if m.timeSignature is not None:
                    sys_ts = m.timeSignature
                    break
            if sys_ts is not None:
                break
        if sys_ts is not None:
            last_ts = sys_ts
        bar_ql = float(last_ts.barDuration.quarterLength)

        slots = _slot_mapping(len(sys_items), max_staves)
        slot_to_measures: dict[int, list[stream.Measure]] = {
            slot: raw_measures[i] for i, slot in enumerate(slots)
        }

        for slot in range(max_staves):
            ms = slot_to_measures.get(slot)
            for m_offset in range(n_measures):
                m_num = current_measure_no + m_offset
                if ms and m_offset < len(ms):
                    m_copy = deepcopy(ms[m_offset])
                    m_copy.number = m_num
                    # En el primer compás del sistema 0, aplicar armadura override si se pidió
                    if sys_idx == 0 and m_offset == 0 and override_ks is not None:
                        for old_ks in list(m_copy.getElementsByClass(key.KeySignature)):
                            m_copy.remove(old_ks)
                        m_copy.insert(0, deepcopy(override_ks))
                    # Limpiar cambios redundantes de clave/armadura en sistemas siguientes si homr los repitió
                    if sys_idx > 0 and m_offset == 0:
                        if override_ks is not None:
                            for old_ks in list(m_copy.getElementsByClass(key.KeySignature)):
                                m_copy.remove(old_ks)
                        for old_ts in list(m_copy.getElementsByClass(meter.TimeSignature)):
                            if old_ts.ratioString == last_ts.ratioString:
                                m_copy.remove(old_ts)
                    parts[slot].append(m_copy)
                else:
                    rest_m = _make_rest_measure(
                        m_num,
                        bar_ql,
                        include_ts=last_ts if (sys_idx == 0 and m_offset == 0) else None,
                    )
                    if sys_idx == 0 and m_offset == 0:
                        default_clef = clef.BassClef() if slot == max_staves - 1 and max_staves >= 2 else clef.TrebleClef()
                        rest_m.insert(0, default_clef)
                        if override_ks is not None:
                            rest_m.insert(0, deepcopy(override_ks))
                    parts[slot].append(rest_m)

        current_measure_no += n_measures

    for p in parts:
        score.append(p)

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(out_xml))
    return out_xml
