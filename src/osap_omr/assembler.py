"""Recomposición multipágina y multisistema de pentagramas OMR en un único MusicXML.

Fase 2:
- Alinea verticalmente los pentagramas de cada sistema (incluso cuando cambia el número
  de voces entre sistemas, p. ej. 1 voz + órgano -> 2 voces + órgano, o solo piano -> SATB + piano).
- Consenso automático de armadura (`KeySignature`), compás (`TimeSignature`) y clave por voz (`Clef`)
  a partir de todos los pentagramas reconocidos, evitando errores aislados del motor OMR.
- Inyección opcional de letras corales OCR en las partes vocales.
"""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from music21 import clef, converter, key, layout, meter, note, spanner, stream, tempo

from osap_omr.above_staff import (
    attach_above_staff_annotations,
    detect_hairpins_in_system,
    extract_above_staff_expressions,
)
from osap_omr.layout import StaffCrop
from osap_omr.lyrics import (
    LyricToken,
    LyricVerseAudit,
    _fit_bounds_to_measures,
    attach_lyrics_by_measure,
    build_lyrics_audit_report,
    extract_lyrics_batch,
    extract_pdf_page_words,
)
from osap_omr.metadata_ocr import ScoreMetadata
from osap_omr.music_rules import MusicalRuleReport, apply_musical_rules


@dataclass
class StaffOmrResult:
    page_number: int
    system_index: int
    staff_index: int  # 0-based dentro del sistema
    xml_path: Path
    crop: StaffCrop | None = None


@dataclass
class MeasureVisualRef:
    part_index: int  # 1-based
    part_name: str
    measure_number: int
    page_image_path: Path
    x0: int
    x1: int
    y_top: int
    y_bottom: int
    line_spacing: float
    is_system_start: bool = False


@dataclass
class AssemblySummary:
    out_xml: Path
    parts_count: int
    measures_per_part: int
    detected_key_sharps: int
    detected_time_signatures: list[str] = field(default_factory=list)
    detected_clefs: dict[str, str] = field(default_factory=dict)
    lyrics_attached: int = 0
    lyrics_audit: dict[str, Any] | None = None
    measure_refs: list[MeasureVisualRef] = field(default_factory=list)
    musical_rules: MusicalRuleReport | None = None


@dataclass
class _SlurSpec:
    """Referencia portátil de un `spanner.Slur` por (id de Measure original, índice de nota)."""

    endpoints: list[tuple[int, int]]  # [(id(orig_measure), note_idx_in_measure), ...]
    placement: str | None = None


def _extract_measures_and_slurs_from_xml(
    xml_path: Path,
) -> tuple[list[stream.Measure], list[_SlurSpec]]:
    """Extrae los compases y las ligaduras de expresión (`Slur`) de un MusicXML de pentagrama."""
    parsed = converter.parse(str(xml_path), forceSource=True)
    parts = list(parsed.parts) if hasattr(parsed, "parts") else [parsed]
    if not parts:
        return [], []
    part0 = parts[0]
    measures = list(part0.getElementsByClass(stream.Measure))

    # Mapear cada Note/Chord original a (id(measure), idx_en_measure)
    note_loc: dict[int, tuple[int, int]] = {}
    for m in measures:
        mid = id(m)
        for n_idx, el in enumerate(m.recurse().notes):
            note_loc[id(el)] = (mid, n_idx)

    slurs: list[_SlurSpec] = []
    for sp in part0.recurse().getElementsByClass(spanner.Slur):
        endpoints: list[tuple[int, int]] = []
        for el in sp.getSpannedElements():
            loc = note_loc.get(id(el))
            if loc is not None:
                endpoints.append(loc)
        if len(endpoints) >= 2:
            slurs.append(_SlurSpec(endpoints=endpoints, placement=getattr(sp, "placement", None)))
    return measures, slurs


def _extract_measures_from_xml(xml_path: Path) -> list[stream.Measure]:
    """Extrae los compases de la primera (y única) parte de un MusicXML de pentagrama individual."""
    measures, _slurs = _extract_measures_and_slurs_from_xml(xml_path)
    return measures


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


def _is_satb_a_cappella(max_staves: int, slot_clefs: dict[int, tuple[str, int, int]] | None) -> bool:
    """Detecta coro SATB a cappella (4 pentagramas con Tenor en G2-8vb o clave de Do en slot 2)."""
    if max_staves != 4 or not slot_clefs:
        return False
    c2 = slot_clefs.get(2)
    c3 = slot_clefs.get(3)
    if c2 is None or c3 is None:
        return False
    # Slot 2 = Tenor (G2-8vb o C4) y Slot 3 = Bajo (F4) -> SATB a cappella, no 2 voces + teclado
    return ((c2[0] == "G" and c2[2] == -1) or (c2[0] == "C" and c2[1] == 4)) and c3[0] == "F"


def _is_vocal_slot(
    slot: int,
    max_staves: int,
    *,
    satb_a_cappella: bool = False,
) -> bool:
    """Indica si un slot corresponde a una parte vocal susceptible de llevar letra."""
    if satb_a_cappella:
        return True
    if max_staves == 1:
        return True
    if max_staves == 2:
        return False
    return slot < max_staves - 2


def _part_label(slot: int, max_staves: int, *, satb_a_cappella: bool = False) -> str:
    if satb_a_cappella and max_staves == 4:
        return ["Soprano", "Contralto", "Tenor", "Bajo"][slot]
    if max_staves == 4:
        return ["Voz 1", "Voz 2", "Teclado (MD)", "Teclado (MI)"][slot]
    if max_staves == 6:
        return ["Soprano", "Contralto", "Tenor", "Bajo", "Piano (MD)", "Piano (MI)"][slot]
    if max_staves == 3:
        return ["Voz", "Teclado (MD)", "Teclado (MI)"][slot]
    if max_staves == 2:
        return ["Teclado (MD)", "Teclado (MI)"][slot]
    return f"Parte {slot + 1}"


def _part_abbrev(slot: int, max_staves: int, *, satb_a_cappella: bool = False) -> str:
    if satb_a_cappella and max_staves == 4:
        return ["S", "C", "T", "B"][slot]
    if max_staves == 6:
        return ["S", "C", "T", "B", "Pno.", "Pno."][slot]
    if max_staves == 4:
        return ["V1", "V2", "Org.", "Org."][slot]
    if max_staves == 3:
        return ["V", "Org.", "Org."][slot]
    if max_staves == 2:
        return ["Pno.", "Pno."][slot]
    return f"P{slot + 1}"


_TEMPO_WORD_BPM: tuple[tuple[str, float], ...] = (
    ("larghissimo", 40.0),
    ("grave", 44.0),
    ("largo", 48.0),
    ("lento", 52.0),
    ("adagio", 56.0),
    ("poco andante", 64.0),
    ("andantino", 78.0),
    ("andante", 72.0),
    ("moderato", 96.0),
    ("allegretto", 108.0),
    ("allegro", 126.0),
    ("vivace", 144.0),
    ("presto", 168.0),
)


def _parse_tempo_mark(tempo_str: str | None) -> tempo.MetronomeMark | None:
    """Convierte una indicación OCR de tempo (p. ej. 'Poco andante (♩ = ca. 54)') en MetronomeMark."""
    if not tempo_str:
        return None
    raw = str(tempo_str).strip()
    if not raw:
        return None
    bpm: float | None = None
    m_num = re.search(r"=\s*(?:ca\.?|circa|aprox\.?)?\s*(\d{2,3})\b", raw, re.IGNORECASE)
    if m_num:
        val = float(m_num.group(1))
        if 24.0 <= val <= 240.0:
            bpm = val
    if bpm is None:
        low = raw.lower()
        for word, default_bpm in _TEMPO_WORD_BPM:
            if word in low:
                bpm = default_bpm
                break
    if bpm is None:
        return None
    # Limpiar texto del tempo para dejar solo la indicación musical (p. ej. "Poco andante")
    # sin arrastrar notas editoriales ni "= ca. 54)" que ya va en el metrónomo.
    label: str | None = None
    low = raw.lower()
    for word, _ in _TEMPO_WORD_BPM:
        if word in low:
            label = word.capitalize()
            break
    if label is None:
        cleaned = re.sub(r"\([^)]*\)", "", raw)
        cleaned = re.sub(r"=\s*(?:ca\.?|circa|aprox\.?)?\s*\d{2,3}\b", "", cleaned, flags=re.IGNORECASE)
        label = cleaned.strip(" -·,;*)(") or None
    mm = tempo.MetronomeMark(text=label, number=bpm)
    mm.placement = "above"
    return mm


def _postprocess_musicxml_layout(
    xml_path: Path,
    *,
    title: str | None,
    subtitle: str | None,
    composer: str | None,
    max_staves: int,
    hidden_measures_by_part_idx: dict[int, set[int]],
    shown_measures_by_part_idx: dict[int, set[int]],
) -> None:
    """Inyecta créditos visuales (título/subtítulo/autor), escala A4 coral y ocultado de pentagramas vacíos."""
    raw = xml_path.read_text(encoding="utf-8")
    # Conservar declaración XML y DOCTYPE
    doctype = ""
    for line in raw.splitlines():
        if line.strip().startswith("<!DOCTYPE"):
            doctype = line.strip()
            break

    root = ET.fromstring(raw)

    # 1. Escala y página A4 más compacta para partituras de 4-6 pentagramas (evita líneas de 2 compases en MuseScore)
    defaults = root.find("defaults")
    if defaults is None:
        defaults = ET.Element("defaults")
        root.insert(0, defaults)
    scaling = defaults.find("scaling")
    if scaling is None:
        scaling = ET.SubElement(defaults, "scaling")
    mm_el = scaling.find("millimeters")
    if mm_el is None:
        mm_el = ET.SubElement(scaling, "millimeters")
    mm_el.text = "5.2" if max_staves >= 5 else "6.0"
    tenths_el = scaling.find("tenths")
    if tenths_el is None:
        tenths_el = ET.SubElement(scaling, "tenths")
    tenths_el.text = "40"

    if defaults.find("page-layout") is None:
        # A4 (210 x 297 mm) en décimas según scaling
        mm_val = float(mm_el.text)
        page_w = round((210.0 / mm_val) * 40.0)
        page_h = round((297.0 / mm_val) * 40.0)
        margin = round((12.0 / mm_val) * 40.0)
        pl = ET.SubElement(defaults, "page-layout")
        ET.SubElement(pl, "page-height").text = str(page_h)
        ET.SubElement(pl, "page-width").text = str(page_w)
        pm = ET.SubElement(pl, "page-margins", type="both")
        for tag in ("left-margin", "right-margin", "top-margin", "bottom-margin"):
            ET.SubElement(pm, tag).text = str(margin)

    # 2. Créditos visuales en página 1 (título, subtítulo, compositor) para MuseScore y Verovio
    for old_c in list(root.findall("credit")):
        root.remove(old_c)

    mm_val = float(mm_el.text)
    page_w = round((210.0 / mm_val) * 40.0)
    page_h = round((297.0 / mm_val) * 40.0)
    insert_pos = list(root).index(defaults) + 1 if defaults in list(root) else 0

    credits_to_add: list[tuple[str, str, int, int, str, int]] = []
    if title:
        credits_to_add.append(("title", title, page_w // 2, page_h - 140, "center", 22))
    if subtitle:
        credits_to_add.append(("subtitle", subtitle, page_w // 2, page_h - 210, "center", 13))
    if composer:
        credits_to_add.append(("composer", composer, page_w - 110, page_h - 260, "right", 11))

    for c_type, c_text, cx, cy, justify, fsize in credits_to_add:
        cred = ET.Element("credit", page="1")
        ET.SubElement(cred, "credit-type").text = c_type
        cw = ET.SubElement(
            cred,
            "credit-words",
            {
                "default-x": str(cx),
                "default-y": str(cy),
                "justify": justify,
                "valign": "top",
                "font-size": str(fsize),
            },
        )
        cw.text = c_text
        root.insert(insert_pos, cred)
        insert_pos += 1

    # 3. Ocultar pentagramas completamente vacíos en sistemas de solo acompañamiento (print-object="no")
    # y volver a mostrarlos cuando la voz entra (print-object="yes").
    for p_idx, part_el in enumerate(root.findall("part")):
        hide_set = hidden_measures_by_part_idx.get(p_idx, set())
        show_set = shown_measures_by_part_idx.get(p_idx, set())
        if not hide_set and not show_set:
            continue
        for m_el in part_el.findall("measure"):
            try:
                m_num = int(m_el.attrib.get("number", "-999"))
            except ValueError:
                continue
            if m_num in hide_set or m_num in show_set:
                attrs = m_el.find("attributes")
                if attrs is None:
                    attrs = ET.Element("attributes")
                    m_el.insert(0, attrs)
                sd = attrs.find("staff-details")
                if sd is None:
                    sd = ET.SubElement(attrs, "staff-details")
                sd.attrib["print-object"] = "no" if m_num in hide_set else "yes"

    # 4. Expandir sinalefas ("tre_al", "ta_o") a etiquetas estándar MusicXML <elision> </elision>
    # preservando los límites exactos de palabra (<syllabic>) para lectores de voz y editores.
    for lyric_el in root.findall(".//lyric"):
        text_els = lyric_el.findall("text")
        if len(text_els) != 1:
            continue
        raw_txt = (text_els[0].text or "").strip()
        if "_" not in raw_txt and "\u203f" not in raw_txt:
            continue
        parts_txt = [p.strip() for p in re.split(r"[_‿]+", raw_txt) if p.strip()]
        if len(parts_txt) < 2:
            continue
        syl_el = lyric_el.find("syllabic")
        orig_syl = (syl_el.text or "single").strip() if syl_el is not None else "single"
        # Preservar atributos (number="1"...) y otros hijos opcionales (p. ej. <extend>)
        orig_attrib = dict(lyric_el.attrib)
        extra_children = [ch for ch in list(lyric_el) if ch.tag not in ("syllabic", "text", "elision")]
        lyric_el.clear()
        lyric_el.attrib.update(orig_attrib)
        for idx_p, seg in enumerate(parts_txt):
            if idx_p > 0:
                el_tag = ET.SubElement(lyric_el, "elision")
                el_tag.text = " "
            if idx_p == 0:
                seg_syl = "end" if orig_syl in ("middle", "end") else "single"
            elif idx_p == len(parts_txt) - 1:
                seg_syl = "begin" if orig_syl in ("begin", "middle") else "single"
            else:
                seg_syl = "single"
            s_tag = ET.SubElement(lyric_el, "syllabic")
            s_tag.text = seg_syl
            t_tag = ET.SubElement(lyric_el, "text")
            t_tag.text = seg
        for ch in extra_children:
            lyric_el.append(ch)

    # 5. Garantizar placement="above" en direcciones de tempo, texto y reguladores (< / >)
    # para que Verovio los dibuje encima del pentagrama y no sobre la letra.
    for dir_el in root.findall(".//direction"):
        wedge_el = dir_el.find(".//wedge")
        if "placement" not in dir_el.attrib and (
            dir_el.find(".//metronome") is not None
            or dir_el.find(".//words") is not None
            or wedge_el is not None
        ):
            dir_el.attrib["placement"] = "above"
        if (
            wedge_el is not None
            and "spread" not in wedge_el.attrib
            and wedge_el.attrib.get("type") in ("diminuendo", "stop")
        ):
            wedge_el.attrib["spread"] = "15"

    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    header = '<?xml version="1.0" encoding="utf-8"?>\n'
    if doctype:
        header += f"{doctype}\n"
    xml_path.write_text(header + body + "\n", encoding="utf-8")


def _dominant_measure_count(staff_measures: list[list[stream.Measure]]) -> int:
    counts = [len(ms) for ms in staff_measures if ms]
    if not counts:
        return 0
    return Counter(counts).most_common(1)[0][0]


def _consensus_time_signature(staff_measures: list[list[stream.Measure]]) -> meter.TimeSignature | None:
    """Devuelve el compás por consenso entre todos los pentagramas de un sistema."""
    votes: Counter[str] = Counter()
    for ms in staff_measures:
        if not ms:
            continue
        for ts in ms[0].getElementsByClass(meter.TimeSignature):
            votes[ts.ratioString] += 1
            break
    if not votes:
        return None
    winner = votes.most_common(1)[0][0]
    return meter.TimeSignature(winner)


def _consensus_system_key_sharps(staff_measures: list[list[stream.Measure]]) -> tuple[int, int, int] | None:
    """Devuelve `(sharps_ganador, votos_ganador, total_pentagramas)` de un sistema."""
    votes: Counter[int] = Counter()
    total = 0
    for ms in staff_measures:
        if not ms:
            continue
        for ks in ms[0].getElementsByClass(key.KeySignature):
            votes[int(ks.sharps)] += 1
            total += 1
            break
    if not votes:
        return None
    winner, count = votes.most_common(1)[0]
    return winner, count, total


def _consensus_key_sharps(all_system_measures: list[list[list[stream.Measure]]]) -> int:
    """Devuelve la armadura (número de sostenidos/bemoles) por consenso global entre todos los pentagramas."""
    votes: Counter[int] = Counter()
    for sys_ms in all_system_measures:
        for ms in sys_ms:
            if not ms:
                continue
            for ks in ms[0].getElementsByClass(key.KeySignature):
                votes[int(ks.sharps)] += 1
                break
    if not votes:
        return 0
    return votes.most_common(1)[0][0]


def _build_clef(sign: str, line: int, octave_change: int = 0) -> clef.Clef:
    if sign == "F" and line == 4:
        return clef.BassClef()
    if sign == "G" and line == 2 and octave_change == -1:
        return clef.Treble8vbClef()
    if sign == "G" and line == 2:
        return clef.TrebleClef()
    if sign == "C" and line == 3:
        return clef.AltoClef()
    if sign == "C" and line == 4:
        return clef.TenorClef()
    c = clef.Clef()
    c.sign = sign
    c.line = line
    c.octaveChange = octave_change
    return c


def _consensus_slot_clefs(
    ordered_systems: list[tuple[list[int], list[list[stream.Measure]]]],
    max_staves: int,
) -> dict[int, tuple[str, int, int]]:
    """Calcula la clave dominante por parte/slot en toda la partitura."""
    votes_by_slot: dict[int, Counter[tuple[str, int, int]]] = {s: Counter() for s in range(max_staves)}
    for slots, raw_measures in ordered_systems:
        for slot, ms in zip(slots, raw_measures, strict=False):
            if not ms:
                continue
            for c in ms[0].getElementsByClass(clef.Clef):
                sign = str(getattr(c, "sign", "G") or "G")
                line = int(getattr(c, "line", 2) or 2)
                oct_chg = int(getattr(c, "octaveChange", 0) or 0)
                votes_by_slot[slot][(sign, line, oct_chg)] += 1
                break

    result: dict[int, tuple[str, int, int]] = {}
    for slot in range(max_staves):
        if votes_by_slot[slot]:
            result[slot] = votes_by_slot[slot].most_common(1)[0][0]
        else:
            # Fallback estándar: último pentagrama en clave de Fa si hay teclado
            result[slot] = ("F", 4, 0) if (slot == max_staves - 1 and max_staves >= 2) else ("G", 2, 0)
    return result


def _align_measures_to_system_cells(
    staff_ms: list[stream.Measure],
    n_measures: int,
    crop: StaffCrop | None,
) -> dict[int, stream.Measure]:
    """Mapea los compases reconocidos por OMR a los índices `0..n_measures-1` del sistema.

    Si OMR devolvió menos compases (`len < n_measures`) porque el inicio del sistema tiene
    compases completamente en blanco (típico en piano/acompañamiento sin silencio impreso),
    mide la tinta de símbolos en cada celda del recorte original para alinear los compases
    con las celdas que realmente contienen notas (evitando desplazar el final del sistema).
    """
    if not staff_ms:
        return {}
    if len(staff_ms) >= n_measures:
        return {i: staff_ms[i] for i in range(n_measures)}
    if crop is None or crop.page_image_path is None or not crop.page_image_path.is_file():
        return {i: staff_ms[i] for i in range(len(staff_ms))}

    bounds = _fit_bounds_to_measures(crop.measure_bounds_x, n_measures)
    if len(bounds) != n_measures + 1:
        return {i: staff_ms[i] for i in range(len(staff_ms))}

    try:
        import numpy as np
        from PIL import Image

        img = Image.open(crop.page_image_path).convert("L")
        arr = np.asarray(img)
        h, w = arr.shape
        margin = round(crop.line_spacing * 2.5)
        y0 = max(0, crop.page_y_top - margin)
        y1 = min(h, crop.page_y_bottom + margin)
        if (y1 - y0) < 12:
            return {i: staff_ms[i] for i in range(len(staff_ms))}

        cell_inks: list[float] = []
        for idx in range(n_measures):
            x0 = max(0, bounds[idx] + 6)
            x1 = min(w, bounds[idx + 1] - 6)
            if idx == 0:
                # Saltar clave + armadura al inicio del sistema
                x0 = min(x1 - 4, x0 + round(crop.line_spacing * 6.0))
            if x1 <= x0 + 4:
                cell_inks.append(0.0)
                continue
            patch = arr[y0:y1, x0:x1]
            ink = (patch < 185).astype(np.float32)
            # Eliminar líneas horizontales del pentagrama (cobertura horizontal > 55%)
            ink[ink.mean(axis=1) > 0.55, :] = 0.0
            cell_inks.append(float(ink.mean()))

        # Detectar celdas iniciales en blanco por umbral relativo respecto a las celdas con notas
        # (tolera ligera inclinación del escáner donde las líneas de pentagrama dejan ~0.01 de residuo)
        max_ink = max(cell_inks) if cell_inks else 0.0
        blank_thr = max(0.003, max_ink * 0.35)
        inked_thr = max(0.015, max_ink * 0.50)
        leading_blanks = 0
        for val in cell_inks:
            if val < blank_thr:
                leading_blanks += 1
            else:
                break
        if max_ink >= 0.025 and leading_blanks > 0 and any(v >= inked_thr for v in cell_inks[leading_blanks:]):
            # Alinear los compases con notas a partir de `leading_blanks` (o emparejados a celdas con tinta)
            non_empty_ms = [
                m for m in staff_ms if any(not isinstance(el, note.Rest) for el in m.notesAndRests)
            ]
            inked_cells = [i for i, v in enumerate(cell_inks) if v >= inked_thr]
            if non_empty_ms and len(non_empty_ms) == len(inked_cells):
                return dict(zip(inked_cells, non_empty_ms, strict=True))
            shift = min(leading_blanks, n_measures - len(staff_ms))
            return {shift + i: m for i, m in enumerate(staff_ms) if shift + i < n_measures}
    except Exception:  # noqa: BLE001, S110
        pass

    return {i: staff_ms[i] for i in range(len(staff_ms))}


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
    score_metadata: ScoreMetadata | None = None,
    key_override: str | None = None,
    extract_lyrics: bool = True,
    bars_per_system: int = 0,
    pdf_path: Path | None = None,
    pdf_dpi: int = 300,
) -> AssemblySummary:
    """Ensambla todos los pentagramas procesados en un único MusicXML alineado con consenso Fase 2."""
    grouped: dict[tuple[int, int], list[StaffOmrResult]] = {}
    for res in staff_results:
        grouped.setdefault((res.page_number, res.system_index), []).append(res)

    ordered_keys = sorted(grouped.keys())
    for k in ordered_keys:
        grouped[k].sort(key=lambda r: r.staff_index)

    max_staves = max((len(grouped[k]) for k in ordered_keys), default=0)
    if max_staves == 0:
        raise ValueError("No hay pentagramas procesados para ensamblar.")

    # Pre-cargar compases y ligaduras (Slur) de todos los sistemas antes de montar
    system_payloads: list[tuple[list[StaffOmrResult], list[int], list[list[stream.Measure]]]] = []
    slurs_by_staff_key: dict[tuple[int, int], list[_SlurSpec]] = {}
    for sys_idx_load, sys_key in enumerate(ordered_keys):
        sys_items = grouped[sys_key]
        raw_measures: list[list[stream.Measure]] = []
        slots = _slot_mapping(len(sys_items), max_staves)
        for item, slot in zip(sys_items, slots, strict=True):
            ms, sls = _extract_measures_and_slurs_from_xml(item.xml_path)
            raw_measures.append(ms)
            if sls:
                slurs_by_staff_key[(sys_idx_load, slot)] = sls
        system_payloads.append((sys_items, slots, raw_measures))

    if key_override:
        initial_sharps = int(key.Key(key_override).sharps)
    else:
        first_sys_ks = _consensus_system_key_sharps(system_payloads[0][2]) if system_payloads else None
        initial_sharps = (
            first_sys_ks[0]
            if first_sys_ks is not None
            else _consensus_key_sharps([rm for _, _, rm in system_payloads])
        )
    current_sharps = initial_sharps
    current_ks = key.KeySignature(current_sharps)

    slot_clefs = _consensus_slot_clefs([(slots, rm) for _, slots, rm in system_payloads], max_staves)
    satb_a_cappella = _is_satb_a_cappella(max_staves, slot_clefs)

    score = stream.Score()
    from music21 import metadata

    md = metadata.Metadata()
    eff_title = (score_metadata.title if score_metadata and score_metadata.title else None) or title
    if eff_title:
        md.title = eff_title
    if score_metadata and score_metadata.composer:
        md.composer = score_metadata.composer
    if score_metadata and score_metadata.subtitle:
        md.movementName = score_metadata.subtitle
    score.metadata = md

    parts: list[stream.Part] = []
    for slot in range(max_staves):
        p = stream.Part(id=f"P{slot + 1}")
        p.partName = _part_label(slot, max_staves, satb_a_cappella=satb_a_cappella)
        p.partAbbreviation = _part_abbrev(slot, max_staves, satb_a_cappella=satb_a_cappella)
        parts.append(p)

    current_measure_no = 1
    last_ts: meter.TimeSignature = meter.TimeSignature("4/4")
    seen_ts: list[str] = []
    lyrics_attached = 0
    lyrics_audit_by_part: dict[tuple[int, str], list[LyricVerseAudit]] = {}
    measure_refs: list[MeasureVisualRef] = []
    bars_since_break = 0
    hidden_measures_by_part: dict[int, set[int]] = {}
    shown_measures_by_part: dict[int, set[int]] = {}
    was_hidden: dict[int, bool] = dict.fromkeys(range(max_staves), False)

    # Extraer todas las letras vocales en paralelo (y desde capa vectorial PDF si existe)
    lyrics_by_key: dict[tuple[int, int], dict[int, list[LyricToken]]] = {}
    if extract_lyrics:
        pdf_words_cache: dict[int, list[tuple[float, float, float, float, str]]] = {}
        lyric_keys: list[tuple[int, int]] = []
        lyric_tasks: list[tuple[StaffCrop, int | None, list[tuple[float, float, float, float, str]] | None]] = []
        for sys_idx, (sys_items, slots, raw_measures) in enumerate(system_payloads):
            n_m = _dominant_measure_count(raw_measures)
            if n_m == 0:
                continue
            for i, slot in enumerate(slots):
                item = sys_items[i]
                if item.crop is not None and _is_vocal_slot(slot, max_staves, satb_a_cappella=satb_a_cappella):
                    pw: list[tuple[float, float, float, float, str]] | None = None
                    if pdf_path is not None and pdf_path.is_file():
                        if item.page_number not in pdf_words_cache:
                            pdf_words_cache[item.page_number] = extract_pdf_page_words(
                                pdf_path, item.page_number, dpi=pdf_dpi
                            )
                        pw = pdf_words_cache[item.page_number] or None
                    lyric_keys.append((sys_idx, slot))
                    lyric_tasks.append((item.crop, n_m, pw))
        if lyric_tasks:
            batch_lyrics = extract_lyrics_batch(lyric_tasks)
            for k, toks in zip(lyric_keys, batch_lyrics, strict=True):
                if toks:
                    lyrics_by_key[k] = toks

    for sys_idx, (sys_items, slots, raw_measures) in enumerate(system_payloads):
        n_measures = _dominant_measure_count(raw_measures)
        if n_measures == 0:
            continue

        sys_ts = _consensus_time_signature(raw_measures)
        ts_changed = False
        if sys_ts is not None:
            # Evitar falsos cambios de compás en sistemas > 0 cuando `homr` adivina 3/4 o 4/4
            # sobre un compás compuesto de idéntica duración (ej. 6/8 -> 3/4 = 3.0 negras)
            is_spurious_compound_flip = (
                sys_idx > 0
                and last_ts.ratioString in ("6/8", "9/8", "12/8")
                and sys_ts.ratioString in ("3/4", "4/4", "2/4")
                and abs(float(sys_ts.barDuration.quarterLength) - float(last_ts.barDuration.quarterLength)) < 0.01
            )
            if not is_spurious_compound_flip:
                if sys_idx == 0 or sys_ts.ratioString != last_ts.ratioString:
                    ts_changed = True
                    if not seen_ts or seen_ts[-1] != sys_ts.ratioString:
                        seen_ts.append(sys_ts.ratioString)
                last_ts = sys_ts
        bar_ql = float(last_ts.barDuration.quarterLength)

        # Cambio de armadura por sistema (para suites multimovimiento) si hay consenso sólido (>= 50% y >= 2 votos)
        ks_changed = False
        if not key_override and sys_idx > 0:
            sys_ks = _consensus_system_key_sharps(raw_measures)
            if sys_ks is not None:
                cand_sharps, cand_votes, cand_total = sys_ks
                min_votes = 2 if cand_total >= 2 else 1
                if cand_sharps != current_sharps and cand_votes >= min_votes and cand_votes * 2 >= cand_total:
                    current_sharps = cand_sharps
                    current_ks = key.KeySignature(current_sharps)
                    ks_changed = True

        # Detectar anacrusa inicial (pickup measure): si el compás 0 es parcial (<85% del compás),
        # se numera como 0 (estándar MusicXML) para que la numeración de compases coincida con el original.
        is_pickup_start = False
        if sys_idx == 0:
            first_durs = [float(ms[0].highestTime) for ms in raw_measures if ms]
            if first_durs:
                first_durs.sort()
                med_first = first_durs[len(first_durs) // 2]
                if 0.0 < med_first < bar_ql * 0.85:
                    is_pickup_start = True
                    current_measure_no = 0
                    pickup_ql = med_first
                else:
                    pickup_ql = bar_ql
            else:
                pickup_ql = bar_ql
        else:
            pickup_ql = bar_ql

        slot_to_item: dict[int, tuple[StaffOmrResult, list[stream.Measure]]] = {
            slot: (sys_items[i], raw_measures[i]) for i, slot in enumerate(slots)
        }

        for slot in range(max_staves):
            entry = slot_to_item.get(slot)
            # Controlar visibilidad del pentagrama en sistemas donde esta voz no existe (solo piano/acompañamiento)
            if entry is None:
                if not was_hidden[slot]:
                    hidden_measures_by_part.setdefault(slot, set()).add(current_measure_no)
                    was_hidden[slot] = True
            elif was_hidden[slot]:
                shown_measures_by_part.setdefault(slot, set()).add(current_measure_no)
                was_hidden[slot] = False
            sys_built_measures: list[stream.Measure] = []
            orig_mid_to_built: dict[int, stream.Measure] = {}
            aligned_ms = (
                _align_measures_to_system_cells(entry[1], n_measures, entry[0].crop)
                if entry is not None
                else {}
            )
            for m_offset in range(n_measures):
                m_num = current_measure_no + m_offset
                if entry is not None and m_offset in aligned_ms:
                    orig_m = aligned_ms[m_offset]
                    m_copy = deepcopy(orig_m)
                    orig_mid_to_built[id(orig_m)] = m_copy
                    m_copy.number = m_num
                    if m_offset == 0:
                        # Limpiar claves/armaduras/compases redundantes emitidos por homr al inicio del sistema
                        for old_ks in list(m_copy.getElementsByClass(key.KeySignature)):
                            m_copy.remove(old_ks)
                        for old_ts in list(m_copy.getElementsByClass(meter.TimeSignature)):
                            m_copy.remove(old_ts)
                        for old_c in list(m_copy.getElementsByClass(clef.Clef)):
                            m_copy.remove(old_c)

                        if sys_idx == 0:
                            c_sign, c_line, c_oct = slot_clefs[slot]
                            m_copy.insert(0, _build_clef(c_sign, c_line, c_oct))
                            m_copy.insert(0, deepcopy(current_ks))
                            m_copy.insert(0, deepcopy(last_ts))
                        else:
                            if ks_changed:
                                m_copy.insert(0, deepcopy(current_ks))
                            if ts_changed:
                                m_copy.insert(0, deepcopy(last_ts))
                    sys_built_measures.append(m_copy)
                else:
                    rest_ql = pickup_ql if (is_pickup_start and m_offset == 0) else bar_ql
                    rest_m = _make_rest_measure(
                        m_num,
                        rest_ql,
                        include_ts=last_ts if (sys_idx == 0 and m_offset == 0) or (ts_changed and m_offset == 0) else None,
                    )
                    if sys_idx == 0 and m_offset == 0:
                        c_sign, c_line, c_oct = slot_clefs[slot]
                        rest_m.insert(0, _build_clef(c_sign, c_line, c_oct))
                        rest_m.insert(0, deepcopy(current_ks))
                    elif ks_changed and m_offset == 0:
                        rest_m.insert(0, deepcopy(current_ks))
                    sys_built_measures.append(rest_m)

            # Inyectar letra OCR compás a compás usando las coordenadas X reales del PDF
            if extract_lyrics:
                tokens_by_m = lyrics_by_key.get((sys_idx, slot))
                if tokens_by_m:
                    src_crop = entry[0].crop if entry is not None else None
                    part_key = (slot + 1, _part_label(slot, max_staves, satb_a_cappella=satb_a_cappella))
                    part_audit_list = lyrics_audit_by_part.setdefault(part_key, [])
                    lyrics_attached += attach_lyrics_by_measure(
                        sys_built_measures,
                        tokens_by_m,
                        crop=src_crop,
                        audit_out=part_audit_list,
                    )

            # Detectar reguladores (< / >) y expresiones sobre el pentagrama (Fine, molto rit., Più mosso…)
            if entry is not None and entry[0].crop is not None:
                src_crop = entry[0].crop
                is_vocal_or_top = slot == 0 or (max_staves >= 3 and slot < max_staves - 2)
                if is_vocal_or_top:
                    anns = detect_hairpins_in_system(src_crop, expected_measures=n_measures)
                    if sys_idx > 0 or slot > 0:
                        pw_above = (
                            pdf_words_cache.get(entry[0].page_number)
                            if extract_lyrics and entry[0].page_number in pdf_words_cache
                            else None
                        )
                        anns.extend(
                            extract_above_staff_expressions(
                                src_crop,
                                expected_measures=n_measures,
                                pdf_words=pw_above,
                            )
                        )
                    if anns:
                        attach_above_staff_annotations(sys_built_measures, anns, part=parts[slot])

            for m_built in sys_built_measures:
                parts[slot].append(m_built)

            # Reconstruir ligaduras de expresión (Slur) del pentagrama sobre las notas clonadas
            for sl_spec in slurs_by_staff_key.get((sys_idx, slot), ()):
                mapped_notes = []
                for orig_mid, n_idx in sl_spec.endpoints:
                    built_m = orig_mid_to_built.get(orig_mid)
                    if built_m is None:
                        continue
                    built_notes = list(built_m.recurse().notes)
                    if 0 <= n_idx < len(built_notes):
                        mapped_notes.append(built_notes[n_idx])
                if len(mapped_notes) >= 2:
                    new_slur = spanner.Slur(mapped_notes)
                    if sl_spec.placement:
                        new_slur.placement = sl_spec.placement
                    parts[slot].insert(0, new_slur)

            # Registrar coordenadas visuales exactas de cada compás real para comparación óptica
            if (
                entry is not None
                and entry[0].crop is not None
                and entry[0].crop.page_image_path is not None
                and len(entry[0].crop.measure_bounds_x) >= 2
            ):
                crop = entry[0].crop
                bounds = _fit_bounds_to_measures(crop.measure_bounds_x, n_measures)
                part_name = _part_label(slot, max_staves, satb_a_cappella=satb_a_cappella)
                for m_offset, m_built in enumerate(sys_built_measures):
                    if m_offset + 1 < len(bounds):
                        measure_refs.append(
                            MeasureVisualRef(
                                part_index=slot + 1,
                                part_name=part_name,
                                measure_number=int(m_built.number),
                                page_image_path=crop.page_image_path,
                                x0=bounds[m_offset],
                                x1=bounds[m_offset + 1],
                                y_top=crop.page_y_top,
                                y_bottom=crop.page_y_bottom,
                                line_spacing=crop.line_spacing,
                                is_system_start=(m_offset == 0),
                            )
                        )

        # Insertar saltos de sistema (<print new-system="yes"/>) en P1:
        # - bars_per_system == 0: respeta exactamente los saltos de sistema del PDF original.
        # - bars_per_system > 0: fuerza saltos limpios cada N compases (ej. 4 compases por línea).
        p0_measures = list(parts[0].getElementsByClass(stream.Measure))
        sys_start_idx = len(p0_measures) - n_measures
        if bars_per_system == 0:
            if sys_idx > 0 and 0 <= sys_start_idx < len(p0_measures):
                p0_measures[sys_start_idx].insert(0, layout.SystemLayout(isNew=True))
        elif bars_per_system > 0:
            for idx_in_p0 in range(sys_start_idx, len(p0_measures)):
                m_obj = p0_measures[idx_in_p0]
                if m_obj.number == 0:
                    continue  # no contar la anacrusa en el ancho de sistema
                if bars_since_break >= bars_per_system:
                    m_obj.insert(0, layout.SystemLayout(isNew=True))
                    bars_since_break = 0
                bars_since_break += 1

        current_measure_no += n_measures

    for p in parts:
        score.append(p)

    # Inyectar indicación de tempo/BPM en el compás 1 de la primera parte si el encabezado la trae
    mm = _parse_tempo_mark(score_metadata.tempo if score_metadata else None)
    if mm is not None and parts:
        first_measures = list(parts[0].getElementsByClass(stream.Measure))
        if first_measures:
            first_measures[0].insert(0, mm)

    # Aplicar reglas de conocimiento musical antes de escribir el MusicXML
    rules_report = apply_musical_rules(score)

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(out_xml))
    _postprocess_musicxml_layout(
        out_xml,
        title=eff_title,
        subtitle=score_metadata.subtitle if score_metadata else None,
        composer=score_metadata.composer if score_metadata else None,
        max_staves=max_staves,
        hidden_measures_by_part_idx=hidden_measures_by_part,
        shown_measures_by_part_idx=shown_measures_by_part,
    )

    clefs_readable = {
        _part_label(s, max_staves, satb_a_cappella=satb_a_cappella): f"{sig}{ln}" + ("-8vb" if oc == -1 else "")
        for s, (sig, ln, oc) in slot_clefs.items()
    }
    return AssemblySummary(
        out_xml=out_xml,
        parts_count=len(parts),
        measures_per_part=current_measure_no - 1,
        detected_key_sharps=initial_sharps,
        detected_time_signatures=seen_ts or [last_ts.ratioString],
        detected_clefs=clefs_readable,
        lyrics_attached=lyrics_attached,
        lyrics_audit=build_lyrics_audit_report(lyrics_audit_by_part) if extract_lyrics else None,
        measure_refs=measure_refs,
        musical_rules=rules_report,
    )
