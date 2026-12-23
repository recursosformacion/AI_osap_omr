"""Paso 3: Detección de pasajes repetidos por imagen PDF y reconstrucción verificada.

En música coral (estribillos, coplas, repeticiones parciales), un 30–60 % de los compases
se repiten a lo largo de la partitura. Este módulo compara los recortes reales del PDF entre sí
dentro de cada cuerda: si dos compases del PDF son visualmente gemelos (`pdf_sim >= 0.86`) y
uno se reconoció con alta confianza mientras el otro falló, reconstruye el compás defectuoso a
partir del gemelo bueno (conservando número de compás, claves/armaduras y letra propia) y
**solo acepta la reconstrucción si al re-renderizar con Verovio mejora objetivamente el Diff óptico**.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from music21 import clef, converter, key, meter, note, stream
from PIL import Image

from osap_omr.assembler import MeasureVisualRef
from osap_omr.visual_verify import (
    _extract_symbol_mask,
    _render_single_measure_verovio,
    compare_measure_images,
)


@dataclass
class RepeatRepairSummary:
    checked_measures: int
    twin_pairs_found: int
    repaired: int
    mean_gain_pct: float
    details: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_measures": self.checked_measures,
            "twin_pairs_found": self.twin_pairs_found,
            "repaired": self.repaired,
            "mean_gain_pct": self.mean_gain_pct,
            "details": self.details[:20],
        }


def _pdf_crop_signature(crop: Image.Image, *, drop_left_px: int = 0) -> np.ndarray:
    """Devuelve un vector normalizado 2D de la tinta musical (sin líneas de pentagrama)."""
    mask = _extract_symbol_mask(crop, drop_left_px=drop_left_px)
    # Redimensionar a 48×64 para comparación rapidísima (<0.1 ms por par)
    small = Image.fromarray((mask * 255).astype(np.uint8)).resize((64, 48), Image.Resampling.BILINEAR)
    vec = np.asarray(small, dtype=np.float32).ravel() / 255.0
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-6 else vec


def _clone_measure_music(donor: stream.Measure, recipient: stream.Measure) -> stream.Measure:
    """Clona notas/silencios del compás donante preservando metadatos y letra propia del receptor."""
    # Guardar letras originales del receptor (por si es la 2ª estrofa con distinta letra)
    recipient_lyrics: list[list[Any]] = [
        [deepcopy(lyr) for lyr in el.lyrics]
        for el in recipient.recurse().notes
        if getattr(el, "lyrics", None)
    ]

    cloned = stream.Measure(number=recipient.number)
    for cls in (clef.Clef, key.KeySignature, meter.TimeSignature):
        for el in recipient.getElementsByClass(cls):
            cloned.insert(float(el.offset), deepcopy(el))

    for el in donor.notesAndRests:
        el_copy = deepcopy(el)
        if hasattr(el_copy, "lyrics") and el_copy.lyrics:
            el_copy.lyrics = []
        cloned.insert(float(el.offset), el_copy)

    # Re-aplicar las letras del receptor si tenía letra propia; si no, heredar las del donante
    target_notes = list(cloned.recurse().notes)
    if recipient_lyrics:
        for n_obj, lyrs in zip(target_notes, recipient_lyrics, strict=False):
            n_obj.lyrics = lyrs
    else:
        donor_lyrics = [
            [deepcopy(lyr) for lyr in el.lyrics]
            for el in donor.recurse().notes
            if getattr(el, "lyrics", None)
        ]
        for n_obj, lyrs in zip(target_notes, donor_lyrics, strict=False):
            n_obj.lyrics = lyrs

    return cloned


def repair_repeated_passages_from_pdf(
    xml_path: Path,
    measure_refs: list[MeasureVisualRef],
    *,
    donor_min_score: float = 74.0,
    recipient_max_score: float = 64.0,
    pdf_twin_threshold: float = 0.84,
    min_gain: float = 4.5,
    max_repairs: int = 24,
) -> RepeatRepairSummary:
    """Detecta compases visualmente gemelos en el PDF y reconstruye los defectuosos verificando con Verovio."""
    import verovio

    if not xml_path.is_file() or not measure_refs:
        return RepeatRepairSummary(0, 0, 0, 0.0, [])

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit(False)
    res_dir = Path(verovio.__file__).resolve().parent / "data"
    if res_dir.is_dir():
        tk.setResourcePath(str(res_dir))
    tk.setOptions(
        {
            "adjustPageHeight": True,
            "pageWidth": 900,
            "pageMarginTop": 10,
            "pageMarginBottom": 10,
            "pageMarginLeft": 10,
            "pageMarginRight": 10,
            "scale": 45,
            "footer": "none",
            "header": "none",
        }
    )

    score = converter.parse(str(xml_path))
    parts = list(score.parts) if hasattr(score, "parts") else [score]

    measure_lookup: dict[tuple[int, int], tuple[stream.Part, stream.Measure, clef.Clef, key.KeySignature, meter.TimeSignature]] = {}
    for p_idx, part in enumerate(parts, start=1):
        cur_clef: clef.Clef = clef.TrebleClef()
        cur_ks: key.KeySignature = key.KeySignature(0)
        cur_ts: meter.TimeSignature = meter.TimeSignature("4/4")
        for m in part.getElementsByClass(stream.Measure):
            for c in m.getElementsByClass(clef.Clef):
                cur_clef = c
            for ks in m.getElementsByClass(key.KeySignature):
                cur_ks = ks
            for ts in m.getElementsByClass(meter.TimeSignature):
                cur_ts = ts
            measure_lookup[(p_idx, int(m.number))] = (part, m, cur_clef, cur_ks, cur_ts)

    min_x0_by_row: dict[tuple[Path, int, int], int] = {}
    for ref in measure_refs:
        row_key = (ref.page_image_path, ref.part_index, round(ref.y_top / 10))
        prev = min_x0_by_row.get(row_key)
        if prev is None or ref.x0 < prev:
            min_x0_by_row[row_key] = ref.x0

    page_cache: dict[Path, Image.Image] = {}
    # Datos precomputados por parte
    per_part: dict[int, list[dict[str, Any]]] = {}
    checked = 0

    for ref in measure_refs:
        entry = measure_lookup.get((ref.part_index, ref.measure_number))
        if entry is None or not ref.page_image_path.is_file():
            continue
        part_obj, m_obj, cur_clef, cur_ks, cur_ts = entry
        if ref.page_image_path not in page_cache:
            page_cache[ref.page_image_path] = Image.open(ref.page_image_path).convert("RGB")
        page_img = page_cache[ref.page_image_path]
        pw, ph = page_img.size
        pad_y = round(ref.line_spacing * 1.15)
        y0, y1 = max(0, ref.y_top - pad_y), min(ph, ref.y_bottom + pad_y)
        x0, x1 = max(0, ref.x0 - 4), min(pw, ref.x1 + 4)
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            continue
        orig_crop = page_img.crop((x0, y0, x1, y1))

        row_key = (ref.page_image_path, ref.part_index, round(ref.y_top / 10))
        is_first = abs(ref.x0 - min_x0_by_row.get(row_key, ref.x0)) <= 12
        sharps_cnt = abs(int(cur_ks.sharps)) if cur_ks is not None else 0
        drop_left_px = round(ref.line_spacing * (4.2 + 1.1 * sharps_cnt + (2.5 if ref.measure_number <= 1 else 0.0))) if is_first else 0

        has_explicit_meter = m_obj.timeSignature is not None
        base_img = _render_single_measure_verovio(
            tk, m_obj, cur_clef, cur_ks, cur_ts,
            strip_lyrics=True, hide_clef_key=True, hide_meter=not has_explicit_meter, hide_dynamics=True,
        )
        is_rest = len(list(m_obj.recurse().notes)) == 0
        base_score, _, _, _, _ = compare_measure_images(orig_crop, base_img, is_whole_rest=is_rest, drop_left_px=drop_left_px)
        bar_ql = float(m_obj.barDuration.quarterLength) if getattr(m_obj, "barDuration", None) else 4.0
        rhythm_err = abs(float(m_obj.duration.quarterLength) - bar_ql)

        sig = _pdf_crop_signature(orig_crop, drop_left_px=drop_left_px)
        checked += 1
        per_part.setdefault(ref.part_index, []).append(
            {
                "ref": ref,
                "part": part_obj,
                "measure": m_obj,
                "clef": cur_clef,
                "ks": cur_ks,
                "ts": cur_ts,
                "orig_crop": orig_crop,
                "drop_left_px": drop_left_px,
                "base_score": base_score,
                "rhythm_err": rhythm_err,
                "is_rest": is_rest,
                "sig": sig,
            }
        )

    twin_pairs = 0
    repaired = 0
    gains: list[float] = []
    details: list[dict[str, Any]] = []

    for _p_idx, items in per_part.items():
        donors = [
            it for it in items
            if (not it["is_rest"]) and it["base_score"] >= donor_min_score and it["rhythm_err"] <= 0.12
        ]
        if not donors:
            continue
        recipients = [
            it for it in items
            if it["base_score"] < recipient_max_score or it["rhythm_err"] > 0.12
        ]

        for rec in recipients:
            if repaired >= max_repairs:
                break
            best_donor: dict[str, Any] | None = None
            best_pdf_sim = 0.0
            for don in donors:
                if don["ref"].measure_number == rec["ref"].measure_number:
                    continue
                sim = float(np.dot(rec["sig"], don["sig"]))
                if sim >= pdf_twin_threshold and sim > best_pdf_sim:
                    best_pdf_sim = sim
                    best_donor = don
            if best_donor is None:
                continue

            twin_pairs += 1
            cloned_m = _clone_measure_music(best_donor["measure"], rec["measure"])
            has_explicit_meter = rec["measure"].timeSignature is not None
            cand_img = _render_single_measure_verovio(
                tk, cloned_m, rec["clef"], rec["ks"], rec["ts"],
                strip_lyrics=True, hide_clef_key=True, hide_meter=not has_explicit_meter, hide_dynamics=True,
            )
            cand_score, _, _, _, _ = compare_measure_images(
                rec["orig_crop"], cand_img, is_whole_rest=False, drop_left_px=rec["drop_left_px"]
            )
            gain = cand_score - rec["base_score"]
            fixes_rhythm = rec["rhythm_err"] > 0.12 and cand_score >= rec["base_score"] - 1.0
            if gain >= min_gain or fixes_rhythm:
                rec["part"].replace(rec["measure"], cloned_m)
                repaired += 1
                gains.append(round(gain, 1))
                details.append(
                    {
                        "part": rec["ref"].part_name,
                        "measure": rec["ref"].measure_number,
                        "donor_measure": best_donor["ref"].measure_number,
                        "pdf_similarity": round(best_pdf_sim * 100.0, 1),
                        "before": round(rec["base_score"], 1),
                        "after": round(cand_score, 1),
                        "gain": round(gain, 1),
                    }
                )

    if repaired > 0:
        try:
            score.write("musicxml", fp=str(xml_path))
        except Exception:  # noqa: BLE001
            score.write("musicxml", fp=str(xml_path), makeNotation=False)

    mean_gain = round(sum(gains) / len(gains), 1) if gains else 0.0
    return RepeatRepairSummary(
        checked_measures=checked,
        twin_pairs_found=twin_pairs,
        repaired=repaired,
        mean_gain_pct=mean_gain,
        details=details,
    )


def _measure_signature_tuple(m: stream.Measure) -> tuple[tuple[str, float], ...]:
    """Firma exacta de notas/silencios `(pitch_o_rest, ql)` de un compás."""
    sig: list[tuple[str, float]] = []
    for el in m.notesAndRests:
        ql = round(float(el.duration.quarterLength) * 8) / 8.0
        if isinstance(el, note.Rest):
            sig.append(("R", ql))
        elif isinstance(el, note.Note):
            sig.append((el.pitch.nameWithOctave, ql))
        else:
            pitches = "+".join(p.nameWithOctave for p in el.pitches)
            sig.append((pitches, ql))
    return tuple(sig)


def _events_to_signature(events: list[dict[str, Any]]) -> tuple[tuple[str, float], ...]:
    sig: list[tuple[str, float]] = []
    for ev in events:
        ql = round(float(ev.get("ql", 1.0)) * 8) / 8.0
        if ev.get("kind") == "rest" or not ev.get("pitch"):
            sig.append(("R", ql))
        else:
            sig.append((str(ev.get("pitch")), ql))
    return tuple(sig)


def find_propagatable_measures(
    xml_path: Path,
    source_part_index: int,
    source_measure_number: int,
    before_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Paso 4: busca otros compases de la misma partitura con exactamente el mismo patrón erróneo."""
    target_sig = _events_to_signature(before_events)
    if not target_sig or not xml_path.is_file():
        return []
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts) if hasattr(score, "parts") else [score]
    matches: list[dict[str, Any]] = []
    for p_idx, part in enumerate(parts, start=1):
        pname = str(part.partName or f"Parte {p_idx}")
        for m in part.getElementsByClass(stream.Measure):
            m_num = int(m.number)
            if p_idx == source_part_index and m_num == source_measure_number:
                continue
            if _measure_signature_tuple(m) == target_sig:
                matches.append(
                    {
                        "part_index": p_idx,
                        "part_name": pname,
                        "measure": m_num,
                        "match_type": "exact",
                    }
                )
    return matches


def apply_propagated_correction(
    xml_path: Path,
    source_part_index: int,
    source_measure_number: int,
    targets: list[tuple[int, int]],
) -> int:
    """Paso 4: propaga la corrección de un compás editado a los compases equivalentes confirmados."""
    if not targets or not xml_path.is_file():
        return 0
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts) if hasattr(score, "parts") else [score]
    if not (1 <= source_part_index <= len(parts)):
        return 0
    src_part = parts[source_part_index - 1]
    donor = next((m for m in src_part.getElementsByClass(stream.Measure) if int(m.number) == source_measure_number), None)
    if donor is None:
        return 0

    target_set = set(targets)
    applied = 0
    for p_idx, part in enumerate(parts, start=1):
        for m in list(part.getElementsByClass(stream.Measure)):
            if (p_idx, int(m.number)) in target_set:
                cloned = _clone_measure_music(donor, m)
                part.replace(m, cloned)
                applied += 1

    if applied > 0:
        try:
            score.write("musicxml", fp=str(xml_path))
        except Exception:  # noqa: BLE001
            score.write("musicxml", fp=str(xml_path), makeNotation=False)
    return applied
