"""Estudio profundo dirigido (Fase 2) y exportación limpia de MusicXML a PDF (Verovio)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from music21 import converter, note
from PIL import Image, ImageFilter, ImageOps

from osap_omr.assembler import StaffOmrResult, assemble_score
from osap_omr.correction_memory import apply_learned_corrections
from osap_omr.engines import run_engine_batch
from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
from osap_omr.metadata_ocr import ScoreMetadata
from osap_omr.music_rules import VOCAL_RANGES_MIDI
from osap_omr.postprocess import AuditReport, audit_musicxml
from osap_omr.repeat_repair import repair_repeated_passages_from_pdf
from osap_omr.visual_verify import repair_suspicious_measures_via_optical_diff, run_visual_verification


@dataclass
class DeepStudyPlan:
    recommended: bool
    problematic_measures: int
    problematic_staves: int
    estimated_seconds: int
    reason: str
    applied: bool = False
    staves_reanalyzed: int = 0
    staves_improved: int = 0
    octave_fixes: int = 0
    rhythm_before: float | None = None
    rhythm_after: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_deep_study(
    report: AuditReport,
    visual_dict: dict[str, Any] | None,
    *,
    total_staves: int,
) -> DeepStudyPlan:
    """Evalúa si conviene ofrecer un segundo estudio profundo y calcula su tiempo aproximado."""
    rhythm_issues = [i for i in report.issues if i.kind in ("duration_short", "duration_long")]
    vocal_leaps = [
        i for i in report.issues if i.kind == "large_leap" and i.part_name in VOCAL_RANGES_MIDI
    ]
    suspicious = int((visual_dict or {}).get("suspicious_measures") or 0)
    problematic_measures = len({(i.part_index, i.measure_number) for i in rhythm_issues + vocal_leaps})
    problematic_measures = max(problematic_measures, suspicious)

    # Estimación conservadora de pentagramas afectados (al menos 1 si hay incidencias)
    if problematic_measures == 0:
        prob_staves = 0
    else:
        prob_staves = min(max(1, total_staves), max(1, min(12, (problematic_measures + 1) // 2)))

    recommended = (
        report.rhythm_accuracy_pct < 98.0
        or len(rhythm_issues) >= 2
        or len(vocal_leaps) >= 2
        or suspicious >= 2
    )
    est_s = max(15, round(prob_staves * 10 + max(8, report.total_measures * 0.12))) if recommended else 0

    if not recommended:
        reason = "Calidad óptima en primera pasada; no requiere estudio profundo."
    else:
        parts_msg: list[str] = []
        if rhythm_issues:
            parts_msg.append(f"{len(rhythm_issues)} compases con descuadre rítmico")
        if vocal_leaps:
            parts_msg.append(f"{len(vocal_leaps)} saltos vocales fuera de tesitura")
        if suspicious:
            parts_msg.append(f"{suspicious} compases ópticamente sospechosos")
        reason = "Detectados " + ", ".join(parts_msg) + "."

    return DeepStudyPlan(
        recommended=recommended,
        problematic_measures=problematic_measures,
        problematic_staves=prob_staves,
        estimated_seconds=est_s,
        reason=reason,
    )


def _enhance_staff_image(src: Path, dst: Path) -> Path:
    """Genera una variante de contraste adaptativo + nitidez + escala 1.12x para re-OMR difícil."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("L")
    img = ImageOps.autocontrast(img, cutoff=1)
    img = img.filter(ImageFilter.SHARPEN)
    new_w = max(1, round(img.width * 1.12))
    new_h = max(1, round(img.height * 1.12))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    img.save(dst)
    return dst


def _staff_xml_quality(xml_path: Path) -> tuple[int, int]:
    """Devuelve `(num_errores_ritmicos, -num_notas)` para comparar dos lecturas (menor es mejor)."""
    try:
        rep = audit_musicxml(xml_path)
        rhythm_errs = sum(1 for i in rep.issues if i.kind in ("duration_short", "duration_long"))
        return (rhythm_errs, -rep.total_notes)
    except Exception:  # noqa: BLE001
        return (999, 0)


# Tesituras extremas por cuerda: fuera de estos límites una nota en coro es casi seguro un error de octava OMR
_EXTREME_VOCAL_RANGES: dict[str, tuple[int, int]] = {
    "Soprano": (57, 83),  # A3 .. B5
    "Mezzosoprano": (55, 80),  # G3 .. G#5
    "Contralto": (52, 76),  # E3 .. E5
    "Alto": (52, 76),
    "Tenor": (45, 72),  # A2 .. C5
    "Bajo": (36, 67),  # C2 .. G4
    "Bass": (36, 67),
}


def repair_vocal_octave_outliers(xml_path: Path) -> int:
    """Corrige errores de octava en partes vocales:

    1. Pasada de tesitura extrema: notas estrictamente fuera del rango físico/habitual de la cuerda
       (incluso cuando van varias seguidas en el mismo compás, típico en sistemas apretados de 6 pentagramas)
       se desplazan ±12/±24 semitonos hacia la mediana de la voz.
    2. Pasada de saltos aislados: notas fuera de la zona cómoda con salto >= 11 semitonos respecto a sus vecinas.
    """
    score = converter.parse(str(xml_path), forceSource=True)
    fixes = 0
    for part in score.parts:
        pname = str(part.partName or "")
        rng = VOCAL_RANGES_MIDI.get(pname)
        ext = _EXTREME_VOCAL_RANGES.get(pname)
        if rng is None and ext is None:
            continue
        lo, hi = rng if rng is not None else ext  # type: ignore[misc]
        ext_lo, ext_hi = ext if ext is not None else (lo - 3, hi + 3)

        notes = [n for n in part.recurse().notes if isinstance(n, note.Note)]
        if not notes:
            continue
        in_range_midis = [int(n.pitch.midi) for n in notes if ext_lo <= int(n.pitch.midi) <= ext_hi]
        part_med = float(np.median(in_range_midis)) if in_range_midis else (lo + hi) / 2.0

        # Pasada 1: corregir cualquier nota fuera de tesitura extrema (aunque haya varias consecutivas)
        for n in notes:
            midi = int(n.pitch.midi)
            if ext_lo <= midi <= ext_hi:
                continue
            best_cand = midi
            best_dist = abs(midi - part_med)
            for shift in (-24, -12, 12, 24):
                cand = midi + shift
                if ext_lo <= cand <= ext_hi:
                    d = abs(cand - part_med)
                    if d < best_dist:
                        best_dist = d
                        best_cand = cand
            if best_cand != midi:
                n.pitch.midi = best_cand
                fixes += 1

        # Pasada 2: saltos aislados >= 11 semitonos fuera de la zona cómoda
        for idx, n in enumerate(notes):
            midi = int(n.pitch.midi)
            if lo <= midi <= hi:
                continue
            neighbors: list[int] = []
            if idx > 0:
                neighbors.append(int(notes[idx - 1].pitch.midi))
            if idx + 1 < len(notes):
                neighbors.append(int(notes[idx + 1].pitch.midi))
            if not neighbors:
                continue
            avg_nb = sum(neighbors) / len(neighbors)
            if abs(midi - avg_nb) < 11:
                continue
            for shift in (-12, 12):
                cand = midi + shift
                if lo <= cand <= hi and abs(cand - avg_nb) <= 7:
                    n.pitch.midi = cand
                    fixes += 1
                    break
    if fixes > 0:
        score.write("musicxml", fp=str(xml_path))
    return fixes


def run_deep_study_on_job(
    job_dir: Path,
    pdf_path: Path,
    *,
    score_metadata: ScoreMetadata | None,
    extract_lyrics: bool,
    bars_per_system: int,
    prev_report: AuditReport,
    prev_visual: dict[str, Any] | None,
) -> tuple[Path, Path | None, AuditReport, dict[str, Any] | None, DeepStudyPlan]:
    """Ejecuta Estudio Profundo (Fase 2) SOLO sobre los pentagramas con incidencias."""
    pages_dir = job_dir / "pages"
    staves_dir = job_dir / "staves"
    omr_dir = job_dir / "omr"
    deep_dir = job_dir / "omr_deep"

    # Reconstruir los StaffOmrResult existentes desde pages/ + staves/ + omr/
    staff_results: list[StaffOmrResult] = []
    for p_img in sorted(pages_dir.glob("page_*.png")):
        pnum = int(p_img.stem.split("_")[1])
        arr = np.asarray(Image.open(p_img).convert("L"))
        staves = detect_staves(arr)
        systems = group_staves_into_systems(arr, staves)
        crops = crop_staff_images(p_img, systems, staves_dir, pnum)
        for c in crops:
            xml_p = omr_dir / f"{c.crop_path.stem}.musicxml"
            if xml_p.is_file():
                staff_results.append(StaffOmrResult(pnum, c.system_index, c.staff_index, xml_p, c))

    if not staff_results:
        raise RuntimeError("No se encontraron pentagramas procesados para el estudio profundo.")

    # Seleccionar SOLO los pentagramas con errores rítmicos en su XML individual (máx 12 para acotar tiempo)
    flagged_indices: list[int] = []
    for idx, sr in enumerate(staff_results):
        errs, _neg_n = _staff_xml_quality(sr.xml_path)
        if errs > 0:
            flagged_indices.append(idx)
    flagged_indices = flagged_indices[:12]

    staves_improved = 0
    if flagged_indices:
        enhanced_imgs: list[Path] = []
        for idx in flagged_indices:
            sr = staff_results[idx]
            if sr.crop is not None and sr.crop.crop_path.is_file():
                enh = _enhance_staff_image(sr.crop.crop_path, deep_dir / sr.crop.crop_path.name)
                enhanced_imgs.append(enh)
        if enhanced_imgs:
            batch_out = run_engine_batch("homr", enhanced_imgs, deep_dir)
            for idx, (_img_p, new_xml, _err) in zip(flagged_indices, batch_out, strict=False):
                if new_xml is None or not new_xml.is_file():
                    continue
                old_score = _staff_xml_quality(staff_results[idx].xml_path)
                new_score = _staff_xml_quality(new_xml)
                if new_score < old_score:
                    staff_results[idx] = StaffOmrResult(
                        page_number=staff_results[idx].page_number,
                        system_index=staff_results[idx].system_index,
                        staff_index=staff_results[idx].staff_index,
                        xml_path=new_xml,
                        crop=staff_results[idx].crop,
                    )
                    staves_improved += 1

    assembled_xml = job_dir / f"{pdf_path.stem}_assembled.musicxml"
    backup_xml = job_dir / f"{pdf_path.stem}_assembled_pre_deep.musicxml"
    if assembled_xml.is_file():
        backup_xml.write_bytes(assembled_xml.read_bytes())

    asm = assemble_score(
        staff_results,
        assembled_xml,
        title=pdf_path.stem.replace("_", " ").title(),
        score_metadata=score_metadata,
        extract_lyrics=extract_lyrics,
        bars_per_system=bars_per_system,
        pdf_path=pdf_path if pdf_path.is_file() else None,
        pdf_dpi=300,
    )
    octave_fixes = repair_vocal_octave_outliers(assembled_xml)
    apply_learned_corrections(assembled_xml)
    if asm.measure_refs:
        opt_rep = repair_suspicious_measures_via_optical_diff(assembled_xml, asm.measure_refs, max_repairs=32)
        rep_rep = repair_repeated_passages_from_pdf(assembled_xml, asm.measure_refs, max_repairs=24)
        octave_fixes += opt_rep.repaired + rep_rep.repaired
    new_report = audit_musicxml(assembled_xml)

    # No aceptar un re-ensamblado que empeore la exactitud rítmica previa sin aportar mejoras de octava
    if (
        backup_xml.is_file()
        and new_report.rhythm_accuracy_pct < prev_report.rhythm_accuracy_pct - 0.05
        and octave_fixes == 0
    ):
        assembled_xml.write_bytes(backup_xml.read_bytes())
        octave_fixes = repair_vocal_octave_outliers(assembled_xml)
        new_report = audit_musicxml(assembled_xml)
    backup_xml.unlink(missing_ok=True)

    diff_html: Path | None = None
    vis_dict: dict[str, Any] | None = None
    if asm.measure_refs:
        diff_html = job_dir / "visual_diff.html"
        extra_warns = asm.musical_rules.homophonic_rest_warnings if asm.musical_rules else None
        vis = run_visual_verification(
            assembled_xml, asm.measure_refs, new_report, diff_html, extra_warnings=extra_warns
        )
        vis_dict = vis.to_dict()

    post_plan = assess_deep_study(new_report, vis_dict, total_staves=len(staff_results))
    post_plan.applied = True
    post_plan.recommended = False
    post_plan.staves_reanalyzed = len(flagged_indices)
    post_plan.staves_improved = staves_improved
    post_plan.octave_fixes = octave_fixes
    post_plan.rhythm_before = prev_report.rhythm_accuracy_pct
    post_plan.rhythm_after = new_report.rhythm_accuracy_pct
    post_plan.reason = (
        f"Estudio profundo completado: {len(flagged_indices)} pentagramas reanalizados, "
        f"{staves_improved} mejorados, {octave_fixes} saltos de octava corregidos "
        f"(exactitud {prev_report.rhythm_accuracy_pct}% → {new_report.rhythm_accuracy_pct}%)."
    )
    return assembled_xml, diff_html, new_report, vis_dict, post_plan


def render_musicxml_to_pdf(xml_path: Path, out_pdf_path: Path) -> Path:
    """Renderiza cualquier MusicXML (original o editado en MuseEncore) a un PDF limpio multipágina."""
    import verovio

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit(False)
    res_dir = Path(verovio.__file__).resolve().parent / "data"
    if res_dir.is_dir():
        tk.setResourcePath(str(res_dir))
    tk.setOptions(
        {
            "pageWidth": 2100,
            "pageHeight": 2970,
            "scale": 40,
            "adjustPageHeight": False,
            "footer": "none",
            "header": "auto",
            "breaks": "auto",
        }
    )
    if not tk.loadFile(str(xml_path)):
        raise RuntimeError("Verovio no pudo cargar el MusicXML para generar el PDF.")

    page_count = max(1, int(tk.getPageCount()))
    doc = pymupdf.open()
    try:
        from osap_omr.video_synth import _svg_to_png_bytes

        for pno in range(1, page_count + 1):
            svg_str = tk.renderToSVG(pno)
            png_bytes = _svg_to_png_bytes(svg_str, width=1654)
            # A4 en puntos PDF (595.28 x 841.89)
            page = doc.new_page(width=595.28, height=841.89)
            page.insert_image(page.rect, stream=png_bytes)
        out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_pdf_path), deflate=True)
    finally:
        doc.close()
    return out_pdf_path
