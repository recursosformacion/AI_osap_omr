"""Pruebas de extracción híbrida (PDF vectorial + escaneo OCR) y auto-reparación por Diff óptico."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from music21 import clef, converter, key, meter, note, stream
from PIL import Image

from osap_omr.metadata_ocr import extract_score_metadata
from osap_omr.visual_verify import (
    MeasureVisualRef,
    _render_single_measure_verovio,
    repair_suspicious_measures_via_optical_diff,
)


def test_vector_pdf_metadata_extracts_exact_unicode_without_ocr(tmp_path: Path) -> None:
    """En un PDF digital con texto vectorial, extrae título/compositor exactos con tildes y 'ç'."""
    pdf_path = tmp_path / "digital_score.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((220, 60), "Cançó a la Verge", fontsize=20)
    page.insert_text((430, 95), "Pau Casals", fontsize=12)
    page.insert_text((60, 125), "Poco andante", fontsize=11)
    doc.save(str(pdf_path))
    pix = page.get_pixmap(dpi=300)
    img_path = tmp_path / "page_001.png"
    pix.save(str(img_path))
    doc.close()

    meta = extract_score_metadata(img_path, first_staff_y_top=600, pdf_path=pdf_path, page_number=1, dpi=300)
    assert meta.title == "Cançó a la Verge"
    assert meta.composer == "Pau Casals"
    assert meta.tempo == "Poco andante"


def test_optical_diff_self_repair_fixes_half_duration_measure(tmp_path: Path) -> None:
    """La auto-reparación por hipótesis corrige un compás con duraciones a la mitad si mejora el Diff óptico."""
    import verovio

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

    # 1. Compás "verdadero" (4 negras en 4/4, compás 2) -> lo renderizamos como imagen "PDF original"
    m_true = stream.Measure(number=2)
    for p in ("C5", "E5", "G5", "C5"):
        m_true.append(note.Note(p, quarterLength=1.0))

    true_img = _render_single_measure_verovio(
        tk, m_true, clef.TrebleClef(), key.KeySignature(0), meter.TimeSignature("4/4"),
        strip_lyrics=True, hide_clef_key=True, hide_meter=True, hide_dynamics=True,
    )
    # Colocar en una página blanca sintética (con un compás 1 previo a la izquierda para no ser el 1º del sistema)
    page_img = Image.new("RGB", (true_img.width + 200, true_img.height + 120), (255, 255, 255))
    page_img.paste(true_img, (140, 40))
    page_path = tmp_path / "page_001.png"
    page_img.save(str(page_path))

    # 2. Compás 2 "erróneo" del OMR (4 corcheas = 2 pulsos en 4/4, mitad de duración)
    s_bad = stream.Score()
    p_bad = stream.Part(id="P1")
    p_bad.partName = "Soprano"
    m1 = stream.Measure(number=1)
    m1.append(clef.TrebleClef())
    m1.append(key.KeySignature(0))
    m1.append(meter.TimeSignature("4/4"))
    m1.append(note.Rest(quarterLength=4.0))
    m_bad = stream.Measure(number=2)
    for p in ("C5", "E5", "G5", "C5"):
        m_bad.append(note.Note(p, quarterLength=0.5))
    p_bad.append([m1, m_bad])
    s_bad.append(p_bad)
    xml_path = tmp_path / "bad.musicxml"
    s_bad.write("musicxml", fp=str(xml_path))

    ref1 = MeasureVisualRef(
        part_index=1, part_name="Soprano", measure_number=1,
        page_image_path=page_path, x0=20, x1=120, y_top=52, y_bottom=40 + true_img.height - 12, line_spacing=10.0,
    )
    ref2 = MeasureVisualRef(
        part_index=1,
        part_name="Soprano",
        measure_number=2,
        page_image_path=page_path,
        x0=140,
        x1=140 + true_img.width,
        y_top=40 + 12,
        y_bottom=40 + true_img.height - 12,
        line_spacing=10.0,
    )
    summary = repair_suspicious_measures_via_optical_diff(
        xml_path, [ref1, ref2], trigger_threshold=99.0, min_gain=1.0, max_repairs=4
    )
    assert summary.checked == 1
    assert summary.repaired == 1
    assert summary.details[0]["hypothesis"] == "duration_x2"

    fixed = converter.parse(str(xml_path))
    m2_fixed = list(fixed.parts[0].getElementsByClass("Measure"))[1]
    assert float(m2_fixed.duration.quarterLength) == 4.0
