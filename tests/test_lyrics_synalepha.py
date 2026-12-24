"""Pruebas de alineación espacial de letra coral por posición X real del PDF y sinalefas."""

from __future__ import annotations

from pathlib import Path

from music21 import note, stream
from PIL import Image, ImageDraw

from osap_omr.layout import StaffCrop
from osap_omr.lyrics import (
    LyricToken,
    attach_lyrics_to_measures,
    detect_measure_notehead_xs,
)


def test_synalepha_merges_vowel_pairs_without_tofu_char() -> None:
    # Compás 1 de Cançó a la Verge: 4 corcheas con "Vos-tre_al-ta_o-lo-" (6 sílabas OCR)
    m = stream.Measure(number=1)
    for p in ("E5", "E5", "D5", "D5"):
        m.append(note.Note(p, quarterLength=0.5))

    tokens = [
        LyricToken(text="Vos", x_rel=0.10, syllabic="begin", verse=1),
        LyricToken(text="tre", x_rel=0.30, syllabic="end", verse=1),
        LyricToken(text="al", x_rel=0.38, syllabic="begin", verse=1),
        LyricToken(text="ta", x_rel=0.58, syllabic="end", verse=1),
        LyricToken(text="o", x_rel=0.65, syllabic="begin", verse=1),
        LyricToken(text="lo", x_rel=0.85, syllabic="middle", verse=1),
    ]

    attached = attach_lyrics_to_measures([m], tokens)
    assert attached == 4
    texts = [n.lyrics[0].text for n in m.notes]
    assert texts == ["Vos", "tre_al", "ta_o", "lo"]


def test_spatial_real_note_xs_handles_synalepha_and_melisma_together() -> None:
    # 4 notas con 4 sílabas totales, pero la nota 2 lleva sinalefa (tre_al) y la nota 3 es melisma (sin letra)
    m = stream.Measure(number=1)
    for p in ("E5", "E5", "D5", "C5"):
        m.append(note.Note(p, quarterLength=0.5))

    real_note_xs = [0.15, 0.40, 0.65, 0.88]
    tokens = [
        LyricToken(text="Vos", x_rel=0.14, syllabic="begin", verse=1),
        LyricToken(text="tre", x_rel=0.36, syllabic="end", verse=1),
        LyricToken(text="al", x_rel=0.44, syllabic="begin", verse=1),
        LyricToken(text="ros", x_rel=0.87, syllabic="end", verse=1),
    ]

    attached = attach_lyrics_to_measures([m], tokens, real_note_xs=real_note_xs)
    assert attached == 3
    texts = [n.lyrics[0].text if n.lyrics else None for n in m.notes]
    assert texts == ["Vos", "tre_al", None, "ros"]


def test_detect_measure_notehead_xs_on_synthetic_staff(tmp_path: Path) -> None:
    # Imagen sintética de 1 compás (400×120 px) con 5 líneas de pentagrama y 4 notas en X conocidas
    img = Image.new("L", (400, 120), 255)
    draw = ImageDraw.Draw(img)
    for y in (40, 50, 60, 70, 80):
        draw.line([(0, y), (399, y)], fill=0, width=1)
    true_xs = [80, 165, 250, 335]
    for cx in true_xs:
        draw.ellipse([(cx - 6, 55), (cx + 6, 65)], fill=0)
        draw.line([(cx + 5, 25), (cx + 5, 60)], fill=0, width=2)

    img_path = tmp_path / "page.png"
    img.save(img_path)

    crop = StaffCrop(
        system_index=0,
        staff_index=0,
        crop_path=img_path,
        staff_y_top=40,
        staff_y_bottom=80,
        staff_x_left=0,
        staff_x_right=400,
        line_spacing=10.0,
        page_image_path=img_path,
        page_y_top=40,
        page_y_bottom=80,
        measure_bounds_x=[0, 10, 400],
    )
    detected = detect_measure_notehead_xs(crop, 1, 4, expected_measures=2)
    assert detected is not None
    assert len(detected) == 4
    expected_rel = [(cx - 10) / 390.0 for cx in true_xs]
    for got, exp in zip(detected, expected_rel, strict=True):
        assert abs(got - exp) < 0.04


def test_postprocess_expands_synalepha_to_musicxml_elision(tmp_path: Path) -> None:
    from xml.etree import ElementTree as ET

    from osap_omr.assembler import _postprocess_musicxml_layout

    xml_file = tmp_path / "syn.musicxml"
    xml_file.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Voz</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <note>
        <pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type>
        <lyric number="1"><syllabic>middle</syllabic><text>tre_al</text></lyric>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type>
        <lyric number="1"><syllabic>single</syllabic><text>que_ens</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
""",
        encoding="utf-8",
    )
    _postprocess_musicxml_layout(
        xml_file,
        title="Test",
        subtitle=None,
        composer=None,
        max_staves=1,
        hidden_measures_by_part_idx={},
        shown_measures_by_part_idx={},
    )
    root = ET.parse(xml_file).getroot()
    lyrics = root.findall(".//lyric")
    assert len(lyrics) == 2
    assert lyrics[0].attrib.get("number") == "1"
    assert [(c.tag, c.text) for c in lyrics[0]] == [
        ("syllabic", "end"),
        ("text", "tre"),
        ("elision", " "),
        ("syllabic", "begin"),
        ("text", "al"),
    ]
    assert [(c.tag, c.text) for c in lyrics[1]] == [
        ("syllabic", "single"),
        ("text", "que"),
        ("elision", " "),
        ("syllabic", "single"),
        ("text", "ens"),
    ]


def test_detect_hairpins_crescendo_and_diminuendo(tmp_path: Path) -> None:
    from osap_omr.above_staff import detect_hairpins_in_system

    # 2 compases (0..300 y 300..600), pentagrama en y=90..130 (ls=10)
    img = Image.new("L", (600, 180), 255)
    draw = ImageDraw.Draw(img)
    for y in (90, 100, 110, 120, 130):
        draw.line([(0, y), (599, y)], fill=0, width=1)
    # Compás 0: crescendo '<' en y=60..76 (cerrado a la izquierda x=50, abierto a la derecha x=250)
    draw.line([(50, 68), (250, 60)], fill=0, width=2)
    draw.line([(50, 68), (250, 76)], fill=0, width=2)
    # Compás 1: diminuendo '>' en y=60..76 (abierto a la izquierda x=350, cerrado a la derecha x=550)
    draw.line([(350, 60), (550, 68)], fill=0, width=2)
    draw.line([(350, 76), (550, 68)], fill=0, width=2)

    img_path = tmp_path / "hairpins.png"
    img.save(img_path)
    crop = StaffCrop(
        system_index=0,
        staff_index=0,
        crop_path=img_path,
        staff_y_top=90,
        staff_y_bottom=130,
        staff_x_left=0,
        staff_x_right=600,
        line_spacing=10.0,
        page_image_path=img_path,
        page_y_top=90,
        page_y_bottom=130,
        measure_bounds_x=[0, 300, 600],
    )
    anns = detect_hairpins_in_system(crop, expected_measures=2)
    assert [(a.measure_index, a.kind) for a in anns] == [(0, "crescendo"), (1, "diminuendo")]


def test_fallback_non_synalepha_merge_records_high_uncertainty_without_elision() -> None:
    """Prioridad 2: fusión forzada sin sinalefa en modo fallback NO crea elisión y registra incidencia."""
    from osap_omr.lyrics import LyricVerseAudit

    m = stream.Measure(number=3)
    for p in ("C5", "D5"):
        m.append(note.Note(p, quarterLength=1.0))

    # 3 sílabas que NO forman sinalefa vocálica (todas terminan y empiezan por consonante)
    tokens = [
        LyricToken(text="sol", x_rel=0.15, syllabic="single", verse=1),
        LyricToken(text="mar", x_rel=0.45, syllabic="single", verse=1),
        LyricToken(text="luz", x_rel=0.80, syllabic="single", verse=1),
    ]
    audit_entries: list[LyricVerseAudit] = []
    attached = attach_lyrics_to_measures([m], tokens, real_note_xs=None, audit_out=audit_entries)

    assert attached == 2
    texts = [n.lyrics[0].text for n in m.notes]
    # Ninguna sílaba lleva '_' (no se inventa elisión)
    assert all("_" not in t for t in texts)
    assert len(audit_entries) == 1
    entry = audit_entries[0]
    assert entry.measure_number == 3
    assert entry.verse == 1
    assert entry.alignment_mode == "fallback"
    assert entry.recognized_syllables == 3
    assert entry.attached_syllables == 2
    assert entry.elisions_detected == 0
    assert any(
        inc.kind == "fallback_non_synalepha_merge" and inc.uncertainty == "high"
        for inc in entry.incidences
    )


def test_build_lyrics_audit_report_tracks_spatial_fallback_elisions_and_melismas() -> None:
    """Prioridad 3: el informe de calidad desglosa por voz, compás y verso."""
    from osap_omr.lyrics import LyricVerseAudit, build_lyrics_audit_report

    m1 = stream.Measure(number=1)
    for p in ("E5", "E5", "D5", "C5"):
        m1.append(note.Note(p, quarterLength=0.5))
    # Compás 1 (espacial): 1 elisión real (tre_al) y 1 melisma (nota 3 vacía)
    audits: list[LyricVerseAudit] = []
    attach_lyrics_to_measures(
        [m1],
        [
            LyricToken(text="Vos", x_rel=0.14, syllabic="begin", verse=1),
            LyricToken(text="tre", x_rel=0.37, syllabic="end", verse=1),
            LyricToken(text="al", x_rel=0.43, syllabic="begin", verse=1),
            LyricToken(text="ros", x_rel=0.88, syllabic="end", verse=1),
        ],
        real_note_xs=[0.15, 0.40, 0.65, 0.88],
        audit_out=audits,
    )

    m2 = stream.Measure(number=2)
    for p in ("G4", "A4"):
        m2.append(note.Note(p, quarterLength=1.0))
    # Compás 2 (fallback): fusión forzada sin sinalefa
    attach_lyrics_to_measures(
        [m2],
        [
            LyricToken(text="sol", x_rel=0.1, syllabic="single", verse=1),
            LyricToken(text="mar", x_rel=0.3, syllabic="single", verse=1),
            LyricToken(text="luz", x_rel=0.8, syllabic="single", verse=1),
        ],
        real_note_xs=None,
        audit_out=audits,
    )

    report = build_lyrics_audit_report({(1, "Voz 1"): audits})
    totals = report["totals"]
    assert totals["entries"] == 2
    assert totals["recognized_syllables"] == 7
    assert totals["attached_syllables"] == 5
    assert totals["elisions_detected"] == 1
    assert totals["melismas_count"] == 1
    assert totals["spatial_aligned"] == 1
    assert totals["fallback_aligned"] == 1
    assert totals["high_uncertainty_count"] == 1
    assert report["by_part"][0]["part_name"] == "Voz 1"
    assert len(report["by_part"][0]["measures"]) == 2


def test_postprocess_musicxml_three_component_elisions_four_verses_punctuation_and_extend(
    tmp_path: Path,
) -> None:
    """Prioridad 4: múltiples elisiones, 3 componentes, 4 versos, puntuación, melisma y <extend>."""
    from xml.etree import ElementTree as ET

    from osap_omr.assembler import _postprocess_musicxml_layout

    xml_file = tmp_path / "complex_lyrics.musicxml"
    xml_file.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Soprano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <note>
        <pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type>
        <lyric number="1"><syllabic>middle</syllabic><text>de_la_al</text></lyric>
        <lyric number="2"><syllabic>single</syllabic><text>no_es,</text></lyric>
        <lyric number="3"><syllabic>end</syllabic><text>da_y;</text><extend type="start"/></lyric>
        <lyric number="4"><syllabic>begin</syllabic><text>su_a</text><end-line/></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type>
        <lyric number="3"><extend type="stop"/></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
""",
        encoding="utf-8",
    )

    _postprocess_musicxml_layout(
        xml_file,
        title="Complex",
        subtitle=None,
        composer=None,
        max_staves=1,
        hidden_measures_by_part_idx={},
        shown_measures_by_part_idx={},
    )
    root = ET.parse(xml_file).getroot()
    notes = root.findall(".//measure/note")
    assert len(notes) == 2

    n0_lyrics = notes[0].findall("lyric")
    assert [l.attrib.get("number") for l in n0_lyrics] == ["1", "2", "3", "4"]

    # Verso 1: 3 componentes ("de_la_al") -> 2 <elision> y 3 <text>
    assert [(c.tag, c.text) for c in n0_lyrics[0]] == [
        ("syllabic", "end"),
        ("text", "de"),
        ("elision", " "),
        ("syllabic", "single"),
        ("text", "la"),
        ("elision", " "),
        ("syllabic", "begin"),
        ("text", "al"),
    ]
    # Verso 2: puntuación pegada conservada ("no_es,")
    assert [(c.tag, c.text) for c in n0_lyrics[1]] == [
        ("syllabic", "single"),
        ("text", "no"),
        ("elision", " "),
        ("syllabic", "single"),
        ("text", "es,"),
    ]
    # Verso 3: puntuación + <extend type="start"/> preservado al final
    assert [(c.tag, c.text, c.attrib) for c in n0_lyrics[2]] == [
        ("syllabic", "end", {}),
        ("text", "da", {}),
        ("elision", " ", {}),
        ("syllabic", "single", {}),
        ("text", "y;", {}),
        ("extend", None, {"type": "start"}),
    ]
    # Verso 4: <end-line/> preservado
    assert [(c.tag, c.text) for c in n0_lyrics[3]] == [
        ("syllabic", "single"),
        ("text", "su"),
        ("elision", " "),
        ("syllabic", "begin"),
        ("text", "a"),
        ("end-line", None),
    ]
    # Nota 2: melisma con <extend type="stop"/> intacto
    n1_ext = notes[1].find("lyric/extend")
    assert n1_ext is not None and n1_ext.attrib.get("type") == "stop"


def _build_synthetic_score_pdf(out_pdf: Path) -> None:
    """Crea un PDF digital real (vectorial) con sistema coral (Voz + Acompañamiento), 2 compases y elisiones."""
    import pymupdf

    doc = pymupdf.open()
    # Página en puntos (600 x 320 pt -> a 300 DPI = 2500 x 1333 px)
    page = doc.new_page(width=600, height=320)
    x_left, x_mid, x_right = 60.0, 380.0, 540.0

    # Pentagrama 1 (Voz): y=80..104 (ls=6 pt -> 25 px a 300 DPI)
    for y in (80.0, 86.0, 92.0, 98.0, 104.0):
        page.draw_line((x_left, y), (x_right, y), color=(0, 0, 0), width=0.8)
    # Pentagrama 2 (Acompañamiento): y=170..194
    for y in (170.0, 176.0, 182.0, 188.0, 194.0):
        page.draw_line((x_left, y), (x_right, y), color=(0, 0, 0), width=0.8)
    # Barras de sistema y compás conectando ambos pentagramas
    for bx in (x_left, x_mid, x_right):
        page.draw_line((bx, 80.0), (bx, 194.0), color=(0, 0, 0), width=1.4)

    # 4 cabezas de nota en el compás 1 y 1 blanca en el compás 2 (en ambos pentagramas)
    note_xs_m1 = [130.0, 200.0, 275.0, 345.0]
    for staff_y in (89.0, 179.0):
        for nx in note_xs_m1:
            page.draw_oval(
                pymupdf.Rect(nx - 3.5, staff_y, nx + 3.5, staff_y + 6.0),
                color=(0, 0, 0),
                fill=(0, 0, 0),
            )
            page.draw_line((nx + 3.2, staff_y - 16.0), (nx + 3.2, staff_y + 3.0), color=(0, 0, 0), width=0.9)
        page.draw_oval(
            pymupdf.Rect(445.0, staff_y, 453.0, staff_y + 6.0),
            color=(0, 0, 0),
            fill=(0, 0, 0),
        )
        page.draw_line((452.5, staff_y - 16.0), (452.5, staff_y + 3.0), color=(0, 0, 0), width=0.9)

    # Letra vectorial debajo del pentagrama 1 (y=128):
    # Compás 1: "Vos-" en n0, "tre" + "al-" bajo n1 (elisión), "ta" + "o-" bajo n2 (elisión), "lo-" en n3
    # Compás 2: "rós" en n0
    words_m1 = [
        (120.0, "Vos-"),
        (188.0, "tre"),
        (206.0, "al-"),
        (264.0, "ta"),
        (281.0, "o-"),
        (336.0, "lo-"),
    ]
    for wx, txt in words_m1:
        page.insert_text((wx, 128.0), txt, fontsize=10, fontname="helv", color=(0, 0, 0))
    page.insert_text((440.0, 128.0), "rós", fontsize=10, fontname="helv", color=(0, 0, 0))

    doc.save(str(out_pdf))
    doc.close()


def _write_two_measure_staff_xml(out_xml: Path) -> None:
    from music21 import meter

    sc = stream.Score()
    p = stream.Part(id="P1")
    m1 = stream.Measure(number=1)
    m1.insert(0, meter.TimeSignature("2/4"))
    for pitch_name in ("E5", "E5", "D5", "D5"):
        m1.append(note.Note(pitch_name, quarterLength=0.5))
    m2 = stream.Measure(number=2)
    m2.append(note.Note("C5", quarterLength=2.0))
    p.append(m1)
    p.append(m2)
    sc.insert(0, p)
    sc.write("musicxml", fp=str(out_xml))


def test_e2e_digital_pdf_to_musicxml_with_elisions(tmp_path: Path) -> None:
    """Prioridad 1 (PDF digital): flujo real PDF -> layout -> extracción vectorial -> assemble -> MusicXML."""
    from xml.etree import ElementTree as ET

    import numpy as np

    from osap_omr.assembler import StaffOmrResult, assemble_score
    from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
    from osap_omr.preprocess import prepare_pdf_pages

    pdf_path = tmp_path / "digital_score.pdf"
    _build_synthetic_score_pdf(pdf_path)

    pages = prepare_pdf_pages(pdf_path, tmp_path / "pages", dpi=300)
    assert len(pages) == 1
    arr = np.asarray(Image.open(pages[0].image_path).convert("L"))
    staves = detect_staves(arr)
    assert len(staves) == 2
    systems = group_staves_into_systems(arr, staves)
    crops = crop_staff_images(pages[0].image_path, systems, tmp_path / "crops", 1)
    assert len(crops) == 2

    staff_xml = tmp_path / "staff_0.musicxml"
    _write_two_measure_staff_xml(staff_xml)
    out_xml = tmp_path / "assembled_digital.musicxml"

    asm = assemble_score(
        [StaffOmrResult(page_number=1, system_index=0, staff_index=0, xml_path=staff_xml, crop=crops[0])],
        out_xml,
        title="Digital E2E",
        extract_lyrics=True,
        pdf_path=pdf_path,
        pdf_dpi=300,
    )
    assert out_xml.is_file()
    assert asm.lyrics_audit is not None
    assert asm.lyrics_audit["totals"]["elisions_detected"] >= 2
    assert asm.lyrics_audit["totals"]["high_uncertainty_count"] == 0

    root = ET.parse(out_xml).getroot()
    elisions = root.findall(".//lyric/elision")
    assert len(elisions) >= 2
    lyric_texts = [
        "".join(c.text or "" for c in lyr if c.tag in ("text", "elision"))
        for lyr in root.findall(".//measure[@number='1']//lyric")
    ]
    assert any("tre" in t and "al" in t for t in lyric_texts)
    assert any("ta" in t and "o" in t for t in lyric_texts)


def test_e2e_scanned_jpg_to_pdf_to_musicxml_with_ocr_elisions(tmp_path: Path) -> None:
    """Prioridad 1 + 5 (escaneado/JPG): JPG -> normalize_score_input_to_pdf -> layout -> OCR -> MusicXML."""
    import io
    from xml.etree import ElementTree as ET

    import numpy as np
    import pymupdf

    from osap_omr.assembler import StaffOmrResult, assemble_score
    from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
    from osap_omr.preprocess import prepare_pdf_pages
    from osap_omr.server import normalize_score_input_to_pdf

    # Rasterizamos la partitura vectorial a un JPG real (sin capa de texto, igual que un escaneo/foto)
    vec_pdf = tmp_path / "vec.pdf"
    _build_synthetic_score_pdf(vec_pdf)
    doc = pymupdf.open(str(vec_pdf))
    pix = doc[0].get_pixmap(dpi=300)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()

    jpg_buf = io.BytesIO()
    img.save(jpg_buf, format="JPEG", quality=92)
    pdf_bytes, norm_name = normalize_score_input_to_pdf(jpg_buf.getvalue(), "canco_scan.jpg")
    assert norm_name == "canco_scan.pdf"
    assert pdf_bytes.startswith(b"%PDF-")

    scan_pdf = tmp_path / norm_name
    scan_pdf.write_bytes(pdf_bytes)

    pages = prepare_pdf_pages(scan_pdf, tmp_path / "scan_pages", dpi=300)
    assert len(pages) == 1
    arr = np.asarray(Image.open(pages[0].image_path).convert("L"))
    staves = detect_staves(arr)
    assert len(staves) == 2
    systems = group_staves_into_systems(arr, staves)
    crops = crop_staff_images(pages[0].image_path, systems, tmp_path / "scan_crops", 1)
    assert len(crops) == 2

    staff_xml = tmp_path / "scan_staff_0.musicxml"
    _write_two_measure_staff_xml(staff_xml)
    out_xml = tmp_path / "assembled_scan.musicxml"

    asm = assemble_score(
        [StaffOmrResult(page_number=1, system_index=0, staff_index=0, xml_path=staff_xml, crop=crops[0])],
        out_xml,
        title="Scan E2E",
        extract_lyrics=True,
        pdf_path=scan_pdf,
        pdf_dpi=300,
    )
    assert out_xml.is_file()
    assert asm.lyrics_attached >= 3
    assert asm.lyrics_audit is not None
    assert asm.lyrics_audit["totals"]["recognized_syllables"] >= 4
    root = ET.parse(out_xml).getroot()
    # Debe haber extraído letras vía OCR y al menos una elisión en el MusicXML final
    assert len(root.findall(".//lyric")) >= 3
    assert len(root.findall(".//lyric/elision")) >= 1


def test_single_staff_barline_detection_ignores_note_stems(tmp_path: Path) -> None:
    """En sistemas de 1 solo pentagrama (monodía), detecta barras de compás reales sin confundirlas con plicas."""
    import numpy as np
    import pymupdf

    from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
    from osap_omr.preprocess import prepare_pdf_pages

    pdf_path = tmp_path / "monody.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=220)
    x_left, x_bar1, x_bar2, x_right = 60.0, 260.0, 420.0, 540.0
    for y in (80.0, 86.0, 92.0, 98.0, 104.0):
        page.draw_line((x_left, y), (x_right, y), color=(0, 0, 0), width=0.8)
    # Barras de compás reales (asimétricas: 200 pt, 160 pt, 120 pt)
    for bx in (x_left, x_bar1, x_bar2, x_right):
        page.draw_line((bx, 80.0), (bx, 104.0), color=(0, 0, 0), width=1.4)
    # Notas con plicas largas dentro de los compases (NO deben detectarse como barras)
    for nx in (130.0, 195.0, 310.0, 365.0, 470.0):
        page.draw_oval(pymupdf.Rect(nx - 3.5, 92.0, nx + 3.5, 98.0), color=(0, 0, 0), fill=(0, 0, 0))
        page.draw_line((nx + 3.2, 68.0), (nx + 3.2, 95.0), color=(0, 0, 0), width=1.0)
    doc.save(str(pdf_path))
    doc.close()

    pages = prepare_pdf_pages(pdf_path, tmp_path / "m_pages", dpi=300)
    arr = np.asarray(Image.open(pages[0].image_path).convert("L"))
    staves = detect_staves(arr)
    assert len(staves) == 1
    systems = group_staves_into_systems(arr, staves)
    crops = crop_staff_images(pages[0].image_path, systems, tmp_path / "m_crops", 1)
    bounds = crops[0].measure_bounds_x
    # 3 compases -> 4 límites [start_x, bar1, bar2, end_x]
    assert len(bounds) == 4, f"Expected 4 bounds for 3 measures, got {bounds}"
    scale = 300.0 / 72.0
    assert abs(bounds[1] - x_bar1 * scale) < 12
    assert abs(bounds[2] - x_bar2 * scale) < 12


def test_spatial_assign_does_not_bunch_intra_word_syllables_onto_first_note() -> None:
    """Regresión real (Cançó a la Verge c.18): 'glo-' + 'ria.' con 2 notas debe ir 1 por nota, nunca apelotonarse."""
    from osap_omr.lyrics import LyricVerseAudit

    m = stream.Measure(number=18)
    m.append(note.Note("G4", quarterLength=1.0))
    m.append(note.Note("F4", quarterLength=1.0))

    # Aunque 'ria.' esté ligeramente más cerca en X de la nota 0 que de la nota 1,
    # hay una nota libre y 'glo-' es 'begin' (guion intra-palabra), no sinalefa entre palabras.
    audits: list[LyricVerseAudit] = []
    attached = attach_lyrics_to_measures(
        [m],
        [
            LyricToken(text="glo", x_rel=0.20, syllabic="begin", verse=1),
            LyricToken(text="ria.", x_rel=0.45, syllabic="end", verse=1),
        ],
        real_note_xs=[0.22, 0.80],
        audit_out=audits,
    )
    assert attached == 2
    assert [n.lyrics[0].text for n in m.notes] == ["glo", "ria."]
    assert audits[0].elisions_detected == 0
    assert audits[0].incidences == []

    # Caso simétrico: ambas sílabas desplazadas hacia la nota 1 (derecha) -> tampoco debe apelotonar en nota 1
    m_right = stream.Measure(number=18)
    m_right.append(note.Note("G4", quarterLength=1.0))
    m_right.append(note.Note("F4", quarterLength=1.0))
    audits_r: list[LyricVerseAudit] = []
    attached_r = attach_lyrics_to_measures(
        [m_right],
        [
            LyricToken(text="pres", x_rel=0.62, syllabic="begin", verse=2),
            LyricToken(text="ence.", x_rel=0.84, syllabic="end", verse=2),
        ],
        real_note_xs=[0.20, 0.72],
        audit_out=audits_r,
    )
    assert attached_r == 2
    assert [n.lyrics[0].text for n in m_right.notes] == ["pres", "ence."]
    assert audits_r[0].incidences == []


def test_assemble_score_preserves_slurs_and_ties(tmp_path: Path) -> None:
    """Las ligaduras de expresión (<slur>) y de prolongación (<tie>) del OMR deben conservarse en el MusicXML final."""
    from xml.etree import ElementTree as ET

    from music21 import meter, spanner, tie

    from osap_omr.assembler import StaffOmrResult, assemble_score

    sc = stream.Score()
    p = stream.Part(id="P1")
    m1 = stream.Measure(number=1)
    m1.insert(0, meter.TimeSignature("2/4"))
    n1 = note.Note("B4", quarterLength=0.5)
    n2 = note.Note("G4", quarterLength=0.5)
    n3 = note.Note("A4", quarterLength=1.0)
    n3.tie = tie.Tie("start")
    m1.append([n1, n2, n3])
    m2 = stream.Measure(number=2)
    n4 = note.Note("A4", quarterLength=2.0)
    n4.tie = tie.Tie("stop")
    m2.append(n4)
    p.append([m1, m2])
    p.insert(0, spanner.Slur([n1, n2]))
    sc.insert(0, p)

    in_xml = tmp_path / "staff_slur.musicxml"
    sc.write("musicxml", fp=str(in_xml))
    out_xml = tmp_path / "assembled_slur.musicxml"

    assemble_score(
        [StaffOmrResult(page_number=1, system_index=0, staff_index=0, xml_path=in_xml, crop=None)],
        out_xml,
        title="Slur Test",
        extract_lyrics=False,
    )
    root = ET.parse(out_xml).getroot()
    slurs = root.findall(".//notations/slur")
    ties = root.findall(".//tie")
    assert [s.attrib.get("type") for s in slurs] == ["start", "stop"]
    assert [t.attrib.get("type") for t in ties] == ["start", "stop"]


def test_split_token_by_printed_elision_arc_restores_ta_o_without_false_positives() -> None:
    """Si hay un arco `‿` impreso bajo 'tao', se restaura 'ta_o'; si no hay arco, no se toca."""
    import numpy as np

    from osap_omr.lyrics import _split_token_by_elision_arc

    # Strip blanco de 120×100 px, línea 1 centrada en y=50 (base en y=60)
    strip = np.full((100, 120), 255, dtype=np.uint8)
    # Dibujar arco `‿` aislado en y=66..69, x=42..60 (forma cóncava hacia arriba)
    strip[66, 42:46] = 0
    strip[66, 56:60] = 0
    strip[67, 44:58] = 0
    strip[68, 46:56] = 0

    tok_with_arc = LyricToken(text="tao", x_rel=0.5, syllabic="middle", verse=1)
    assert _split_token_by_elision_arc(tok_with_arc, strip, 30.0, 75.0, 50.0, next_verse_yc=92.0)
    assert tok_with_arc.text == "ta_o"

    # Palabra con par vocálico pero SIN arco impreso debajo -> no se divide
    strip_clean = np.full((100, 120), 255, dtype=np.uint8)
    tok_no_arc = LyricToken(text="pau", x_rel=0.5, syllabic="single", verse=1)
    assert not _split_token_by_elision_arc(tok_no_arc, strip_clean, 30.0, 75.0, 50.0, next_verse_yc=92.0)
    assert tok_no_arc.text == "pau"


def test_svg_elision_vector_arc_keeps_text_clean_without_font_switch() -> None:
    """El reemplazo SVG de U+E551 debe eliminar el <tspan Leipzig> y dibujar un <path> limpio."""
    from osap_omr.video_synth import _replace_elision_with_vector_arc

    sample_svg = (
        '<g class="verse">'
        '<g class="syl"><text x="2223" y="1752" font-size="0px">'
        '<tspan class="text"><tspan font-size="405px">tre</tspan></tspan>'
        '<tspan font-family="Leipzig" font-size="720px">\ue551</tspan>'
        '</text></g>'
        '<g class="syl"><text x="2896" y="1752" font-size="0px">'
        '<tspan class="text"><tspan font-size="405px">al</tspan></tspan>'
        '</text></g></g>'
    )
    out = _replace_elision_with_vector_arc(sample_svg)
    assert "\ue551" not in out
    assert "Leipzig" not in out
    assert "DejaVu Sans" not in out
    assert '<path d="M ' in out
    assert '<tspan font-size="405px">tre</tspan>' in out
    assert '<tspan font-size="405px">al</tspan>' in out
