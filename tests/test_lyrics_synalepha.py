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
