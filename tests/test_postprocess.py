"""Pruebas unitarias de osap-omr (preprocesado, letras, consenso de ensamblado y auditoría)."""

from __future__ import annotations

from pathlib import Path

from music21 import converter, meter, note, stream, tie

from osap_omr.assembler import StaffOmrResult, assemble_score
from osap_omr.lyrics import (
    _fit_bounds_to_measures,
    _monotonic_align,
    _split_box_into_syllables,
    attach_lyrics_to_measures,
)
from osap_omr.postprocess import audit_musicxml
from osap_omr.preprocess import parse_page_spec


def test_parse_page_spec() -> None:
    assert parse_page_spec(None, 5) == [1, 2, 3, 4, 5]
    assert parse_page_spec("1-3,5", 10) == [1, 2, 3, 5]
    assert parse_page_spec("2-99", 4) == [2, 3, 4]


def test_audit_musicxml_detects_short_measure_and_large_leap(tmp_path: Path) -> None:
    xml_file = tmp_path / "sample.musicxml"
    xml_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Soprano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )

    report = audit_musicxml(xml_file)
    assert report.parts_count == 1
    assert report.total_measures == 2
    assert report.rhythmically_valid_measures == 1
    assert report.rhythm_accuracy_pct == 50.0
    kinds = {i.kind for i in report.issues}
    assert "duration_short" in kinds
    assert "large_leap" in kinds


def test_split_box_into_syllables_and_filter_dynamics() -> None:
    toks = _split_box_into_syllables("Vos - tre al-tâ o-lo-rós mf 12", 0.0, 400.0, 1000.0)
    assert [(t.text, t.syllabic) for t in toks] == [
        ("Vos", "begin"),
        ("tre", "end"),
        ("al", "begin"),
        ("tâ", "end"),
        ("o", "begin"),
        ("lo", "middle"),
        ("rós", "end"),
    ]
    assert all(0.0 <= t.x_rel <= 0.4 for t in toks)

    # Sinalefa con '_': u-na_es-ta-bli-a, debe mantenerse en 5 sílabas (na‿es en una sola nota)
    elision = _split_box_into_syllables("en u-na_es-ta-bli-a,", 0.0, 400.0, 1000.0)
    assert [t.text for t in elision] == ["en", "u", "na\u203fes", "ta", "bli", "a,"]


def test_monotonic_align_and_attach_lyrics_skips_tied_notes() -> None:
    m1 = stream.Measure(number=1)
    m1.append(meter.TimeSignature("2/4"))
    n1 = note.Note("C4", quarterLength=1.0)
    n2 = note.Note("D4", quarterLength=1.0)
    n2.tie = tie.Tie("start")
    m1.append([n1, n2])

    m2 = stream.Measure(number=2)
    n3 = note.Note("D4", quarterLength=1.0)
    n3.tie = tie.Tie("stop")  # nota ligada: NO debe recibir sílaba nueva
    n4 = note.Note("E4", quarterLength=1.0)
    m2.append([n3, n4])

    toks = _split_box_into_syllables("A - ve Ma", 100.0, 900.0, 1000.0)
    assert _monotonic_align([0.15, 0.50, 0.85], [0.1, 0.45, 0.88]) == [0, 1, 2]
    attached = attach_lyrics_to_measures([m1, m2], toks)
    assert attached == 3
    assert n1.lyrics[0].text == "A"
    assert n2.lyrics[0].text == "ve"
    assert len(n3.lyrics) == 0
    assert n4.lyrics[0].text == "Ma"


def _write_single_staff_xml(path: Path, *, fifths: int, beats: int, beat_type: int, clef_sign: str, clef_line: int) -> None:
    path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>{fifths}</fifths></key>
        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>
        <clef><sign>{clef_sign}</sign><line>{clef_line}</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>{beats}</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )


def test_assemble_score_uses_consensus_key_meter_and_clef(tmp_path: Path) -> None:
    # 2 pentagramas dicen 1# (Sol mayor) y 2/4; 1 pentagrama falla con 0 y 3/4 -> gana consenso (1#, 2/4)
    x1 = tmp_path / "s1.musicxml"
    x2 = tmp_path / "s2.musicxml"
    x3 = tmp_path / "s3.musicxml"
    _write_single_staff_xml(x1, fifths=1, beats=2, beat_type=4, clef_sign="G", clef_line=2)
    _write_single_staff_xml(x2, fifths=1, beats=2, beat_type=4, clef_sign="G", clef_line=2)
    _write_single_staff_xml(x3, fifths=0, beats=3, beat_type=4, clef_sign="F", clef_line=4)

    out_xml = tmp_path / "assembled.musicxml"
    summary = assemble_score(
        [
            StaffOmrResult(page_number=1, system_index=0, staff_index=0, xml_path=x1),
            StaffOmrResult(page_number=1, system_index=0, staff_index=1, xml_path=x2),
            StaffOmrResult(page_number=1, system_index=0, staff_index=2, xml_path=x3),
        ],
        out_xml,
        extract_lyrics=False,
    )
    assert summary.detected_key_sharps == 1
    assert summary.detected_time_signatures == ["2/4"]
    assert summary.detected_clefs == {"Voz": "G2", "Teclado (MD)": "G2", "Teclado (MI)": "F4"}

    parsed = converter.parse(str(out_xml))
    assert len(parsed.parts) == 3


def test_fit_bounds_to_measures_merges_narrowest_segment() -> None:
    # 5 segmentos (4 normales + 1 estrecho en [1744..1924]) -> debe fusionar a 4 compases
    bounds = [141, 776, 1268, 1744, 1924, 2214]
    fitted = _fit_bounds_to_measures(bounds, 4)
    assert len(fitted) == 5
    assert fitted[0] == 141
    assert fitted[-1] == 2214


def test_compare_measure_images_distinguishes_same_vs_different() -> None:
    from PIL import Image, ImageDraw

    from osap_omr.visual_verify import compare_measure_images

    img_a = Image.new("RGB", (300, 100), (255, 255, 255))
    draw_a = ImageDraw.Draw(img_a)
    for x in (80, 140, 200, 260):
        draw_a.ellipse((x - 8, 42, x + 8, 56), fill=(0, 0, 0))

    img_b = Image.new("RGB", (300, 100), (255, 255, 255))
    draw_b = ImageDraw.Draw(img_b)
    # Solo 1 punto en un sitio distinto -> debe puntuar claramente peor
    draw_b.ellipse((250, 20, 266, 34), fill=(0, 0, 0))

    score_same, _, _, _, _ = compare_measure_images(img_a, img_a)
    score_diff, _, _, _, _ = compare_measure_images(img_a, img_b)
    assert score_same > score_diff

    # Compás de silencio de compás completo sin tinta extra -> alta puntuación sin falso positivo
    blank = Image.new("RGB", (300, 100), (255, 255, 255))
    score_rest, _, _, _, hints_rest = compare_measure_images(blank, blank, is_whole_rest=True)
    assert score_rest >= 90.0
    assert hints_rest == []


def test_music_rules_repairs_phantom_rest_and_homophonic_phrase() -> None:
    from osap_omr.music_rules import apply_musical_rules

    sc = stream.Score()
    # 3 voces SAT: Soprano pierde la 1a nota en m1 (Rest 0.75) pero la repite exacta en m2
    for pname, is_broken in [("Soprano", True), ("Contralto", False), ("Tenor", False)]:
        p = stream.Part(id=pname)
        p.partName = pname
        m1 = stream.Measure(number=1)
        m1.append(meter.TimeSignature("4/4"))
        first = note.Rest(quarterLength=0.75) if is_broken else note.Note("G4", quarterLength=0.75)
        m1.append(
            [
                first,
                note.Note("F#4", quarterLength=0.25),
                note.Note("G4", quarterLength=0.5),
                note.Note("B-4", quarterLength=0.5),
                note.Note("A4", quarterLength=0.5),
                note.Note("G4", quarterLength=0.5),
                note.Note("F#4", quarterLength=0.5),
                note.Note("D4", quarterLength=0.5),
            ]
        )
        m2 = stream.Measure(number=2)
        m2.append(
            [
                note.Note("G4", quarterLength=0.75),
                note.Note("F#4", quarterLength=0.25),
                note.Note("G4", quarterLength=0.5),
                note.Note("B-4", quarterLength=0.5),
                note.Note("A4", quarterLength=0.5),
                note.Note("G4", quarterLength=0.5),
                note.Note("F#4", quarterLength=0.5),
                note.Note("D4", quarterLength=0.5),
            ]
        )
        p.append([m1, m2])
        sc.append(p)

    # Voz extra con silencio fantasma Rest(0.2) en un 4/4 (duración 4.2)
    pno = stream.Part(id="Piano")
    pno.partName = "Piano (MD)"
    pm1 = stream.Measure(number=1)
    pm1.append(meter.TimeSignature("4/4"))
    pm1.append([note.Rest(1.0), note.Rest(0.2), note.Rest(1.0), note.Note("A4", quarterLength=1.0), note.Note("G4", quarterLength=1.0)])
    pno.append(pm1)
    sc.append(pno)

    rep = apply_musical_rules(sc)
    assert rep.repaired_phrase_rests == 1
    assert rep.repaired_overfull >= 1
    sop_m1_first = next(iter(sc.parts[0].getElementsByClass(stream.Measure)[0].notesAndRests))
    assert isinstance(sop_m1_first, note.Note) and sop_m1_first.nameWithOctave == "G4"
    assert abs(float(sc.parts[3].getElementsByClass(stream.Measure)[0].highestTime) - 4.0) < 0.01


def test_arrange_score_satb_harmonizes_monophonic_melody(tmp_path: Path) -> None:
    from osap_omr.arrange_satb import arrange_score_satb

    src_xml = tmp_path / "melody.musicxml"
    sc = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Voz"
    m1 = stream.Measure(number=1)
    m1.append(meter.TimeSignature("2/4"))
    n1 = note.Note("C5", quarterLength=1.0)
    n1.addLyric("Vos")
    n2 = note.Note("B4", quarterLength=1.0)
    n2.addLyric("tre")
    m1.append([n1, n2])
    m2 = stream.Measure(number=2)
    n3 = note.Note("C5", quarterLength=2.0)
    n3.addLyric("cor")
    m2.append(n3)
    p.append([m1, m2])
    sc.append(p)
    sc.write("musicxml", fp=str(src_xml))

    out_xml = tmp_path / "satb.musicxml"
    res = arrange_score_satb(src_xml, out_xml)
    assert res.mode == "harmonized"
    assert res.parts_count == 4
    assert res.measures_count == 2

    parsed = converter.parse(str(out_xml))
    assert [pt.partName for pt in parsed.parts] == ["Soprano", "Contralto", "Tenor", "Bajo"]
    # Todas las voces deben haber heredado la letra
    for pt in parsed.parts:
        lyrs = [lyr.text for n in pt.recurse().notes for lyr in n.lyrics]
        assert lyrs == ["Vos", "tre", "cor"]




