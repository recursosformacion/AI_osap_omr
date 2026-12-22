"""Pruebas de Paso 3 (pasajes repetidos por imagen PDF) y Paso 4 (propagación verificada)."""

from __future__ import annotations

from pathlib import Path

from music21 import clef, converter, key, meter, note, stream
from PIL import Image

from osap_omr.repeat_repair import (
    apply_propagated_correction,
    find_propagatable_measures,
    repair_repeated_passages_from_pdf,
)
from osap_omr.visual_verify import MeasureVisualRef, _render_single_measure_verovio


def test_repeat_repair_reconstructs_corrupted_twin_and_preserves_lyrics(tmp_path: Path) -> None:
    """Paso 3: si el compás 3 es gemelo en el PDF del compás 2 (bien leído), reconstruye el 3 conservando su letra."""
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

    # Compás verdadero del estribillo (4 negras C5-E5-G5-C5)
    m_true = stream.Measure(number=2)
    for p in ("C5", "E5", "G5", "C5"):
        m_true.append(note.Note(p, quarterLength=1.0))

    true_img = _render_single_measure_verovio(
        tk, m_true, clef.TrebleClef(), key.KeySignature(0), meter.TimeSignature("4/4"),
        strip_lyrics=True, hide_clef_key=True, hide_meter=True, hide_dynamics=True,
    )

    # Página sintética con compás 2 y compás 3 visualmente gemelos en el PDF
    w_tot = 140 + true_img.width * 2 + 80
    page_img = Image.new("RGB", (w_tot, true_img.height + 120), (255, 255, 255))
    page_img.paste(true_img, (140, 40))
    page_img.paste(true_img, (140 + true_img.width + 20, 40))
    page_path = tmp_path / "page_001.png"
    page_img.save(str(page_path))

    # MusicXML con compás 2 bien reconocido y compás 3 corrupto (silencio completo / nota errónea) pero con letra propia
    s = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Soprano"
    m1 = stream.Measure(number=1)
    m1.append([clef.TrebleClef(), key.KeySignature(0), meter.TimeSignature("4/4"), note.Rest(quarterLength=4.0)])

    m2 = stream.Measure(number=2)
    for pitch_name, syl in (("C5", "Est"), ("E5", "ri"), ("G5", "bi"), ("C5", "llo")):
        n = note.Note(pitch_name, quarterLength=1.0)
        n.addLyric(syl)
        m2.append(n)

    m3 = stream.Measure(number=3)
    # Corrupto: 1 sola redonda en D4 con letra de la 2ª estrofa
    n_bad = note.Note("D4", quarterLength=4.0)
    n_bad.addLyric("Se-gun-da")
    m3.append(n_bad)

    p.append([m1, m2, m3])
    s.append(p)
    xml_path = tmp_path / "refrain.musicxml"
    s.write("musicxml", fp=str(xml_path))

    refs = [
        MeasureVisualRef(1, "Soprano", 1, page_path, 20, 120, 52, 40 + true_img.height - 12, 10.0),
        MeasureVisualRef(1, "Soprano", 2, page_path, 140, 140 + true_img.width, 52, 40 + true_img.height - 12, 10.0),
        MeasureVisualRef(
            1, "Soprano", 3, page_path,
            140 + true_img.width + 20, 140 + true_img.width * 2 + 20, 52, 40 + true_img.height - 12, 10.0,
        ),
    ]

    summary = repair_repeated_passages_from_pdf(
        xml_path, refs, donor_min_score=70.0, recipient_max_score=85.0, pdf_twin_threshold=0.80, min_gain=2.0
    )
    assert summary.twin_pairs_found >= 1
    assert summary.repaired == 1
    assert summary.details[0]["measure"] == 3
    assert summary.details[0]["donor_measure"] == 2

    repaired_sc = converter.parse(str(xml_path))
    m3_fixed = list(repaired_sc.parts[0].getElementsByClass("Measure"))[2]
    assert [n.pitch.nameWithOctave for n in m3_fixed.notes] == ["C5", "E5", "G5", "C5"]
    # Conserva la letra propia del compás 3 en lugar de pisarla con la del compás 2
    assert m3_fixed.notes[0].lyrics[0].text == "Se-gun-da"


def test_find_and_propagate_correction_across_matching_measures(tmp_path: Path) -> None:
    """Paso 4: tras corregir el compás 1, detecta los compases 2 y 3 con el mismo patrón erróneo y los propaga."""
    s = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Soprano"

    # Compás 1 ya corregido por el usuario (4 negras)
    m1 = stream.Measure(number=1)
    m1.append([clef.TrebleClef(), key.KeySignature(0), meter.TimeSignature("4/4")])
    for x in ("C5", "D5", "E5", "F5"):
        m1.append(note.Note(x, quarterLength=1.0))

    # Compases 2 y 3 aún con el patrón erróneo previo (F#5 en vez de F5)
    for num in (2, 3):
        m = stream.Measure(number=num)
        for x in ("C5", "D5", "E5", "F#5"):
            m.append(note.Note(x, quarterLength=1.0))
        p.append(m)
    p.insert(0, m1)
    s.append(p)
    xml_path = tmp_path / "prop.musicxml"
    s.write("musicxml", fp=str(xml_path))

    before_events = [
        {"kind": "note", "pitch": "C5", "ql": 1.0},
        {"kind": "note", "pitch": "D5", "ql": 1.0},
        {"kind": "note", "pitch": "E5", "ql": 1.0},
        {"kind": "note", "pitch": "F#5", "ql": 1.0},
    ]
    cands = find_propagatable_measures(xml_path, 1, 1, before_events)
    assert [c["measure"] for c in cands] == [2, 3]

    applied = apply_propagated_correction(xml_path, 1, 1, [(1, 2), (1, 3)])
    assert applied == 2

    fixed = converter.parse(str(xml_path))
    m2_pitches = [n.pitch.nameWithOctave for n in list(fixed.parts[0].getElementsByClass("Measure"))[1].notes]
    m3_pitches = [n.pitch.nameWithOctave for n in list(fixed.parts[0].getElementsByClass("Measure"))[2].notes]
    assert m2_pitches == ["C5", "D5", "E5", "F5"]
    assert m3_pitches == ["C5", "D5", "E5", "F5"]
