"""Pruebas del Mapa de Confianza por compás en 3 ejes (óptico, rítmico, armónico)."""

from __future__ import annotations

from pathlib import Path

from music21 import clef, key, meter, note, stream

from osap_omr.confidence_map import build_confidence_map


def test_confidence_map_distinguishes_optical_rhythm_and_harmonic_axes(tmp_path: Path) -> None:
    s = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Soprano"

    # Compás 1: limpio en los 3 ejes
    m1 = stream.Measure(number=1)
    m1.append([clef.TrebleClef(), key.Key("C"), meter.TimeSignature("4/4")])
    for x in ("C5", "D5", "E5", "F5"):
        m1.append(note.Note(x, quarterLength=1.0))

    # Compás 2: óptico alto (90%), rítmico OK, pero nota extrema fuera de tesitura (C7) -> armónico rojo
    m2 = stream.Measure(number=2)
    for x in ("C5", "C7", "E5", "C5"):
        m2.append(note.Note(x, quarterLength=1.0))

    # Compás 3: óptico bajo (38%) -> óptico rojo
    m3 = stream.Measure(number=3)
    for x in ("G4", "A4", "B4", "C5"):
        m3.append(note.Note(x, quarterLength=1.0))

    p.append([m1, m2, m3])
    s.append(p)
    xml_path = tmp_path / "cmap.musicxml"
    s.write("musicxml", fp=str(xml_path))

    vis_mock = {
        "checked_measures": 3,
        "mean_optical_score": 72.0,
        "measure_scores": [
            {"p": 1, "m": 1, "s": 92.0, "susp": False, "h": []},
            {"p": 1, "m": 2, "s": 90.0, "susp": False, "h": []},
            {"p": 1, "m": 3, "s": 38.0, "susp": True, "h": ["Baja similitud con PDF"]},
        ],
    }

    cm = build_confidence_map(xml_path, visual_verification=vis_mock)
    by_m = {cell["measure"]: cell for cell in cm["measures"]}

    assert by_m[1]["level"] == "green"
    assert by_m[1]["optical"] == "green"
    assert by_m[1]["rhythm"] == "green"
    assert by_m[1]["harmonic"] == "green"

    # Compás 2: óptico verde pero nivel global rojo por el eje armónico/tesitura
    assert by_m[2]["optical"] == "green"
    assert by_m[2]["harmonic"] == "red"
    assert by_m[2]["level"] == "red"

    # Compás 3: óptico rojo
    assert by_m[3]["optical"] == "red"
    assert by_m[3]["level"] == "red"

    assert cm["counts"]["green"] == 1
    assert cm["counts"]["red"] == 2
