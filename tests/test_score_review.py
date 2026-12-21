"""Tests para la revisión musical inteligente de partituras (`score_review.py`)."""

from __future__ import annotations

from pathlib import Path

from music21 import meter, note, stream

from osap_omr.score_review import review_musicxml


def _write_score(path: Path, parts_spec: list[tuple[str, list[list[tuple[str, float, str | None]]]]]) -> Path:
    sc = stream.Score()
    for idx, (pname, measures_spec) in enumerate(parts_spec, start=1):
        p = stream.Part(id=f"P{idx}")
        p.partName = pname
        for m_num, events in enumerate(measures_spec, start=1):
            m = stream.Measure(number=m_num)
            if m_num == 1:
                m.insert(0, meter.TimeSignature("4/4"))
            for pitch_name, ql, lyr in events:
                el = note.Rest(quarterLength=ql) if pitch_name == "R" else note.Note(pitch_name, quarterLength=ql)
                if lyr and isinstance(el, note.Note):
                    el.lyrics.append(note.Lyric(text=lyr))
                m.append(el)
            p.append(m)
        sc.append(p)
    sc.write("musicxml", fp=str(path))
    return path


def test_clean_satb_with_rests_has_zero_errors(tmp_path: Path) -> None:
    """Una voz en silencio mientras cantan otras no debe generar falsos positivos."""
    xml = _write_score(
        tmp_path / "clean.musicxml",
        [
            ("Soprano", [[("G4", 2.0, "A"), ("A4", 2.0, "ve")], [("B4", 4.0, "ma")]]),
            ("Contralto", [[("R", 4.0, None)], [("G4", 4.0, "ma")]]),
            ("Tenor", [[("R", 4.0, None)], [("D4", 4.0, "ma")]]),
            ("Bajo", [[("G3", 4.0, "A")], [("G3", 4.0, "ma")]]),
        ],
    )
    res = review_musicxml(xml)
    assert res["counts"]["errors"] == 0
    assert res["health_score"] >= 95
    assert len(res["parts"]) == 4


def test_detects_rhythm_error_voice_crossing_and_accidental_clash(tmp_path: Path) -> None:
    xml = _write_score(
        tmp_path / "issues.musicxml",
        [
            # Compás 1 incompleto (3 negras en 4/4) y cruce con Contralto + choque F# vs F
            ("Soprano", [[("F#4", 3.0, "No")], [("E4", 4.0, "si")]]),
            ("Contralto", [[("F4", 4.0, "No")], [("A4", 4.0, "si")]]),
        ],
    )
    res = review_musicxml(xml)
    cats = {f["category"] for f in res["findings"]}
    titles = " ".join(f["title"] for f in res["findings"])
    assert "rhythm" in cats or "harmony" in cats
    assert "Cruce de voces" in titles
    assert "semitono" in titles or "alteración" in titles
