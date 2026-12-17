"""Pruebas unitarias de osap-omr (preprocesado y auditoría musical)."""

from __future__ import annotations

from pathlib import Path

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
