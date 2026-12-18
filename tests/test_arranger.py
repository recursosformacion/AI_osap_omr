"""Tests del adaptador multi-formación (`osap_omr.arranger`)."""

from __future__ import annotations

from pathlib import Path

from music21 import key, metadata, meter, note, stream

from osap_omr.arranger import PRESETS, arrange_score, list_presets


def _make_melody_xml(tmp_path: Path) -> Path:
    sc = stream.Score()
    sc.metadata = metadata.Metadata(title="Melodía de prueba", composer="Anónimo")
    p = stream.Part(id="P1")
    p.partName = "Voz"
    m1 = stream.Measure(number=1)
    m1.insert(0, key.Key("C"))
    m1.insert(0, meter.TimeSignature("4/4"))
    for pitch_name, syl in [("C5", "Can-"), ("D5", "ta"), ("E5", "la"), ("G5", "voz")]:
        n = note.Note(pitch_name, quarterLength=1.0)
        n.addLyric(syl)
        m1.append(n)
    m2 = stream.Measure(number=2)
    for pitch_name, syl in [("F5", "en"), ("E5", "paz"), ("D5", "y"), ("C5", "luz")]:
        n = note.Note(pitch_name, quarterLength=1.0)
        n.addLyric(syl)
        m2.append(n)
    p.append([m1, m2])
    sc.insert(0, p)
    path = tmp_path / "melody.musicxml"
    sc.write("musicxml", fp=str(path))
    return path


def test_all_presets_generate_valid_musicxml(tmp_path: Path) -> None:
    src = _make_melody_xml(tmp_path)
    presets = list_presets()
    assert len(presets) == 10

    expected_parts = {
        "satb": 4,
        "satb_accomp": 6,
        "ssa": 3,
        "ttbb": 4,
        "string_quartet": 4,
        "string_orchestra": 5,
        "woodwind_quintet": 5,
        "brass_quintet": 5,
        "chamber_orchestra": 10,
        "piano_reduction": 2,
    }
    for preset_id in PRESETS:
        out = tmp_path / f"out_{preset_id}.musicxml"
        summary = arrange_score(src, out, preset=preset_id)
        assert out.is_file()
        assert summary.parts_count == expected_parts[preset_id]
        assert summary.measures_count == 2


def test_transpose_and_direct_four_voice(tmp_path: Path) -> None:
    src = _make_melody_xml(tmp_path)
    satb_xml = tmp_path / "satb.musicxml"
    arrange_score(src, satb_xml, preset="satb", transpose_semitones=-2)

    # Ahora adaptar ese SATB a Orquesta de cámara debe detectar direct_4voice
    orch_xml = tmp_path / "orch.musicxml"
    res = arrange_score(satb_xml, orch_xml, preset="chamber_orchestra")
    assert res.mode == "direct_4voice"
    assert res.parts_count == 10
    assert res.measures_count == 2
