"""Pruebas de estilos corales para directores, ritmo armónico con cadencias y expansión 2/3→4 voces."""

from __future__ import annotations

from pathlib import Path

from music21 import converter, key, meter, note, stream

from osap_omr.arranger import arrange_score, list_styles


def _make_8bar_melody(xml_path: Path) -> None:
    s = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Soprano"
    pitches_by_bar = [
        ["C5", "D5", "E5", "C5"],
        ["F5", "E5", "D5", "C5"],
        ["G5", "F5", "E5", "D5"],
        ["D5", "B4", "G4", "G4"],
        ["C5", "E5", "G5", "E5"],
        ["F5", "A5", "G5", "F5"],
        ["E5", "D5", "C5", "B4"],
        ["C5", "C5", "C5", "C5"],
    ]
    for i, bar_pitches in enumerate(pitches_by_bar, start=1):
        m = stream.Measure(number=i)
        if i == 1:
            m.append(key.Key("C"))
            m.append(meter.TimeSignature("4/4"))
        for pname in bar_pitches:
            n = note.Note(pname, quarterLength=1.0)
            n.addLyric("la")
            m.append(n)
        p.append(m)
    s.append(p)
    s.write("musicxml", fp=str(xml_path))


def _make_3voice_score(xml_path: Path) -> None:
    s = stream.Score()
    lines = [
        ("Soprano", ["E5", "F5", "G5", "E5"]),
        ("Mezzosoprano", ["C5", "D5", "D5", "C5"]),
        ("Contralto", ["G4", "A4", "B4", "G4"]),
    ]
    for idx, (name, notes_list) in enumerate(lines, start=1):
        p = stream.Part(id=f"P{idx}")
        p.partName = name
        for b_idx, pname in enumerate(notes_list, start=1):
            m = stream.Measure(number=b_idx)
            if b_idx == 1:
                m.append(key.Key("C"))
                m.append(meter.TimeSignature("4/4"))
            m.append(note.Note(pname, quarterLength=4.0))
            p.append(m)
        s.append(p)
    s.write("musicxml", fp=str(xml_path))


def test_four_choral_styles_and_progressive_texture(tmp_path: Path) -> None:
    assert len(list_styles()) == 4
    in_xml = tmp_path / "melody8.musicxml"
    _make_8bar_melody(in_xml)

    # 1. Classic: 4 partes, 8 compases, compás final resuelve en tónica (C)
    out_classic = tmp_path / "classic.musicxml"
    s_classic = arrange_score(in_xml, out_classic, preset="satb", style="classic")
    assert s_classic.mode == "harmonized"
    assert s_classic.parts_count == 4
    sc_c = converter.parse(str(out_classic))
    last_bass = list(sc_c.parts[3].getElementsByClass("Measure"))[-1].notes[-1]
    assert last_bass.pitch.name == "C"

    # 2. Melody + pad: Contralto/Tenor/Bajo sostienen 1 nota larga por compás ('mm')
    out_pad = tmp_path / "pad.musicxml"
    arrange_score(in_xml, out_pad, preset="satb", style="melody_pad")
    sc_p = converter.parse(str(out_pad))
    m1_alto_notes = list(list(sc_p.parts[1].getElementsByClass("Measure"))[0].notes)
    assert len(m1_alto_notes) == 1
    assert float(m1_alto_notes[0].duration.quarterLength) == 4.0

    # 3. Progressive: Tenor y Bajo en silencio en los 2 primeros compases, Tutti al final
    out_prog = tmp_path / "prog.musicxml"
    arrange_score(in_xml, out_prog, preset="satb", style="progressive")
    sc_pr = converter.parse(str(out_prog))
    m1_tenor = list(sc_pr.parts[2].getElementsByClass("Measure"))[0]
    m8_tenor = list(sc_pr.parts[2].getElementsByClass("Measure"))[-1]
    assert len(list(m1_tenor.notes)) == 0
    assert len(list(m8_tenor.notes)) == 4

    # 4. Modal open: Bajo sostiene pedal por compás
    out_mod = tmp_path / "modal.musicxml"
    arrange_score(in_xml, out_mod, preset="satb", style="modal_open")
    sc_m = converter.parse(str(out_mod))
    m1_bass_notes = list(list(sc_m.parts[3].getElementsByClass("Measure"))[0].notes)
    assert len(m1_bass_notes) == 1


def test_expand_3_voices_to_satb_preserves_original_voices(tmp_path: Path) -> None:
    in_xml = tmp_path / "ssa.musicxml"
    _make_3voice_score(in_xml)
    out_xml = tmp_path / "satb_from_3v.musicxml"
    summary = arrange_score(in_xml, out_xml, preset="satb", style="classic")
    assert summary.mode == "expanded_3v"
    assert summary.parts_count == 4
    sc = converter.parse(str(out_xml))
    # Soprano y Contralto conservan exactamente sus alturas originales
    assert [n.pitch.nameWithOctave for n in sc.parts[0].flatten().notes] == ["E5", "F5", "G5", "E5"]
    assert [n.pitch.nameWithOctave for n in sc.parts[1].flatten().notes] == ["C5", "D5", "D5", "C5"]
    # Bajo sintetizado en tesitura de bajo
    assert len(list(sc.parts[3].flatten().notes)) == 4
