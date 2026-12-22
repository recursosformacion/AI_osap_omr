"""Pruebas del arreglista coral creativo multi-voz (2 a 6 voces + 5 variantes)."""

from __future__ import annotations

from pathlib import Path

import pytest
from music21 import converter, key, meter, note, stream

from osap_omr.creative_arranger import (
    CREATIVE_VARIANTS,
    VOICE_TEMPLATES,
    diagnose_score,
    generate_creative_proposals,
)


def _make_sample_melody(path: Path, bars: int = 16) -> Path:
    s = stream.Score()
    p = stream.Part(id="v1")
    p.partName = "Voz"
    pitches = ["C5", "D5", "E5", "G5", "F5", "E5", "D5", "C5"]
    syllables = ["Can", "ta", "el", "co", "ro", "con", "luz", "hoy"]
    for b in range(1, bars + 1):
        m = stream.Measure(number=b)
        if b == 1:
            m.insert(0.0, key.Key("C"))
            m.insert(0.0, meter.TimeSignature("4/4"))
        if b % 4 == 0:
            n1 = note.Note("C5", quarterLength=2.0)
            n1.lyric = "paz."
            m.append(n1)
            m.append(note.Rest(quarterLength=2.0))
        else:
            for beat in range(4):
                idx = ((b - 1) * 4 + beat) % len(pitches)
                nn = note.Note(pitches[idx], quarterLength=1.0)
                nn.lyric = syllables[idx]
                m.append(nn)
        p.append(m)
    s.insert(0.0, p)
    s.write("musicxml", fp=str(path))
    return path


def test_diagnose_score_detects_key_lyrics_and_sections(tmp_path: Path) -> None:
    src = _make_sample_melody(tmp_path / "melodia.musicxml", bars=16)
    diag = diagnose_score(src)
    assert diag["measures_count"] == 16
    assert diag["parts_count"] == 1
    assert diag["has_lyrics"] is True
    assert diag["time_signature"] == "4/4"
    assert len(diag["sections"]) >= 2


@pytest.mark.parametrize("template_id", ["2v_sa", "3v_sab", "4v_satb", "5v_ssatb", "6v_ssattb"])
def test_generate_proposals_across_voice_counts(tmp_path: Path, template_id: str) -> None:
    src = _make_sample_melody(tmp_path / f"in_{template_id}.musicxml", bars=12)
    res = generate_creative_proposals(
        src,
        tmp_path / f"out_{template_id}",
        template_id=template_id,
        movement_level="dinamico",
        variant_ids=["bloque_limpio", "antifonal", "rotatoria_colchon"],
    )
    expected_voices = VOICE_TEMPLATES[template_id].voices_count
    assert len(res["proposals"]) == 3
    for prop in res["proposals"]:
        assert prop["parts_count"] == expected_voices
        assert prop["measures_count"] == 12
        assert prop["ergonomics"]["ergonomics_score"] >= 40
        assert len(prop["section_plan"]) >= 1
        out_xml = Path(prop["out_xml"])
        assert out_xml.is_file()
        parsed = converter.parse(str(out_xml))
        assert len(parsed.parts) == expected_voices


def test_all_five_creative_variants_generate_distinct_textures(tmp_path: Path) -> None:
    src = _make_sample_melody(tmp_path / "full.musicxml", bars=16)
    res = generate_creative_proposals(
        src,
        tmp_path / "out_full",
        template_id="4v_satb",
        movement_level="contrapuntistico",
        transpose_semitones=2,
        variant_ids=list(CREATIVE_VARIANTS.keys()),
    )
    assert len(res["proposals"]) == 5
    xml_sizes = {Path(p["out_xml"]).read_text(encoding="utf-8") for p in res["proposals"]}
    # Las 5 variantes deben producir partituras realmente distintas
    assert len(xml_sizes) == 5
