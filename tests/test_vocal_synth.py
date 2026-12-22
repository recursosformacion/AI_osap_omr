"""Tests de síntesis vocal con letra y pistas de ensayo por voz (`vocal_synth.py`)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from music21 import key, meter, note, stream

from osap_omr.server import create_app
from osap_omr.vocal_synth import (
    _parse_syllable_phonetics,
    is_fluidsynth_available,
    list_synth_parts,
    synthesize_score_audio,
)


def _make_satb_with_lyrics(path: Path) -> Path:
    sc = stream.Score()
    voices = [
        ("P1", "Soprano", ["B4", "A4", "G4", "F#4"], ["No", "us", "a-", "llun"]),
        ("P2", "Contralto", ["G4", "F#4", "E4", "D4"], ["No", "us", "a-", "llun"]),
        ("P3", "Tenor", ["D4", "C4", "B3", "A3"], ["No", "us", "a-", "llun"]),
        ("P4", "Bajo", ["G3", "D3", "E3", "D3"], ["No", "us", "a-", "llun"]),
    ]
    for pid, pname, notes_list, lyr_list in voices:
        p = stream.Part(id=pid)
        p.partName = pname
        m = stream.Measure(number=1)
        m.insert(0, key.KeySignature(-2))
        m.insert(0, meter.TimeSignature("4/4"))
        for p_name, syl in zip(notes_list, lyr_list, strict=True):
            n = note.Note(p_name, quarterLength=1.0)
            n.lyrics.append(note.Lyric(text=syl))
            m.append(n)
        p.append(m)
        sc.append(p)
    sc.write("musicxml", fp=str(path))
    return path


def test_phonemizer_catalan_spanish() -> None:
    assert _parse_syllable_phonetics("dol-")[1] == "o"
    assert _parse_syllable_phonetics("ça")[0] == "ç"
    assert _parse_syllable_phonetics("ça")[1] == "a"
    assert _parse_syllable_phonetics("llun")[1] == "u"
    assert _parse_syllable_phonetics("Boi")[1] == "o"
    assert _parse_syllable_phonetics("sen")[2] == "n"


def test_synthesize_satb_wav_and_http_endpoints(tmp_path: Path) -> None:
    xml_path = _make_satb_with_lyrics(tmp_path / "satb.musicxml")
    parts = list_synth_parts(xml_path)
    assert len(parts) == 4
    assert all(p.is_vocal and p.has_lyrics for p in parts)

    wav_out = synthesize_score_audio(
        xml_path, tmp_path / "tutti.wav", mode="tutti", audio_format="wav", engine="formant"
    )
    assert wav_out.is_file()
    assert wav_out.read_bytes()[:4] == b"RIFF"

    focus_out = synthesize_score_audio(
        xml_path,
        tmp_path / "soprano_focus.wav",
        mode="focus",
        part_index=1,
        audio_format="wav",
        engine="formant",
    )
    assert focus_out.is_file() and focus_out.stat().st_size > 10000

    # Endpoints HTTP /audio/parts y /audio
    app = create_app(work_root=tmp_path / "jobs")
    client = TestClient(app)
    with patch("osap_omr.server.OmrJobManager._process_job", return_value=None):
        r_job = client.post("/v1/jobs", files={"file": ("satb.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")})
    job_id = r_job.json()["job_id"]
    client.put(f"/v1/jobs/{job_id}/musicxml", files={"file": ("satb.musicxml", xml_path.read_bytes(), "application/xml")})

    r_parts = client.get(f"/v1/jobs/{job_id}/audio/parts")
    assert r_parts.status_code == 200
    assert len(r_parts.json()["parts"]) == 4

    r_audio = client.get(
        f"/v1/jobs/{job_id}/audio",
        params={"mode": "focus", "part_index": 1, "format": "wav", "engine": "formant"},
    )
    assert r_audio.status_code == 200
    assert r_audio.headers["content-type"].startswith("audio/wav")
    assert r_audio.content[:4] == b"RIFF"

    if is_fluidsynth_available():
        fs_out = synthesize_score_audio(
            xml_path,
            tmp_path / "soprano_fs.wav",
            mode="focus",
            part_index=1,
            audio_format="wav",
            engine="fluidsynth",
        )
        assert fs_out.is_file() and fs_out.read_bytes()[:4] == b"RIFF"
        assert fs_out.stat().st_size > 100000


def test_canonical_grid_keeps_voices_synced_despite_short_measure(tmp_path: Path) -> None:
    """Si una voz tiene un compás incompleto (3 pulsos en 4/4), el compás 2 sigue alineado con las demás voces."""
    from music21 import meter, note, stream
    from osap_omr.score_viewer import build_synced_score_svg
    from osap_omr.vocal_synth import _extract_aligned_part_events, build_canonical_measure_grid

    s = stream.Score()
    # Voz 1: compás 1 solo tiene 3 negras (error OMR), compás 2 tiene 4 negras
    p1 = stream.Part(id="P1")
    p1.partName = "Soprano"
    m1_1 = stream.Measure(number=1)
    m1_1.append(meter.TimeSignature("4/4"))
    for p in ("C5", "D5", "E5"):
        m1_1.append(note.Note(p, quarterLength=1.0))
    m1_2 = stream.Measure(number=2)
    m1_2.append(note.Note("G5", quarterLength=4.0))
    p1.append([m1_1, m1_2])

    # Voz 2: compás 1 completo (4 negras), compás 2 completo (4 negras)
    p2 = stream.Part(id="P2")
    p2.partName = "Bajo"
    m2_1 = stream.Measure(number=1)
    m2_1.append(meter.TimeSignature("4/4"))
    for p in ("C3", "G2", "C3", "G2"):
        m2_1.append(note.Note(p, quarterLength=1.0))
    m2_2 = stream.Measure(number=2)
    m2_2.append(note.Note("C3", quarterLength=4.0))
    p2.append([m2_1, m2_2])
    s.append([p1, p2])

    grid = build_canonical_measure_grid(s, bpm=120.0)
    assert len(grid) == 2
    # Compás 2 empieza exactamente en beat 4.0 (2.0 s a 120 BPM)
    assert grid[1]["start_ql"] == 4.0
    assert grid[1]["start_s"] == 2.0

    ev1 = _extract_aligned_part_events(p1, grid)
    ev2 = _extract_aligned_part_events(p2, grid)
    # La nota de compás 2 de Soprano (G5=79) y la de Bajo (C3=48) entran ambas exactamente en beat 4.0
    assert ev1[-1][0] == 4.0
    assert ev2[-1][0] == 4.0

    xml_path = tmp_path / "sync_test.musicxml"
    s.write("musicxml", fp=str(xml_path))
    svg_data = build_synced_score_svg(xml_path, bpm_override=120.0, layout="ribbon")
    assert svg_data["layout"] == "ribbon"
    assert len(svg_data["pages"]) == 1
    assert svg_data["measures"][1]["start_s"] == 2.0
