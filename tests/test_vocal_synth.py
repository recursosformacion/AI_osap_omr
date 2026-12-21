"""Tests de síntesis vocal con letra y pistas de ensayo por voz (`vocal_synth.py`)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from music21 import key, meter, note, stream

from osap_omr.diffsinger_onnx import (
    detect_lyrics_language,
    gender_for_part_name,
    is_diffsinger_available,
    syllable_to_es_phonemes,
    syllable_to_phonemes,
)
from osap_omr.server import create_app
from osap_omr.vocal_synth import _parse_syllable_phonetics, list_synth_parts, synthesize_score_audio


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


def test_diffsinger_phonemizer_and_gender() -> None:
    assert syllable_to_es_phonemes("llun") == ["es/lh", "es/u", "es/n"]
    assert syllable_to_es_phonemes("nyo") == ["es/nJ", "es/o"]
    assert syllable_to_es_phonemes("ça") == ["es/s", "es/a"]
    assert syllable_to_es_phonemes("quí") == ["es/k", "es/i"]
    assert syllable_to_phonemes("jo", lang="ca") == ["ca/dj", "ca/o"]
    assert syllable_to_phonemes("llun", lang="ca") == ["ca/ly", "ca/u", "ca/n"]
    assert detect_lyrics_language(["No", "us", "a", "llun", "yeu", "il", "lu", "sions", "que", "m'en", "dol", "ci", "ren"]) == "ca"
    assert detect_lyrics_language(["Ky", "ri", "e", "e", "lei", "son", "Do", "mi", "ne"]) == "la"
    assert gender_for_part_name("Soprano") < 0.0
    assert gender_for_part_name("Bajo") < gender_for_part_name("Soprano")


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

    if is_diffsinger_available():
        ds_out = synthesize_score_audio(
            xml_path,
            tmp_path / "soprano_ds.wav",
            mode="solo",
            part_index=1,
            audio_format="wav",
            engine="diffsinger",
            part_cache_dir=tmp_path / "part_cache",
        )
        assert ds_out.is_file() and ds_out.read_bytes()[:4] == b"RIFF"
        assert ds_out.stat().st_size > 100000
