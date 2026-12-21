"""Tests de desplegado lineal de repeticiones (`unroll_repeats.py` y endpoints HTTP)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from music21 import bar, converter, expressions, key, meter, note, spanner, stream

from osap_omr.server import create_app
from osap_omr.unroll_repeats import unroll_musicxml


def _make_volta_and_dc_score(path: Path) -> Path:
    """Crea una partitura SATB de 5 compases:
    m1..m2 normales, m3 casilla 1ª con `: |`, m4 casilla 2ª con `FINE`, m5 sección B con `Da capo al Fine`.
    Secuencia esperada: m1, m2, m3(1ª), m1, m2, m4(2ª/FINE), m5(B/DC), m1, m2, m4(2ª/FINE) -> 10 compases.
    """
    sc = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Soprano"

    pitches = ["C5", "D5", "E5", "F5", "G5"]
    measures: list[stream.Measure] = []
    for idx, p_name in enumerate(pitches, start=1):
        m = stream.Measure(number=idx)
        if idx == 1:
            m.insert(0, key.KeySignature(0))
            m.insert(0, meter.TimeSignature("4/4"))
        m.append(note.Note(p_name, quarterLength=4.0))
        if idx == 3:
            m.rightBarline = bar.Repeat(direction="end")
        if idx == 4:
            m.insert(0, expressions.TextExpression("FINE"))
        if idx == 5:
            m.insert(0, expressions.TextExpression("Da capo al Fine sense repeticions"))
        measures.append(m)
        p.append(m)

    p.insert(0, spanner.RepeatBracket(measures[2], number="1"))
    p.insert(0, spanner.RepeatBracket(measures[3], number="2"))
    sc.append(p)
    sc.write("musicxml", fp=str(path))
    return path


def test_unroll_volta_and_dc_al_fine(tmp_path: Path) -> None:
    src = _make_volta_and_dc_score(tmp_path / "jovenivola_mini.musicxml")
    dst = tmp_path / "jovenivola_entera.musicxml"

    summary = unroll_musicxml(src, dst)
    assert summary.changed is True
    assert summary.original_measures == 5
    assert summary.expanded_measures == 10
    assert summary.repeats_found == 1
    assert summary.voltas_found == 2
    assert summary.has_da_capo is True

    out_score = converter.parse(str(dst), forceSource=True)
    out_pitches = [n.pitch.nameWithOctave for n in out_score.parts[0].recurse().notes]
    assert out_pitches == ["C5", "D5", "E5", "C5", "D5", "F5", "G5", "C5", "D5", "F5"]


def test_unroll_http_endpoints(tmp_path: Path) -> None:
    src = _make_volta_and_dc_score(tmp_path / "mini.musicxml")
    xml_bytes = src.read_bytes()

    app = create_app(work_root=tmp_path / "jobs")
    client = TestClient(app)

    # 1. Endpoint genérico POST /v1/unroll
    r_unroll = client.post(
        "/v1/unroll",
        files={"file": ("mini.musicxml", xml_bytes, "application/xml")},
    )
    assert r_unroll.status_code == 200, r_unroll.text
    assert r_unroll.headers["X-Unroll-Original-Measures"] == "5"
    assert r_unroll.headers["X-Unroll-Expanded-Measures"] == "10"
    assert r_unroll.headers["X-Unroll-Changed"] == "1"

    # 2. Sobre un job OMR: unrolled-musicxml + unrolled-pdf
    with patch("osap_omr.server.OmrJobManager._process_job", return_value=None):
        r_job = client.post("/v1/jobs", files={"file": ("mini.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")})
    job_id = r_job.json()["job_id"]
    client.put(f"/v1/jobs/{job_id}/musicxml", files={"file": ("mini.musicxml", xml_bytes, "application/xml")})

    r_u_xml = client.get(f"/v1/jobs/{job_id}/unrolled-musicxml")
    assert r_u_xml.status_code == 200
    assert r_u_xml.headers["X-Unroll-Expanded-Measures"] == "10"

    r_u_pdf = client.get(f"/v1/jobs/{job_id}/unrolled-pdf")
    assert r_u_pdf.status_code == 200
    assert r_u_pdf.headers["content-type"].startswith("application/pdf")
    assert r_u_pdf.content.startswith(b"%PDF-")
