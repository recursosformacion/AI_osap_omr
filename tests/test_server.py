"""Tests HTTP end-to-end del microservicio `osap-omr`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from music21 import key, meter, note, stream

from osap_omr.server import create_app


def _make_sample_musicxml(tmp_path: Path) -> bytes:
    sc = stream.Score()
    p = stream.Part(id="P1")
    m = stream.Measure(number=1)
    m.insert(0, key.Key("C"))
    m.insert(0, meter.TimeSignature("4/4"))
    for n_name in ("C5", "D5", "E5", "G5"):
        m.append(note.Note(n_name, quarterLength=1.0))
    p.append(m)
    sc.insert(0, p)
    fp = tmp_path / "sample.musicxml"
    sc.write("musicxml", fp=str(fp))
    return fp.read_bytes()


def test_http_jobs_and_arrange_endpoints(tmp_path: Path) -> None:
    app = create_app(work_root=tmp_path / "jobs")
    client = TestClient(app)

    # 1. Health & presets
    assert client.get("/v1/health").status_code == 200
    r_presets = client.get("/v1/arrange/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) == 10

    # 2. POST /v1/jobs (multipart form + file) debe aceptar con 202
    with patch("osap_omr.server.OmrJobManager._process_job", return_value=None):
        r_job = client.post(
            "/v1/jobs",
            files={"file": ("test.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")},
            data={"pages": "", "bars_per_system": "0", "extract_lyrics": "true", "visual_verify": "true"},
        )
    assert r_job.status_code == 202, r_job.text
    body = r_job.json()
    assert body["job_id"]
    assert body["filename"] == "test.pdf"

    # 2b. POST /v1/jobs/{id}/cancel debe devolver status=cancelled
    r_cancel = client.post(f"/v1/jobs/{body['job_id']}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == "cancelled"

    # 3. POST /v1/arrange (multipart MusicXML -> 200 con cabeceras)
    xml_bytes = _make_sample_musicxml(tmp_path)
    r_arr = client.post(
        "/v1/arrange",
        files={"file": ("sample.musicxml", xml_bytes, "application/vnd.recordare.musicxml+xml")},
        data={"preset": "string_quartet", "transpose_semitones": "-2"},
    )
    assert r_arr.status_code == 200, r_arr.text
    assert r_arr.headers["X-Arrange-Preset"] == "string_quartet"
    assert r_arr.headers["X-Arrange-Parts"] == "4"
    assert b"<score-partwise" in r_arr.content
