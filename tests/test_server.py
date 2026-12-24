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


def test_http_jobs_accepts_jpg_and_png_and_rejects_invalid(tmp_path: Path) -> None:
    import io

    from PIL import Image

    app = create_app(work_root=tmp_path / "jobs_img")
    client = TestClient(app)

    img = Image.new("RGB", (200, 120), (255, 255, 255))
    jpg_buf = io.BytesIO()
    img.save(jpg_buf, format="JPEG")
    png_buf = io.BytesIO()
    img.convert("RGBA").save(png_buf, format="PNG")

    with patch("osap_omr.server.OmrJobManager._process_job", return_value=None):
        r_jpg = client.post(
            "/v1/jobs",
            files={"file": ("foto.jpg", jpg_buf.getvalue(), "image/jpeg")},
        )
        r_png = client.post(
            "/v1/jobs",
            files={"file": ("captura.png", png_buf.getvalue(), "image/png")},
        )
        r_bad = client.post(
            "/v1/jobs",
            files={"file": ("malo.txt", b"no soy pdf ni imagen", "text/plain")},
        )

    assert r_jpg.status_code == 202, r_jpg.text
    assert r_jpg.json()["filename"] == "foto.pdf"
    assert r_png.status_code == 202, r_png.text
    assert r_png.json()["filename"] == "captura.pdf"
    assert r_bad.status_code == 422
