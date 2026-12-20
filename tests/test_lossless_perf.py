"""Tests de optimizaciones lossless (caché SHA-256, texto PDF vectorial, workers OMR)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pymupdf
from PIL import Image

from osap_omr.engines import default_omr_workers
from osap_omr.layout import StaffCrop
from osap_omr.lyrics import extract_lyrics_by_measure, extract_pdf_page_words
from osap_omr.server import OmrJobManager, _compute_cache_key


def test_compute_cache_key_changes_with_params() -> None:
    pdf = b"%PDF-1.4\nsample\n%%EOF"
    k1 = _compute_cache_key(pdf, pages_spec=None, bars_per_system=0, extract_lyrics=True, visual_verify=True)
    k2 = _compute_cache_key(pdf, pages_spec=None, bars_per_system=0, extract_lyrics=True, visual_verify=True)
    k3 = _compute_cache_key(pdf, pages_spec="1-2", bars_per_system=0, extract_lyrics=True, visual_verify=True)
    k4 = _compute_cache_key(pdf, pages_spec=None, bars_per_system=4, extract_lyrics=True, visual_verify=True)
    k5 = _compute_cache_key(pdf, pages_spec=None, bars_per_system=0, extract_lyrics=False, visual_verify=True)
    assert k1 == k2
    assert len({k1, k3, k4, k5}) == 4


def test_default_omr_workers_respects_env(monkeypatch) -> None:
    monkeypatch.setenv("OSAP_OMR_WORKERS", "2")
    assert default_omr_workers() == 2
    monkeypatch.setenv("OSAP_OMR_WORKERS", "99")
    assert default_omr_workers() == 8
    monkeypatch.setenv("OSAP_OMR_WORKERS", "0")
    assert default_omr_workers() == 1


def test_extract_pdf_page_words_and_vector_lyrics(tmp_path: Path) -> None:
    # Crear un PDF vectorial mínimo con letras en coordenadas conocidas
    pdf_path = tmp_path / "vector_score.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    # A 300 DPI, 1 pt = 300/72 = 4.1667 px. Insertar letra alrededor de y=200 pt (~833 px)
    page.insert_text((100, 200), "Al-le-lu-ia", fontsize=12)
    page.insert_text((300, 200), "A-men", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    words = extract_pdf_page_words(pdf_path, 1, dpi=300)
    assert len(words) >= 2
    texts = [w[4] for w in words]
    assert "Al-le-lu-ia" in texts
    assert "A-men" in texts

    # Crear una imagen dummy de página para StaffCrop y verificar que NO llama a RapidOCR
    dummy_img = tmp_path / "page_001.png"
    Image.new("L", (2500, 3300), 255).save(dummy_img)
    crop = StaffCrop(
        system_index=0,
        staff_index=0,
        crop_path=dummy_img,
        staff_y_top=600,
        staff_y_bottom=760,
        staff_x_left=300,
        staff_x_right=1800,
        line_spacing=18.0,
        page_image_path=dummy_img,
        page_y_top=600,
        page_y_bottom=760,
        lyric_y0=760,
        lyric_y1=920,
        measure_bounds_x=[300, 1000, 1800],
    )
    with patch("osap_omr.lyrics._get_ocr", side_effect=AssertionError("No debe invocar RapidOCR en PDF vectorial")):
        by_m = extract_lyrics_by_measure(crop, expected_measures=2, pdf_words=words)

    assert 0 in by_m and 1 in by_m
    assert [t.text for t in by_m[0]] == ["Al", "le", "lu", "ia"]
    assert [t.text for t in by_m[1]] == ["A", "men"]


def test_server_sha256_cache_hit_skips_omr(tmp_path: Path) -> None:
    mgr = OmrJobManager(tmp_path / "jobs")
    pdf_bytes = b"%PDF-1.4\ncached-score\n%%EOF"
    cache_key = _compute_cache_key(
        pdf_bytes, pages_spec=None, bars_per_system=0, extract_lyrics=True, visual_verify=True
    )
    cache_dir = (tmp_path / "jobs" / "_cache" / cache_key)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "assembled.musicxml").write_text("<score-partwise/>", encoding="utf-8")
    (cache_dir / "audit_report.json").write_text(
        json.dumps({"total_notes": 42, "rhythm_accuracy_pct": 100.0}),
        encoding="utf-8",
    )

    with patch("osap_omr.server.prepare_pdf_pages", side_effect=AssertionError("No debe re-procesar en cache hit")):
        st = mgr.submit(pdf_bytes, "cached.pdf")
        for _ in range(50):
            cur = mgr.get(st.job_id)
            if cur and cur.status == "ready":
                break
            time.sleep(0.05)

    final = mgr.get(st.job_id)
    assert final is not None
    assert final.status == "ready"
    assert final.summary is not None
    assert final.summary["total_notes"] == 42
    assert final.musicxml_path and Path(final.musicxml_path).is_file()


def test_music_rules_68_whole_rest_and_duplet() -> None:
    from music21 import meter, note, stream

    from osap_omr.music_rules import apply_musical_rules

    sc = stream.Score()
    p = stream.Part(id="P1")
    # Compás 1: 6/8 con silencio de redonda (4.0) -> debe normalizarse a 3.0
    m1 = stream.Measure(number=1)
    m1.insert(0, meter.TimeSignature("6/8"))
    m1.append(note.Rest(quarterLength=4.0))
    p.append(m1)
    # Compás 2: 6/8 con negra con puntillo (1.5) + dos corcheas (0.5 + 0.5 = 2.5) -> dosillo 2:3 (3.0)
    m2 = stream.Measure(number=2)
    m2.append(note.Note("D5", quarterLength=1.5))
    m2.append(note.Note("D5", quarterLength=0.5))
    m2.append(note.Note("C5", quarterLength=0.5))
    p.append(m2)
    sc.append(p)

    rep = apply_musical_rules(sc)
    assert rep.repaired_overfull == 1
    assert rep.repaired_tuplets == 1
    assert abs(float(m1.highestTime) - 3.0) < 0.01
    assert abs(float(m2.highestTime) - 3.0) < 0.01


def test_put_edited_musicxml_and_render_pdf(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from music21 import key, meter, note, stream

    from osap_omr.server import create_app

    sc = stream.Score()
    p = stream.Part(id="P1")
    m = stream.Measure(number=1)
    m.insert(0, key.Key("C"))
    m.insert(0, meter.TimeSignature("4/4"))
    for n_name in ("C5", "E5", "G5", "C6"):
        m.append(note.Note(n_name, quarterLength=1.0))
    p.append(m)
    sc.insert(0, p)
    sample_xml = tmp_path / "edited.musicxml"
    sc.write("musicxml", fp=str(sample_xml))
    xml_bytes = sample_xml.read_bytes()

    app = create_app(work_root=tmp_path / "jobs")
    client = TestClient(app)
    with patch("osap_omr.server.OmrJobManager._process_job", return_value=None):
        r_job = client.post("/v1/jobs", files={"file": ("song.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")})
    job_id = r_job.json()["job_id"]

    # Guardar versión editada en MuseEncore
    r_put = client.put(
        f"/v1/jobs/{job_id}/musicxml",
        files={"file": ("song_edited.musicxml", xml_bytes, "application/xml")},
    )
    assert r_put.status_code == 200, r_put.text
    assert r_put.json()["edited"] is True

    # Descargar MusicXML debe devolver la versión editada
    r_get = client.get(f"/v1/jobs/{job_id}/musicxml")
    assert r_get.status_code == 200
    assert b"<score-partwise" in r_get.content

    # Exportar a PDF desde el MusicXML editado debe devolver un PDF real
    r_pdf = client.get(f"/v1/jobs/{job_id}/rendered-pdf")
    assert r_pdf.status_code == 200, r_pdf.text
    assert r_pdf.headers["content-type"].startswith("application/pdf")
    assert r_pdf.content.startswith(b"%PDF-")

    # Leer y editar un compás concreto (GET + PATCH /measure) con re-render Verovio
    r_m = client.get(f"/v1/jobs/{job_id}/measure", params={"part_index": 1, "measure_number": 1})
    assert r_m.status_code == 200, r_m.text
    m_data = r_m.json()
    assert len(m_data["events"]) == 4
    assert m_data["events"][0]["pitch"] == "C5"

    r_patch = client.patch(
        f"/v1/jobs/{job_id}/measure",
        json={
            "part_index": 1,
            "measure_number": 1,
            "events": [
                {"kind": "note", "pitch": "D5", "duration_ql": 2.0, "lyric": "Al"},
                {"kind": "note", "pitch": "F#5", "duration_ql": 2.0, "lyric": "men"},
            ],
        },
    )
    assert r_patch.status_code == 200, r_patch.text
    p_data = r_patch.json()
    assert p_data["rhythm_ok"] is True
    assert p_data["rendered_b64"]

    # Confirmar que la lectura posterior devuelve la corrección persistida
    r_m2 = client.get(f"/v1/jobs/{job_id}/measure", params={"part_index": 1, "measure_number": 1})
    assert [e["pitch"] for e in r_m2.json()["events"]] == ["D5", "F#5"]
    assert [e["lyric"] for e in r_m2.json()["events"]] == ["Al", "men"]


