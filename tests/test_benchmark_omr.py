"""Pruebas unitarias del banco de pruebas automático OMR (`scripts/benchmark_omr.py`)."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

from music21 import meter, note, stream

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_omr.py"
spec = importlib.util.spec_from_file_location("benchmark_omr", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
sys.modules["benchmark_omr"] = bench
spec.loader.exec_module(bench)


def _write_simple_score(path: Path, notes_spec: list[tuple[str, float]]) -> None:
    s = stream.Score()
    p = stream.Part(id="P1")
    m = stream.Measure(number=1)
    m.append(meter.TimeSignature("4/4"))
    for pname, ql in notes_spec:
        m.append(note.Note(pname, quarterLength=ql))
    p.append(m)
    s.append(p)
    s.write("musicxml", fp=str(path))


def test_compare_musicxml_against_reference_exact_and_partial(tmp_path: Path) -> None:
    ref_xml = tmp_path / "obra.musicxml"
    pred_exact = tmp_path / "pred_exact.musicxml"
    pred_err = tmp_path / "pred_err.musicxml"

    _write_simple_score(ref_xml, [("C5", 1.0), ("D5", 1.0), ("E5", 1.0), ("F5", 1.0)])
    _write_simple_score(pred_exact, [("C5", 1.0), ("D5", 1.0), ("E5", 1.0), ("F5", 1.0)])
    # 1 nota con altura errónea (F#5) y 1 con duración errónea (0.5)
    _write_simple_score(pred_err, [("C5", 1.0), ("D5", 0.5), ("E5", 1.0), ("F#5", 1.0)])

    gt_ok = bench.compare_musicxml_against_reference(pred_exact, ref_xml)
    assert gt_ok.pitch_f1_pct == 100.0
    assert gt_ok.pitch_rhythm_f1_pct == 100.0

    gt_err = bench.compare_musicxml_against_reference(pred_err, ref_xml)
    assert gt_err.pitch_f1_pct == 75.0
    assert gt_err.pitch_rhythm_f1_pct == 50.0


def test_find_reference_and_mxl_loading(tmp_path: Path) -> None:
    pdf_fake = tmp_path / "coral_test.pdf"
    pdf_fake.write_bytes(b"%PDF-1.4\n%%EOF")
    raw_xml = tmp_path / "_tmp.musicxml"
    _write_simple_score(raw_xml, [("C5", 2.0), ("G5", 2.0)])

    mxl_path = tmp_path / "coral_test.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("score.musicxml", raw_xml.read_bytes())

    found = bench.find_reference_xml(pdf_fake)
    assert found == mxl_path

    gt = bench.compare_musicxml_against_reference(raw_xml, mxl_path)
    assert gt.pitch_f1_pct == 100.0


def test_markdown_report_with_baseline_deltas() -> None:
    r = bench.ScoreBenchmarkResult(
        stem="jovenivola",
        pdf_file="jovenivola.pdf",
        elapsed_s=18.2,
        parts_count=4,
        measures_per_part=40,
        total_notes=420,
        rhythm_accuracy_pct=100.0,
        mean_optical_score=89.5,
        checked_measures=160,
        suspicious_measures=2,
        intervention_pct=1.3,
        optical_auto_repairs=3,
        review_health_score=96,
        review_errors=0,
        ground_truth=bench.GroundTruthMetrics(
            ref_file="jovenivola.musicxml",
            ref_parts=4,
            pred_parts=4,
            ref_measures=40,
            pred_measures=40,
            ref_notes=420,
            pred_notes=420,
            pitch_precision_pct=98.1,
            pitch_recall_pct=98.1,
            pitch_f1_pct=98.1,
            pitch_rhythm_f1_pct=96.4,
        ),
    )
    baseline = {
        "jovenivola": {
            "rhythm_accuracy_pct": 98.0,
            "mean_optical_score": 85.0,
            "intervention_pct": 4.0,
            "elapsed_s": 22.0,
            "ground_truth": {"pitch_f1_pct": 95.0, "pitch_rhythm_f1_pct": 92.0},
        }
    }
    md = bench.format_markdown_report([r], baseline=baseline)
    assert "jovenivola" in md
    assert "98.1% (🟢+3.1)" in md
    assert "1.3% (🟢-2.7)" in md
