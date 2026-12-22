"""Banco de pruebas automático del motor OMR (`osap-omr`).

Resumen: recorre todos los PDF de `benchmarks/corpus/`, los empareja automáticamente con su
MusicXML de referencia (`<mismo_nombre>.musicxml`, `.mxl` o `.xml`) si existe, ejecuta el
pipeline completo de `osap-omr` y mide:
- Precisión/Recall/F1 de alturas (nota a nota) y de (altura + duración) contra el MusicXML de referencia.
- Exactitud rítmica, similitud óptica media (Diff), auto-reparaciones aplicadas y % de compases
  que requieren intervención manual.
- Salud musical (`score_review`) y tiempo de proceso en segundos.
- Comparativa automática (Δ) contra `benchmarks/results/baseline.json` para detectar regresiones.

Uso:
    .venv/Scripts/python.exe scripts/benchmark_omr.py
    .venv/Scripts/python.exe scripts/benchmark_omr.py --set-baseline
    .venv/Scripts/python.exe scripts/benchmark_omr.py --only abril74
    .venv/Scripts/python.exe scripts/benchmark_omr.py --deep-study
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from music21 import chord, converter, note, stream
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osap_omr.assembler import StaffOmrResult, assemble_score  # noqa: E402
from osap_omr.deep_study import repair_vocal_octave_outliers, run_deep_study_on_job  # noqa: E402
from osap_omr.engines import run_engine_batch  # noqa: E402
from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems  # noqa: E402
from osap_omr.metadata_ocr import extract_score_metadata  # noqa: E402
from osap_omr.postprocess import audit_musicxml  # noqa: E402
from osap_omr.preprocess import prepare_pdf_pages  # noqa: E402
from osap_omr.score_review import review_musicxml  # noqa: E402
from osap_omr.visual_verify import repair_suspicious_measures_via_optical_diff, run_visual_verification  # noqa: E402

CORPUS_DIR = REPO_ROOT / "benchmarks" / "corpus"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
BASELINE_PATH = RESULTS_DIR / "baseline.json"
LATEST_MD_PATH = RESULTS_DIR / "latest_report.md"


@dataclass
class GroundTruthMetrics:
    ref_file: str
    ref_parts: int
    pred_parts: int
    ref_measures: int
    pred_measures: int
    ref_notes: int
    pred_notes: int
    pitch_precision_pct: float
    pitch_recall_pct: float
    pitch_f1_pct: float
    pitch_rhythm_f1_pct: float


@dataclass
class ScoreBenchmarkResult:
    stem: str
    pdf_file: str
    elapsed_s: float
    parts_count: int
    measures_per_part: int
    total_notes: int
    rhythm_accuracy_pct: float
    mean_optical_score: float
    checked_measures: int
    suspicious_measures: int
    intervention_pct: float
    optical_auto_repairs: int
    review_health_score: int
    review_errors: int
    ground_truth: GroundTruthMetrics | None = None
    error: str | None = None


def _load_score_any(path: Path) -> stream.Score:
    """Carga un `.musicxml`, `.xml` o `.mxl` comprimido."""
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            xml_names = [
                n for n in zf.namelist() if not n.startswith("META-INF/") and n.lower().endswith((".musicxml", ".xml"))
            ]
            if not xml_names:
                raise ValueError(f"El archivo .mxl no contiene MusicXML: {path}")
            data = zf.read(xml_names[0])
        return converter.parseData(data)  # type: ignore[return-value]
    return converter.parse(str(path), forceSource=True)  # type: ignore[return-value]


def _extract_measure_multiset(m: stream.Measure) -> tuple[Counter[int], Counter[tuple[int, float]]]:
    """Extrae multiconjuntos de alturas MIDI y pares `(midi, ql_redondeado)` de un compás."""
    pitches: Counter[int] = Counter()
    pitch_durs: Counter[tuple[int, float]] = Counter()
    for el in m.recurse().notes:
        ql = round(float(el.duration.quarterLength) * 8) / 8.0
        if isinstance(el, note.Note):
            mp = int(round(el.pitch.midi))
            pitches[mp] += 1
            pitch_durs[(mp, ql)] += 1
        elif isinstance(el, chord.Chord):
            for p in el.pitches:
                mp = int(round(p.midi))
                pitches[mp] += 1
                pitch_durs[(mp, ql)] += 1
    return pitches, pitch_durs


def compare_musicxml_against_reference(pred_xml: Path, ref_xml: Path) -> GroundTruthMetrics:
    """Compara un MusicXML generado por OMR contra su referencia validada, parte a parte y compás a compás."""
    pred_score = _load_score_any(pred_xml)
    ref_score = _load_score_any(ref_xml)

    pred_parts = list(pred_score.parts) if hasattr(pred_score, "parts") else [pred_score]
    ref_parts = list(ref_score.parts) if hasattr(ref_score, "parts") else [ref_score]

    n_pairs = min(len(pred_parts), len(ref_parts))
    tp_pitch = 0
    tp_pr = 0
    total_pred = 0
    total_ref = 0

    for p_i in range(n_pairs):
        pm = list(pred_parts[p_i].getElementsByClass(stream.Measure))
        rm = list(ref_parts[p_i].getElementsByClass(stream.Measure))
        max_m = max(len(pm), len(rm))
        for m_i in range(max_m):
            p_p, p_pd = _extract_measure_multiset(pm[m_i]) if m_i < len(pm) else (Counter(), Counter())
            r_p, r_pd = _extract_measure_multiset(rm[m_i]) if m_i < len(rm) else (Counter(), Counter())
            total_pred += sum(p_p.values())
            total_ref += sum(r_p.values())
            tp_pitch += sum((p_p & r_p).values())
            tp_pr += sum((p_pd & r_pd).values())

    # Contar también notas de partes sobrantes o faltantes para no inflar precisión/recall
    for p_i in range(n_pairs, len(pred_parts)):
        for m in pred_parts[p_i].getElementsByClass(stream.Measure):
            p_p, _ = _extract_measure_multiset(m)
            total_pred += sum(p_p.values())
    for p_i in range(n_pairs, len(ref_parts)):
        for m in ref_parts[p_i].getElementsByClass(stream.Measure):
            r_p, _ = _extract_measure_multiset(m)
            total_ref += sum(r_p.values())

    prec = (tp_pitch / total_pred * 100.0) if total_pred > 0 else 0.0
    rec = (tp_pitch / total_ref * 100.0) if total_ref > 0 else 0.0
    f1_p = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    prec_pr = (tp_pr / total_pred * 100.0) if total_pred > 0 else 0.0
    rec_pr = (tp_pr / total_ref * 100.0) if total_ref > 0 else 0.0
    f1_pr = (2 * prec_pr * rec_pr / (prec_pr + rec_pr)) if (prec_pr + rec_pr) > 0 else 0.0

    ref_m_cnt = len(list(ref_parts[0].getElementsByClass(stream.Measure))) if ref_parts else 0
    pred_m_cnt = len(list(pred_parts[0].getElementsByClass(stream.Measure))) if pred_parts else 0

    return GroundTruthMetrics(
        ref_file=ref_xml.name,
        ref_parts=len(ref_parts),
        pred_parts=len(pred_parts),
        ref_measures=ref_m_cnt,
        pred_measures=pred_m_cnt,
        ref_notes=total_ref,
        pred_notes=total_pred,
        pitch_precision_pct=round(prec, 2),
        pitch_recall_pct=round(rec, 2),
        pitch_f1_pct=round(f1_p, 2),
        pitch_rhythm_f1_pct=round(f1_pr, 2),
    )


def find_reference_xml(pdf_path: Path) -> Path | None:
    """Busca `<stem>.musicxml`, `<stem>.mxl` o `<stem>.xml` junto al PDF."""
    for ext in (".musicxml", ".mxl", ".xml"):
        cand = pdf_path.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def run_benchmark_on_pdf(pdf_path: Path, *, deep_study: bool = False) -> ScoreBenchmarkResult:
    """Ejecuta el pipeline completo de `osap-omr` sobre un PDF y devuelve todas sus métricas."""
    t0 = time.perf_counter()
    ref_xml = find_reference_xml(pdf_path)

    with tempfile.TemporaryDirectory(prefix=f"osap_bench_{pdf_path.stem}_") as td:
        job_dir = Path(td)
        pages_dir = job_dir / "pages"
        staves_dir = job_dir / "staves"
        omr_dir = job_dir / "omr"

        prepared = prepare_pdf_pages(pdf_path, pages_dir, dpi=300)
        all_crops: list[tuple[int, Any]] = []
        score_meta = None

        for p in prepared:
            arr = np.asarray(Image.open(p.image_path).convert("L"))
            staves = detect_staves(arr)
            systems = group_staves_into_systems(arr, staves)
            if systems:
                if score_meta is None and staves:
                    score_meta = extract_score_metadata(
                        p.image_path, staves[0].y_top, pdf_path=pdf_path, page_number=p.page_number, dpi=300
                    )
                for crop in crop_staff_images(p.image_path, systems, staves_dir, p.page_number):
                    all_crops.append((p.page_number, crop))

        if not all_crops:
            return ScoreBenchmarkResult(
                stem=pdf_path.stem,
                pdf_file=pdf_path.name,
                elapsed_s=round(time.perf_counter() - t0, 2),
                parts_count=0,
                measures_per_part=0,
                total_notes=0,
                rhythm_accuracy_pct=0.0,
                mean_optical_score=0.0,
                checked_measures=0,
                suspicious_measures=0,
                intervention_pct=100.0,
                optical_auto_repairs=0,
                review_health_score=0,
                review_errors=0,
                error="No se detectaron pentagramas",
            )

        batch_out = run_engine_batch("homr", [c.crop_path for _pn, c in all_crops], omr_dir)
        staff_results: list[StaffOmrResult] = []
        for (pnum, crop), (_img_p, xml_p, _err) in zip(all_crops, batch_out, strict=False):
            if xml_p is not None:
                staff_results.append(StaffOmrResult(pnum, crop.system_index, crop.staff_index, xml_p, crop))

        assembled_xml = job_dir / f"{pdf_path.stem}_assembled.musicxml"
        asm = assemble_score(
            staff_results,
            assembled_xml,
            title=pdf_path.stem,
            score_metadata=score_meta,
            extract_lyrics=True,
            bars_per_system=0,
            pdf_path=pdf_path,
            pdf_dpi=300,
        )
        repair_vocal_octave_outliers(assembled_xml)
        opt_rep = repair_suspicious_measures_via_optical_diff(assembled_xml, asm.measure_refs, max_repairs=16)
        report = audit_musicxml(assembled_xml)

        diff_html = job_dir / "visual_diff.html"
        extra_warns = asm.musical_rules.homophonic_rest_warnings if asm.musical_rules else None
        vis = run_visual_verification(assembled_xml, asm.measure_refs, report, diff_html, extra_warnings=extra_warns)

        if deep_study:
            assembled_xml, _diff, report, vis_dict, _plan = run_deep_study_on_job(
                job_dir,
                pdf_path,
                score_metadata=score_meta,
                extract_lyrics=True,
                bars_per_system=0,
                prev_report=report,
                prev_visual=vis.to_dict(),
            )
            checked_m = int((vis_dict or {}).get("checked_measures", vis.checked_measures))
            susp_m = int((vis_dict or {}).get("suspicious_measures", vis.suspicious_measures))
            mean_opt = float((vis_dict or {}).get("mean_optical_score", vis.mean_optical_score))
        else:
            checked_m = vis.checked_measures
            susp_m = vis.suspicious_measures
            mean_opt = vis.mean_optical_score

        rev = review_musicxml(assembled_xml)
        gt = compare_musicxml_against_reference(assembled_xml, ref_xml) if ref_xml else None
        elapsed = round(time.perf_counter() - t0, 2)
        interv_pct = round((susp_m / max(1, checked_m)) * 100.0, 1)

        return ScoreBenchmarkResult(
            stem=pdf_path.stem,
            pdf_file=pdf_path.name,
            elapsed_s=elapsed,
            parts_count=asm.parts_count,
            measures_per_part=asm.measures_per_part,
            total_notes=report.total_notes,
            rhythm_accuracy_pct=round(float(report.rhythm_accuracy_pct), 2),
            mean_optical_score=round(mean_opt, 1),
            checked_measures=checked_m,
            suspicious_measures=susp_m,
            intervention_pct=interv_pct,
            optical_auto_repairs=opt_rep.repaired,
            review_health_score=int(rev.get("health_score", 0)),
            review_errors=int(rev.get("counts", {}).get("errors", 0)),
            ground_truth=gt,
        )


def _fmt_delta(curr: float, prev: float | None, *, lower_is_better: bool = False, suffix: str = "%") -> str:
    if prev is None:
        return f"{curr}{suffix}"
    d = round(curr - prev, 2)
    if abs(d) < 0.05:
        return f"{curr}{suffix}"
    sign = "+" if d > 0 else ""
    good = (d < 0) if lower_is_better else (d > 0)
    mark = "🟢" if good else "🔴"
    return f"{curr}{suffix} ({mark}{sign}{d})"


def format_markdown_report(
    results: list[ScoreBenchmarkResult],
    baseline: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Genera un informe Markdown listo para revisión técnica o publicación en el blog."""
    lines = [
        f"# Informe del Banco de Pruebas OMR — {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "| Partitura | Ref. MXL | F1 Alturas | F1 Altura+Ritmo | Ritmo OMR | Diff Óptico | Intervención | Auto-rep. | Salud | Tiempo |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        b = (baseline or {}).get(r.stem)
        b_gt = (b or {}).get("ground_truth") or {}
        if r.error:
            lines.append(f"| `{r.stem}` | — | ERROR: {r.error} | — | — | — | — | — | — | {r.elapsed_s}s |")
            continue
        if r.ground_truth:
            ref_lbl = f"✓ ({r.ground_truth.ref_notes} n.)"
            f1_p = _fmt_delta(r.ground_truth.pitch_f1_pct, b_gt.get("pitch_f1_pct"))
            f1_pr = _fmt_delta(r.ground_truth.pitch_rhythm_f1_pct, b_gt.get("pitch_rhythm_f1_pct"))
        else:
            ref_lbl = "*(sin ref.)*"
            f1_p = "—"
            f1_pr = "—"
        rhy = _fmt_delta(r.rhythm_accuracy_pct, (b or {}).get("rhythm_accuracy_pct"))
        opt = _fmt_delta(r.mean_optical_score, (b or {}).get("mean_optical_score"))
        intv = _fmt_delta(r.intervention_pct, (b or {}).get("intervention_pct"), lower_is_better=True)
        tm = _fmt_delta(r.elapsed_s, (b or {}).get("elapsed_s"), lower_is_better=True, suffix="s")
        lines.append(
            f"| `{r.stem}` | {ref_lbl} | {f1_p} | {f1_pr} | {rhy} | {opt} | "
            f"{r.suspicious_measures}/{r.checked_measures} ({intv}) | {r.optical_auto_repairs} | "
            f"{r.review_health_score}/100 | {tm} |"
        )

    valid = [r for r in results if not r.error]
    if valid:
        avg_rhy = round(sum(r.rhythm_accuracy_pct for r in valid) / len(valid), 2)
        avg_opt = round(sum(r.mean_optical_score for r in valid) / len(valid), 1)
        avg_intv = round(sum(r.intervention_pct for r in valid) / len(valid), 1)
        tot_t = round(sum(r.elapsed_s for r in valid), 1)
        with_gt = [r.ground_truth for r in valid if r.ground_truth is not None]
        lines.append("")
        lines.append("## Resumen global")
        lines.append(f"- **Obras evaluadas:** {len(valid)} ({len(with_gt)} con MusicXML de referencia)")
        if with_gt:
            avg_p = round(sum(g.pitch_f1_pct for g in with_gt) / len(with_gt), 2)
            avg_pr = round(sum(g.pitch_rhythm_f1_pct for g in with_gt) / len(with_gt), 2)
            lines.append(f"- **F1 medio de alturas:** **{avg_p}%** · **F1 altura+ritmo:** **{avg_pr}%**")
        lines.append(
            f"- **Exactitud rítmica media:** **{avg_rhy}%** · **Similitud óptica media:** **{avg_opt}%** · "
            f"**Compases a revisar:** **{avg_intv}%** · **Tiempo total:** **{tot_t}s**"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Banco de pruebas automático del motor OMR")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    parser.add_argument("--only", type=str, default="", help="Ejecutar solo el PDF cuyo nombre contenga este texto")
    parser.add_argument("--deep-study", action="store_true", help="Ejecutar también Estudio Profundo (Fase 2)")
    parser.add_argument("--set-baseline", action="store_true", help="Guardar esta ejecución como baseline.json")
    args = parser.parse_args()

    corpus = args.corpus_dir
    corpus.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(corpus.glob("*.pdf"))
    if args.only:
        needle = args.only.lower()
        pdfs = [p for p in pdfs if needle in p.stem.lower()]

    if not pdfs:
        print(f"No hay ficheros .pdf en {corpus}")
        print("Coloca allí pares <nombre>.pdf + <nombre>.musicxml (o .mxl) y vuelve a ejecutar este script.")
        return 0

    baseline_map: dict[str, dict[str, Any]] | None = None
    if BASELINE_PATH.is_file():
        try:
            raw_b = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
            baseline_map = {item["stem"]: item for item in raw_b.get("results", [])}
        except Exception:  # noqa: BLE001
            baseline_map = None

    results: list[ScoreBenchmarkResult] = []
    for idx, pdf in enumerate(pdfs, start=1):
        ref = find_reference_xml(pdf)
        print(f"[{idx}/{len(pdfs)}] Evaluando {pdf.name} (ref: {ref.name if ref else 'sin MusicXML'})...", flush=True)
        res = run_benchmark_on_pdf(pdf, deep_study=args.deep_study)
        results.append(res)
        gt_txt = f" | F1={res.ground_truth.pitch_f1_pct}%" if res.ground_truth else ""
        print(
            f"   -> ritmo={res.rhythm_accuracy_pct}% | diff={res.mean_optical_score}% | "
            f"sospechosos={res.suspicious_measures}/{res.checked_measures} | {res.elapsed_s}s{gt_txt}",
            flush=True,
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "deep_study": args.deep_study,
        "results": [asdict(r) for r in results],
    }
    ts_name = time.strftime("run_%Y%m%d_%H%M%S.json")
    (RESULTS_DIR / ts_name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = format_markdown_report(results, baseline=baseline_map)
    LATEST_MD_PATH.write_text(md, encoding="utf-8")

    if args.set_baseline:
        BASELINE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nBaseline actualizada en {BASELINE_PATH}")

    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
