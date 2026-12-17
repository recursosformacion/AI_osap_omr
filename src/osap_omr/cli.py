"""CLI de `osap-omr`: convierte un PDF musical en MusicXML ensamblado + informe de confianza."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from osap_omr.assembler import StaffOmrResult, assemble_score
from osap_omr.engines import OmrEngineError, run_engine
from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
from osap_omr.postprocess import audit_musicxml
from osap_omr.preprocess import prepare_pdf_pages


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="osap-omr",
        description="Pipeline OMR híbrido para OpenMusicRepository (preprocesado + segmentación + OMR + auditoría).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    conv = sub.add_parser("convert", help="Convierte páginas de un PDF musical a MusicXML + informe.")
    conv.add_argument("pdf", type=Path, help="Ruta al fichero PDF.")
    conv.add_argument("--out", type=Path, required=True, help="Carpeta de salida.")
    conv.add_argument("--pages", default=None, help="Rango de páginas 1-based (ej. '1', '1-3', 'all').")
    conv.add_argument("--engine", default="homr", choices=["homr", "audiveris"], help="Motor OMR.")
    conv.add_argument("--dpi", type=int, default=300, help="Resolución de renderizado PDF.")
    conv.add_argument("--key", default=None, help="Armadura opcional (ej. 'G', 'F', 'Bb', 'D') para forzar consenso.")
    conv.add_argument(
        "--no-lyrics",
        action="store_true",
        help="Desactiva la extracción OCR de letra coral bajo pentagramas vocales.",
    )
    conv.add_argument(
        "--whole-page",
        action="store_true",
        help="Pasar la página entera al motor OMR sin segmentar por pentagramas.",
    )
    conv.add_argument(
        "--force-all-pages",
        action="store_true",
        help="Procesar incluso páginas donde no se detectaron pentagramas.",
    )

    args = parser.parse_args()
    if args.cmd != "convert":
        return 1

    t0 = time.perf_counter()
    pages_dir = args.out / "pages"
    staves_dir = args.out / "staves"
    omr_dir = args.out / "omr"
    prepared = prepare_pdf_pages(args.pdf, pages_dir, pages_spec=args.pages, dpi=args.dpi)
    print(f"PDF: {args.pdf.name} | páginas preparadas: {len(prepared)}")

    if args.whole_page:
        summary: list[dict[str, object]] = []
        for p in prepared:
            if not p.has_staves and not args.force_all_pages:
                print(f"  [pág {p.page_number}] omitida (sin pentagramas)")
                summary.append({"page": p.page_number, "skipped": True})
                continue
            t_page = time.perf_counter()
            try:
                xml_path = run_engine(args.engine, p.image_path, omr_dir)
                report = audit_musicxml(xml_path)
                elapsed = round(time.perf_counter() - t_page, 1)
                print(
                    f"  [pág {p.page_number}] OK en {elapsed}s | partes={report.parts_count} "
                    f"compases={report.total_measures} exactitud_ritmica={report.rhythm_accuracy_pct}%"
                )
                summary.append({"page": p.page_number, "elapsed_s": elapsed, "xml": str(xml_path), "report": report.to_dict()})
            except OmrEngineError as exc:
                print(f"  [pág {p.page_number}] ERROR: {exc}")
                summary.append({"page": p.page_number, "error": str(exc)})
        report_path = args.out / "audit_report.json"
        report_path.write_text(json.dumps({"pdf": str(args.pdf), "pages": summary}, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    # Modo segmentado por sistemas y pentagramas (Fase 1)
    staff_results: list[StaffOmrResult] = []
    layout_summary: list[dict[str, object]] = []

    for p in prepared:
        arr = np.asarray(Image.open(p.image_path).convert("L"))
        staves = detect_staves(arr)
        systems = group_staves_into_systems(arr, staves)
        if not systems and not args.force_all_pages:
            print(f"  [pág {p.page_number}] omitida (sin pentagramas detectados)")
            layout_summary.append({"page": p.page_number, "skipped": True})
            continue

        sys_sizes = [len(s.staves) for s in systems]
        print(f"  [pág {p.page_number}] {len(staves)} pentagramas en {len(systems)} sistemas {sys_sizes}")
        crops = crop_staff_images(p.image_path, systems, staves_dir, p.page_number)
        layout_summary.append({"page": p.page_number, "staves": len(staves), "systems": sys_sizes})

        for crop in crops:
            t_st = time.perf_counter()
            try:
                xml_path = run_engine(args.engine, crop.crop_path, omr_dir)
                staff_results.append(
                    StaffOmrResult(
                        page_number=p.page_number,
                        system_index=crop.system_index,
                        staff_index=crop.staff_index,
                        xml_path=xml_path,
                        crop=crop,
                    )
                )
                print(
                    f"    p{p.page_number} sys{crop.system_index + 1} st{crop.staff_index + 1}: "
                    f"OK ({round(time.perf_counter() - t_st, 1)}s)",
                    flush=True,
                )
            except OmrEngineError as exc:
                print(
                    f"    p{p.page_number} sys{crop.system_index + 1} st{crop.staff_index + 1}: ERROR ({exc})",
                    flush=True,
                )

    assembled_xml = args.out / f"{args.pdf.stem}_assembled.musicxml"
    asm = assemble_score(
        staff_results,
        assembled_xml,
        title=args.pdf.stem.replace("_", " ").title(),
        key_override=args.key,
        extract_lyrics=not args.no_lyrics,
    )
    report = audit_musicxml(assembled_xml)
    total_s = round(time.perf_counter() - t0, 1)
    print(
        f"\nENSAMBLADO en {total_s}s -> {assembled_xml}\n"
        f"  partes={report.parts_count} | compases_por_parte={asm.measures_per_part} "
        f"| notas={report.total_notes} | exactitud_ritmica={report.rhythm_accuracy_pct}% "
        f"| incidencias={len(report.issues)}\n"
        f"  consenso: armadura={asm.detected_key_sharps} | compas={asm.detected_time_signatures} "
        f"| claves={asm.detected_clefs} | silabas_letra={asm.lyrics_attached}"
    )
    report_path = args.out / "audit_report.json"
    report_path.write_text(
        json.dumps(
            {
                "pdf": str(args.pdf),
                "engine": args.engine,
                "mode": "segmented",
                "total_elapsed_s": total_s,
                "layout": layout_summary,
                "assembly": {
                    "parts_count": asm.parts_count,
                    "measures_per_part": asm.measures_per_part,
                    "detected_key_sharps": asm.detected_key_sharps,
                    "detected_time_signatures": asm.detected_time_signatures,
                    "detected_clefs": asm.detected_clefs,
                    "lyrics_attached": asm.lyrics_attached,
                },
                "assembled_xml": str(assembled_xml),
                "report": report.to_dict(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Informe guardado en: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
