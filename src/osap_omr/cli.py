"""CLI de `osap-omr`: convierte un PDF musical en MusicXML + informe de confianza."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from osap_omr.engines import OmrEngineError, run_engine
from osap_omr.postprocess import audit_musicxml
from osap_omr.preprocess import prepare_pdf_pages


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="osap-omr",
        description="Pipeline OMR híbrido para OpenMusicRepository (preprocesado + OMR + auditoría).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    conv = sub.add_parser("convert", help="Convierte páginas de un PDF musical a MusicXML + informe.")
    conv.add_argument("pdf", type=Path, help="Ruta al fichero PDF.")
    conv.add_argument("--out", type=Path, required=True, help="Carpeta de salida.")
    conv.add_argument("--pages", default=None, help="Rango de páginas 1-based (ej. '1', '1-3', 'all').")
    conv.add_argument("--engine", default="homr", choices=["homr", "audiveris"], help="Motor OMR.")
    conv.add_argument("--dpi", type=int, default=300, help="Resolución de renderizado PDF.")
    conv.add_argument(
        "--force-all-pages",
        action="store_true",
        help="Procesar incluso páginas donde no se detectaron pentagramas.",
    )

    args = parser.parse_args()
    if args.cmd == "convert":
        t0 = time.perf_counter()
        pages_dir = args.out / "pages"
        omr_dir = args.out / "omr"
        prepared = prepare_pdf_pages(args.pdf, pages_dir, pages_spec=args.pages, dpi=args.dpi)
        print(f"PDF: {args.pdf.name} | páginas preparadas: {len(prepared)}")

        summary: list[dict[str, object]] = []
        for p in prepared:
            if not p.has_staves and not args.force_all_pages:
                print(
                    f"  [pág {p.page_number}] omitida (sin pentagramas detectados, picos={p.staff_line_peaks})"
                )
                summary.append({"page": p.page_number, "skipped": True, "reason": "no_staves"})
                continue

            print(
                f"  [pág {p.page_number}] {p.width}x{p.height} px (picos={p.staff_line_peaks}) -> ejecutando {args.engine}..."
            )
            t_page = time.perf_counter()
            try:
                xml_path = run_engine(args.engine, p.image_path, omr_dir)
                report = audit_musicxml(xml_path)
                elapsed = round(time.perf_counter() - t_page, 1)
                print(
                    f"    OK en {elapsed}s | partes={report.parts_count} compases={report.total_measures} "
                    f"notas={report.total_notes} exactitud_ritmica={report.rhythm_accuracy_pct}% "
                    f"incidencias={len(report.issues)}"
                )
                summary.append(
                    {
                        "page": p.page_number,
                        "elapsed_s": elapsed,
                        "xml": str(xml_path),
                        "report": report.to_dict(),
                    }
                )
            except OmrEngineError as exc:
                print(f"    ERROR OMR: {exc}")
                summary.append({"page": p.page_number, "error": str(exc)})

        report_path = args.out / "audit_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "pdf": str(args.pdf),
                    "engine": args.engine,
                    "total_elapsed_s": round(time.perf_counter() - t0, 1),
                    "pages": summary,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Informe guardado en: {report_path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
