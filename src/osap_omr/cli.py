"""CLI de `osap-omr`: convierte un PDF musical en MusicXML ensamblado + informe de confianza."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from osap_omr.assembler import StaffOmrResult, assemble_score
from osap_omr.engines import OmrEngineError, default_omr_workers, run_engine, run_engine_batch
from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
from osap_omr.metadata_ocr import ScoreMetadata, extract_score_metadata
from osap_omr.postprocess import audit_musicxml
from osap_omr.preprocess import prepare_pdf_pages
from osap_omr.visual_verify import run_visual_verification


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
        "--bars-per-system",
        type=int,
        default=0,
        help="Compases por sistema (<print new-system='yes'/>). 0 = respetar sistemas originales del PDF (recomendado).",
    )
    conv.add_argument(
        "--no-visual-verify",
        action="store_true",
        help="Desactiva la comparación óptica compás a compás con Verovio (visual_diff.html).",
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

    srv = sub.add_parser("serve", help="Arranca el microservicio HTTP interno de osap-omr.")
    srv.add_argument("--host", default="127.0.0.1", help="Host de escucha (por defecto 127.0.0.1).")
    srv.add_argument("--port", type=int, default=8010, help="Puerto HTTP (por defecto 8010).")
    srv.add_argument("--work-dir", type=Path, default=Path("output/server_jobs"), help="Directorio de trabajo para jobs.")

    arr_cmd = sub.add_parser("arrange-satb", help="Genera un arreglo coral SATB a partir de un MusicXML.")
    arr_cmd.add_argument("xml", type=Path, help="MusicXML de entrada.")
    arr_cmd.add_argument("--out", type=Path, required=True, help="Ruta del MusicXML SATB de salida.")
    arr_cmd.add_argument(
        "--keep-accompaniment",
        action="store_true",
        help="Mantiene el acompañamiento (teclado/órgano) además de las 4 voces SATB.",
    )

    adapt_cmd = sub.add_parser("arrange", help="Adapta un MusicXML a cualquier formación (coro, cámara, orquesta, piano).")
    adapt_cmd.add_argument("xml", type=Path, help="MusicXML de entrada.")
    adapt_cmd.add_argument("--out", type=Path, required=True, help="Ruta del MusicXML adaptado.")
    adapt_cmd.add_argument(
        "--preset",
        default="satb",
        help="Formación destino (satb, satb_accomp, ssa, ttbb, string_quartet, string_orchestra, woodwind_quintet, brass_quintet, chamber_orchestra, piano_reduction).",
    )
    adapt_cmd.add_argument(
        "--transpose",
        type=int,
        default=0,
        help="Transposición en semitonos (-12..+12).",
    )

    args = parser.parse_args()
    if args.cmd == "serve":
        import uvicorn

        from osap_omr.server import create_app

        uvicorn.run(create_app(work_root=args.work_dir), host=args.host, port=args.port)
        return 0
    if args.cmd == "arrange-satb":
        from osap_omr.arrange_satb import arrange_score_satb

        res = arrange_score_satb(args.xml, args.out, keep_accompaniment=args.keep_accompaniment)
        print(
            f"SATB ({res.mode}) generado -> {res.out_xml} | "
            f"tonalidad={res.detected_key} | partes={res.parts_count} | compases={res.measures_count} "
            f"| paralelas_evitadas={res.parallel_fifths_avoided}"
        )
        return 0
    if args.cmd == "arrange":
        from osap_omr.arranger import arrange_score

        res2 = arrange_score(args.xml, args.out, preset=args.preset, transpose_semitones=args.transpose)
        print(
            f"{res2.preset_label} ({res2.mode}) -> {res2.out_xml} | "
            f"tonalidad={res2.detected_key} | partes={res2.parts_count} | compases={res2.measures_count}"
        )
        return 0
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

    # Modo segmentado por sistemas y pentagramas (Fases 1-3)
    staff_results: list[StaffOmrResult] = []
    layout_summary: list[dict[str, object]] = []
    score_meta: ScoreMetadata | None = None
    all_crops: list[tuple[int, object]] = []

    for p in prepared:
        arr = np.asarray(Image.open(p.image_path).convert("L"))
        staves = detect_staves(arr)
        systems = group_staves_into_systems(arr, staves)
        if not systems and not args.force_all_pages:
            print(f"  [pág {p.page_number}] omitida (sin pentagramas detectados)")
            layout_summary.append({"page": p.page_number, "skipped": True})
            continue

        if score_meta is None and staves:
            score_meta = extract_score_metadata(p.image_path, staves[0].y_top)
            if score_meta.title or score_meta.composer:
                print(
                    f"  [metadatos OCR] título={score_meta.title!r} | compositor={score_meta.composer!r} "
                    f"| subtítulo={score_meta.subtitle!r}",
                    flush=True,
                )

        sys_sizes = [len(s.staves) for s in systems]
        print(f"  [pág {p.page_number}] {len(staves)} pentagramas en {len(systems)} sistemas {sys_sizes}")
        crops = crop_staff_images(p.image_path, systems, staves_dir, p.page_number)
        layout_summary.append({"page": p.page_number, "staves": len(staves), "systems": sys_sizes})
        for crop in crops:
            all_crops.append((p.page_number, crop))

    t_omr = time.perf_counter()
    workers = default_omr_workers()
    print(f"  ejecutando OMR ({args.engine}) sobre {len(all_crops)} pentagramas con {workers} workers...", flush=True)
    batch_out = run_engine_batch(
        args.engine,
        [c.crop_path for _pn, c in all_crops],
        omr_dir,
        workers=workers,
    )
    for (page_num, crop), (_img_p, xml_path, err) in zip(all_crops, batch_out, strict=True):
        if xml_path is not None:
            staff_results.append(
                StaffOmrResult(
                    page_number=page_num,
                    system_index=crop.system_index,
                    staff_index=crop.staff_index,
                    xml_path=xml_path,
                    crop=crop,
                )
            )
        else:
            print(
                f"    p{page_num} sys{crop.system_index + 1} st{crop.staff_index + 1}: ERROR ({err})",
                flush=True,
            )
    print(f"  OMR completado: {len(staff_results)}/{len(all_crops)} pentagramas en {round(time.perf_counter() - t_omr, 1)}s", flush=True)

    assembled_xml = args.out / f"{args.pdf.stem}_assembled.musicxml"
    asm = assemble_score(
        staff_results,
        assembled_xml,
        title=args.pdf.stem.replace("_", " ").title(),
        score_metadata=score_meta,
        key_override=args.key,
        extract_lyrics=not args.no_lyrics,
        bars_per_system=args.bars_per_system,
        pdf_path=args.pdf,
        pdf_dpi=args.dpi,
    )
    report = audit_musicxml(assembled_xml)

    visual_summary_dict: dict[str, object] | None = None
    if not args.no_visual_verify and asm.measure_refs:
        diff_html = args.out / "visual_diff.html"
        extra_warns = asm.musical_rules.homophonic_rest_warnings if asm.musical_rules else None
        vis = run_visual_verification(
            assembled_xml, asm.measure_refs, report, diff_html, extra_warnings=extra_warns
        )
        visual_summary_dict = vis.to_dict()
        print(
            f"  verificación óptica (Verovio): {vis.checked_measures} compases | "
            f"similitud_media={vis.mean_optical_score}% | sospechosos={vis.suspicious_measures} -> {diff_html}",
            flush=True,
        )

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
                "metadata": {
                    "title": score_meta.title if score_meta else None,
                    "subtitle": score_meta.subtitle if score_meta else None,
                    "composer": score_meta.composer if score_meta else None,
                    "tempo": score_meta.tempo if score_meta else None,
                },
                "layout": layout_summary,
                "assembly": {
                    "parts_count": asm.parts_count,
                    "measures_per_part": asm.measures_per_part,
                    "detected_key_sharps": asm.detected_key_sharps,
                    "detected_time_signatures": asm.detected_time_signatures,
                    "detected_clefs": asm.detected_clefs,
                    "lyrics_attached": asm.lyrics_attached,
                    "bars_per_system": args.bars_per_system,
                },
                "assembled_xml": str(assembled_xml),
                "report": report.to_dict(),
                "visual_verification": visual_summary_dict,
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
