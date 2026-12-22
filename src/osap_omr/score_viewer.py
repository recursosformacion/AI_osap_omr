"""Renderizado SVG con Verovio y línea de tiempo canónica por compás para seguimiento sincronizado al audio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import verovio
from music21 import converter

from .vocal_synth import _detect_bpm, build_canonical_measure_grid


def build_synced_score_svg(
    xml_path: Path,
    *,
    bpm_override: float | None = None,
    layout: str = "ribbon",  # "ribbon" (desplazamiento continuo derecha->izquierda) | "pages"
) -> dict[str, Any]:
    """Devuelve SVG de Verovio (tira continua o páginas) + rejilla temporal canónica por compás."""
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene partes.")

    bpm = bpm_override if (bpm_override and 30.0 <= bpm_override <= 220.0) else _detect_bpm(score)
    grid = build_canonical_measure_grid(score, bpm)
    measures_timing = [
        {
            "index": int(g["index"]),
            "number": int(g["number"]),
            "start_s": float(g["start_s"]),
            "end_s": float(g["end_s"]),
        }
        for g in grid
    ]

    eff_layout = "pages" if (layout or "").strip().lower() == "pages" else "ribbon"

    # Renderizar SVG con Verovio (seguro en Windows pasando resourcePath explícito)
    data_dir = Path(verovio.__file__).resolve().parent / "data"
    tk = verovio.toolkit(False)
    if data_dir.is_dir():
        tk.setResourcePath(str(data_dir))

    if eff_layout == "ribbon":
        tk.setOptions(
            {
                "breaks": "none",
                "adjustPageWidth": True,
                "adjustPageHeight": True,
                "scale": 42,
                "mnumInterval": 1,
                "pageMarginTop": 28,
                "pageMarginBottom": 24,
                "pageMarginLeft": 30,
                "pageMarginRight": 30,
                "svgViewBox": True,
                "footer": "none",
                "header": "none",
            }
        )
    else:
        tk.setOptions(
            {
                "pageWidth": 1500,
                "pageHeight": 2200,
                "scale": 40,
                "mnumInterval": 0,
                "adjustPageHeight": True,
                "svgViewBox": True,
                "footer": "none",
                "header": "none",
            }
        )

    tk.loadData(xml_path.read_text(encoding="utf-8", errors="ignore"))
    n_pages = max(1, int(tk.getPageCount()))
    pages = [tk.renderToSVG(p) for p in range(1, n_pages + 1)]

    total_s = measures_timing[-1]["end_s"] if measures_timing else 0.0
    return {
        "layout": eff_layout,
        "bpm": bpm,
        "total_s": total_s,
        "pages": pages,
        "measures": measures_timing,
    }
