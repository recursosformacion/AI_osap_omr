"""Renderizado SVG con Verovio y línea de tiempo por compás para seguimiento sincronizado al audio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import verovio
from music21 import converter, tempo


def _detect_bpm(score: Any) -> float:
    for mm in score.recurse().getElementsByClass(tempo.MetronomeMark):
        bpm = mm.getQuarterBPM()
        if bpm and 30.0 <= float(bpm) <= 220.0:
            return float(bpm)
    return 88.0


def build_synced_score_svg(
    xml_path: Path,
    *,
    bpm_override: float | None = None,
) -> dict[str, Any]:
    """Devuelve páginas SVG de Verovio + marcas de tiempo `(start_s, end_s)` por compás."""
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts)
    if not parts:
        raise ValueError("La partitura no contiene partes.")

    bpm = bpm_override if (bpm_override and 30.0 <= bpm_override <= 220.0) else _detect_bpm(score)
    sec_per_ql = 60.0 / bpm

    # Tiempos exactos por compás (coinciden con la síntesis FluidSynth al mismo BPM)
    p0 = parts[0]
    measures_timing: list[dict[str, Any]] = []
    for idx, m in enumerate(p0.getElementsByClass("Measure")):
        start_ql = float(m.offset)
        dur_ql = float(m.duration.quarterLength)
        if dur_ql <= 0:
            dur_ql = float(m.barDuration.quarterLength) if getattr(m, "barDuration", None) else 4.0
        measures_timing.append(
            {
                "index": idx,
                "number": int(m.number) if isinstance(m.number, int) else idx + 1,
                "start_s": round(start_ql * sec_per_ql, 3),
                "end_s": round((start_ql + dur_ql) * sec_per_ql, 3),
            }
        )

    # Renderizar SVG por páginas con Verovio (seguro en Windows pasando resourcePath explícito)
    data_dir = Path(verovio.__file__).resolve().parent / "data"
    tk = verovio.toolkit(False)
    tk.setResourcePath(str(data_dir))
    tk.setOptions(
        {
            "pageWidth": 1500,
            "pageHeight": 2200,
            "scale": 40,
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
        "bpm": bpm,
        "total_s": total_s,
        "pages": pages,
        "measures": measures_timing,
    }
