"""Capa 1: renderizado PDF a alta resolución, detección de pentagramas y limpieza de imagen."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageOps


@dataclass
class PreparedPage:
    page_number: int  # 1-based
    image_path: Path
    has_staves: bool
    staff_line_peaks: int
    width: int
    height: int


def parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Convierte '1-3,5' en lista ordenada de páginas 1-based válidas."""
    if not spec or spec.strip().lower() == "all":
        return list(range(1, total_pages + 1))
    result: set[int] = set()
    for part in spec.split(","):
        chunk = part.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a_str, b_str = chunk.split("-", 1)
            start = max(1, int(a_str.strip()))
            end = min(total_pages, int(b_str.strip()))
            result.update(range(start, end + 1))
        else:
            p = int(chunk)
            if 1 <= p <= total_pages:
                result.add(p)
    return sorted(result)


def detect_staff_line_peaks(gray: np.ndarray) -> int:
    """Cuenta filas horizontales con densidad de tinta propia de líneas de pentagrama.

    Un pentagrama real produce 5 picos horizontales espaciados regularmente con alta
    cobertura horizontal de tinta (>30% del ancho útil). Las portadas y páginas de
    texto apenas generan 0–2 picos.
    """
    # Invertir: tinta = 1, fondo blanco = 0
    ink = (gray < 180).astype(np.uint8)
    row_density = ink.mean(axis=1)
    strong_rows = row_density > 0.28
    # Contar transiciones False -> True (cada línea horizontal puede ocupar 1–3 px)
    peaks = int(np.sum(strong_rows[1:] & ~strong_rows[:-1]))
    return peaks


def clean_score_image(img: Image.Image) -> Image.Image:
    """Normaliza contraste y convierte a escala de grises limpia sin destruir trazos finos."""
    gray = ImageOps.grayscale(img)
    # Autocontraste suave (1% recorte) para limpiar papel amarillento o sombras de escáner
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    return enhanced


def prepare_pdf_pages(
    pdf_path: Path,
    out_dir: Path,
    *,
    pages_spec: str | None = None,
    dpi: int = 300,
    min_staff_peaks: int = 5,
) -> list[PreparedPage]:
    """Renderiza las páginas seleccionadas del PDF, detecta pentagramas y guarda PNGs limpios."""
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    try:
        selected = parse_page_spec(pages_spec, len(doc))
        prepared: list[PreparedPage] = []
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)

        for page_num in selected:
            page = doc[page_num - 1]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            raw_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            cleaned = clean_score_image(raw_img)
            arr = np.asarray(cleaned)
            peaks = detect_staff_line_peaks(arr)
            has_staves = peaks >= min_staff_peaks
            img_path = out_dir / f"page_{page_num:03d}.png"
            cleaned.save(img_path)
            prepared.append(
                PreparedPage(
                    page_number=page_num,
                    image_path=img_path,
                    has_staves=has_staves,
                    staff_line_peaks=peaks,
                    width=cleaned.width,
                    height=cleaned.height,
                )
            )
        return prepared
    finally:
        doc.close()
