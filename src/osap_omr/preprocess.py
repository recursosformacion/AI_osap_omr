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


_ALL_TOKENS = frozenset({"all", "todas", "todo", "*"})
_END_TOKENS = frozenset({"", "fin", "final", "find", "end", "last", "ultima", "última", "n"})
_START_TOKENS = frozenset({"", "inicio", "start", "first", "primera"})


def parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Convierte 'all', '1-3,5', '3-fin', '3-end', '3-' o '-4' en lista ordenada de páginas 1-based."""
    if total_pages <= 0:
        return []
    raw = (spec or "").strip().lower()
    if not raw or raw in _ALL_TOKENS:
        return list(range(1, total_pages + 1))
    result: set[int] = set()
    for part in raw.split(","):
        chunk = part.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a_str, b_str = (s.strip() for s in chunk.split("-", 1))
            start = 1 if a_str in _START_TOKENS else max(1, int(a_str))
            end = total_pages if b_str in _END_TOKENS else min(total_pages, int(b_str))
            if start <= end:
                result.update(range(start, end + 1))
        else:
            p = total_pages if chunk in _END_TOKENS else int(chunk)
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


def deskew_score_image(gray_img: Image.Image) -> tuple[Image.Image, float]:
    """Endereza una partitura escaneada (-2.5°..+2.5°) maximizando la nitidez horizontal de pentagramas."""
    # Reducir a ~700 px de ancho para buscar el ángulo óptimo en <30 ms
    scale = 700.0 / max(1, gray_img.width)
    small = gray_img.resize(
        (max(1, int(gray_img.width * scale)), max(1, int(gray_img.height * scale))),
        Image.Resampling.BILINEAR,
    )
    best_angle = 0.0
    best_score = -1.0
    for tenths in range(-25, 26, 2):
        angle = tenths / 10.0
        rot = small.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        arr = (np.asarray(rot) < 185).astype(np.float32)
        score = float(np.var(arr.mean(axis=1)))
        if score > best_score:
            best_score = score
            best_angle = angle
    # Ajuste fino alrededor del mejor ángulo (±0.3° en pasos de 0.1°)
    center = round(best_angle * 10)
    for tenths in range(center - 3, center + 4):
        angle = tenths / 10.0
        rot = small.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        arr = (np.asarray(rot) < 185).astype(np.float32)
        score = float(np.var(arr.mean(axis=1)))
        if score > best_score:
            best_score = score
            best_angle = angle
    if abs(best_angle) < 0.05:
        return gray_img, 0.0
    rotated = gray_img.rotate(best_angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    return rotated, best_angle


def clean_score_image(img: Image.Image) -> Image.Image:
    """Normaliza contraste, endereza escaneo y convierte a escala de grises limpia."""
    gray = ImageOps.grayscale(img)
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    deskewed, _ = deskew_score_image(enhanced)
    return deskewed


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
