"""Extracción híbrida (vectorial PDF + respaldo OCR) de metadatos de cabecera.

En PDFs digitales (exportados desde MuseScore, Finale, Sibelius, Dorico, LilyPond) extrae
título, subtítulo, compositor y tempo directamente del texto Unicode vectorial (100 % fiel,
<10 ms). En PDFs escaneados o imágenes sin capa de texto, hace fallback automático a RapidOCR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from osap_omr.lyrics import _get_ocr, extract_pdf_page_words


@dataclass
class ScoreMetadata:
    title: str | None = None
    subtitle: str | None = None
    composer: str | None = None
    tempo: str | None = None


def _group_vector_header_boxes(
    pdf_path: Path,
    page_number: int,
    width: int,
    header_h: int,
    *,
    dpi: int = 300,
) -> list[tuple[float, float, float, float, str]]:
    """Agrupa palabras vectoriales de la cabecera en líneas con coordenadas normalizadas."""
    words = extract_pdf_page_words(pdf_path, page_number, dpi=dpi)
    header_words = [w for w in words if w[3] <= header_h + 6 and len(w[4].strip()) >= 1]
    if not header_words:
        return []

    # Agrupar en líneas por cercanía vertical (yc) y proximidad horizontal
    header_words.sort(key=lambda w: ((w[1] + w[3]) * 0.5, w[0]))
    clusters: list[list[tuple[float, float, float, float, str]]] = []
    for w_item in header_words:
        wx0, wy0, wx1, wy1, _txt = w_item
        wyc = (wy0 + wy1) * 0.5
        wh = max(8.0, wy1 - wy0)
        placed = False
        for cl in clusters:
            last = cl[-1]
            lyc = (last[1] + last[3]) * 0.5
            lh = max(8.0, last[3] - last[1])
            # Misma línea vertical y hueco horizontal razonable (< 18 % del ancho)
            if abs(wyc - lyc) <= max(wh, lh) * 0.65 and (wx0 - last[2]) <= width * 0.16:
                cl.append(w_item)
                placed = True
                break
        if not placed:
            clusters.append([w_item])

    boxes: list[tuple[float, float, float, float, str]] = []
    for cl in clusters:
        cl.sort(key=lambda w: w[0])
        txt = " ".join(w[4] for w in cl).strip()
        if len(txt) < 2 or not re.search(r"[A-Za-zÀ-ÿ0-9]", txt):
            continue
        x0 = min(w[0] for w in cl)
        y0 = min(w[1] for w in cl)
        x1 = max(w[2] for w in cl)
        y1 = max(w[3] for w in cl)
        xc = (x0 + x1) * 0.5 / max(1, width)
        yc = (y0 + y1) * 0.5 / max(1, header_h)
        bh = y1 - y0
        if xc < 0.22 and yc < 0.45 and bh < 22:
            continue
        boxes.append((xc, yc, bh, 1.0, txt))
    return boxes


def extract_score_metadata(
    first_music_page: Path,
    first_staff_y_top: int,
    *,
    min_score: float = 0.55,
    pdf_path: Path | None = None,
    page_number: int = 1,
    dpi: int = 300,
) -> ScoreMetadata:
    """Extrae título, subtítulo, compositor y tempo (vectorial si es PDF digital, OCR si es escaneo)."""
    if not first_music_page.is_file() or first_staff_y_top < 80:
        return ScoreMetadata()

    img = Image.open(first_music_page).convert("RGB")
    w, h = img.size
    header_h = min(h, max(80, first_staff_y_top - 12))

    # 1. Intentar extracción vectorial directa (PDFs digitales: 100 % exacta, 0 errores OCR)
    boxes: list[tuple[float, float, float, float, str]] = []
    if pdf_path is not None and pdf_path.is_file():
        boxes = _group_vector_header_boxes(pdf_path, page_number, w, header_h, dpi=dpi)

    # 2. Respaldo automático con RapidOCR para PDFs escaneados / imágenes sin texto vectorial
    if not boxes:
        header = img.crop((0, 0, w, header_h))
        scale = 1.5 if w < 1400 else 1.0
        if scale != 1.0:
            header_up = header.resize(
                (max(1, round(header.width * scale)), max(1, round(header.height * scale))),
                Image.Resampling.LANCZOS,
            )
        else:
            header_up = header

        ocr = _get_ocr()
        result, _ = ocr(np.asarray(header_up), use_cls=False)
        if not result:
            return ScoreMetadata()

        for box, text, score in result:
            txt = str(text).strip()
            if float(score) < min_score or len(txt) < 2:
                continue
            xs = [float(pt[0]) / scale for pt in box]
            ys = [float(pt[1]) / scale for pt in box]
            xc = (min(xs) + max(xs)) / 2.0 / max(1, w)
            yc = (min(ys) + max(ys)) / 2.0 / max(1, header_h)
            bh = max(ys) - min(ys)
            if xc < 0.22 and yc < 0.45 and bh < 22:
                continue
            boxes.append((xc, yc, bh, float(score), txt))

    if not boxes:
        return ScoreMetadata()

    title: str | None = None
    subtitle: str | None = None
    composer: str | None = None
    tempo: str | None = None

    # 1. Compositor: caja alineada a la derecha (xc > 0.62)
    right_boxes = [b for b in boxes if b[0] >= 0.62]
    if right_boxes:
        right_boxes.sort(key=lambda b: b[1])
        composer = " ".join(b[4] for b in right_boxes[:2])

    # 2. Título y subtítulo: cajas centradas (0.28 <= xc <= 0.72) en la zona superior
    center_boxes = [b for b in boxes if 0.28 <= b[0] <= 0.72 and b[1] <= 0.85]
    if center_boxes:
        center_boxes.sort(key=lambda b: b[1])
        title = center_boxes[0][4]
        if len(center_boxes) >= 2:
            subtitle = center_boxes[1][4]

    # 3. Tempo / carácter: cajas cerca del pentagrama (yc >= 0.55, xc < 0.55)
    # Priorizamos líneas que contengan un término de tempo o marca metronómica ("= 54", "= ca. 54")
    # para no mezclar el nombre del letrista (p. ej. "Josep Ma Rovira") con el tempo.
    left_low = [b for b in boxes if b[0] < 0.55 and b[1] >= 0.55]
    if left_low:
        left_low.sort(key=lambda b: (round(b[1] * 8), b[0]))
        tempo_re = re.compile(
            r"(?:=\s*(?:ca\.?)?\s*\d{2,3}|andante|allegro|adagio|largo|lento|moderato|vivace|presto|mosso|grave)",
            re.IGNORECASE,
        )
        tempo_boxes = [b for b in left_low if tempo_re.search(b[4])]
        if tempo_boxes:
            # Incluir también cualquier caja en la misma línea Y que el tempo (p. ej. "(= ca. 54)" a su derecha)
            ty = tempo_boxes[0][1]
            same_row = [b for b in left_low if abs(b[1] - ty) <= 0.12]
            same_row.sort(key=lambda b: b[0])
            tempo = " ".join(b[4] for b in same_row[:3])
        else:
            left_low.sort(key=lambda b: b[0])
            tempo = " ".join(b[4] for b in left_low[:2])

    def _clean(val: str | None) -> str | None:
        if not val:
            return None
        return re.sub(r"([a-zà-ÿ])([A-ZÀ-Ý])", r"\1 \2", val).strip()

    return ScoreMetadata(
        title=_clean(title),
        subtitle=_clean(subtitle),
        composer=_clean(composer),
        tempo=_clean(tempo),
    )
