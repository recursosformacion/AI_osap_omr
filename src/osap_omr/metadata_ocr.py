"""Extracción OCR de metadatos de cabecera (título, subtítulo, compositor, tempo)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from osap_omr.lyrics import _get_ocr


@dataclass
class ScoreMetadata:
    title: str | None = None
    subtitle: str | None = None
    composer: str | None = None
    tempo: str | None = None


def extract_score_metadata(
    first_music_page: Path,
    first_staff_y_top: int,
    *,
    min_score: float = 0.55,
) -> ScoreMetadata:
    """Extrae título, subtítulo, compositor y tempo de la cabecera sobre el primer pentagrama."""
    if not first_music_page.is_file() or first_staff_y_top < 80:
        return ScoreMetadata()

    img = Image.open(first_music_page).convert("RGB")
    w, h = img.size
    header_h = min(h, max(80, first_staff_y_top - 12))
    header = img.crop((0, 0, w, header_h))
    # A 300 DPI la cabecera ya tiene resolución alta; solo escalar si es pequeña (<1400px de ancho)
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

    boxes: list[tuple[float, float, float, float, str]] = []
    for box, text, score in result:
        txt = str(text).strip()
        if float(score) < min_score or len(txt) < 2:
            continue
        xs = [float(pt[0]) / scale for pt in box]
        ys = [float(pt[1]) / scale for pt in box]
        xc = (min(xs) + max(xs)) / 2.0 / max(1, w)
        yc = (min(ys) + max(ys)) / 2.0 / max(1, header_h)
        bh = max(ys) - min(ys)
        # Ignorar avisos legales diminutos en la esquina superior izquierda (ej. "Legalmente Prohibida...")
        if xc < 0.22 and yc < 0.45 and bh < 22:
            continue
        boxes.append((xc, yc, bh, float(score), txt))

    if not boxes:
        return ScoreMetadata()

    title: str | None = None
    subtitle: str | None = None
    composer: str | None = None
    tempo: str | None = None

    # 1. Compositor: caja alineada a la derecha (xc > 0.62) en la parte media/inferior de la cabecera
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

    # 3. Tempo / carácter: caja a la izquierda cerca del pentagrama (xc < 0.42, yc >= 0.55)
    left_low = [b for b in boxes if b[0] < 0.42 and b[1] >= 0.55]
    if left_low:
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
