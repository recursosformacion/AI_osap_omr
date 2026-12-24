"""Detección de anotaciones musicales sobre el pentagrama (expresiones, cambios de tempo y reguladores `<` / `>`).

Opera sobre la franja inmediatamente superior a cada pentagrama (`y_top - 4.2*ls .. y_top - 0.5*ls`):
1. **Reguladores gráficos (hairpins)**: detecta componentes conectados largos cuya apertura vertical
   crece de izquierda a derecha (`<` crescendo) o decrece (`>` diminuendo) y emite `dynamics.Crescendo`
   / `dynamics.Diminuendo` (MusicXML `<wedge>`).
2. **Expresiones y navegación** (*Fine*, *molto rit.*, *Più mosso*, *a tempo*, *espressivo*, *D.C.*…):
   lee la franja superior por capa vectorial PDF (si existe) o RapidOCR y filtra estrictamente
   términos musicales reconocidos para inyectar `<direction placement="above">`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from music21 import dynamics, expressions, stream, tempo
from PIL import Image

from osap_omr.layout import StaffCrop
from osap_omr.lyrics import _fit_bounds_to_measures, _get_ocr

_MUSICAL_EXPR_RE = re.compile(
    r"\b("
    r"fine|rit\.?|rall\.?|accel\.?|molto|poco|pi[uù]|meno|mosso|a\s+tempo|tempo\s+i|"
    r"andante|andantino|allegro|allegretto|adagio|largo|lento|moderato|vivace|presto|grave|"
    r"espress\.?|espressivo|dolce|cantabile|legato|marcato|staccato|tenuto|sotto\s+voce|"
    r"cresc\.?|dim\.?|decresc\.?|smorz\.?|morendo|calando|allarg\.?|"
    r"d\.c\.?|d\.s\.?|coda|al\s+fine|1st|2nd|3rd|volta|time|tutti|solo|soli"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class AboveStaffAnnotation:
    measure_index: int
    kind: str  # "text" | "crescendo" | "diminuendo"
    text: str = ""
    x_rel: float = 0.0


def detect_hairpins_in_system(
    crop: StaffCrop,
    *,
    expected_measures: int | None = None,
    page_img_cache: dict[str, Image.Image] | None = None,
) -> list[AboveStaffAnnotation]:
    """Detecta reguladores `<` (crescendo) y `>` (diminuendo) encima de cada compás del sistema."""
    if crop.page_image_path is None or not crop.page_image_path.is_file() or len(crop.measure_bounds_x) < 2:
        return []

    bounds = _fit_bounds_to_measures(crop.measure_bounds_x, expected_measures)
    n_measures = len(bounds) - 1
    if n_measures <= 0:
        return []

    cache_key = str(crop.page_image_path)
    if page_img_cache is not None and cache_key in page_img_cache:
        img = page_img_cache[cache_key]
    else:
        img = Image.open(crop.page_image_path).convert("L")
        if page_img_cache is not None:
            page_img_cache[cache_key] = img

    w, _h = img.size
    ls = max(5.0, float(crop.line_spacing or 12.0))
    y_top = crop.page_y_top if crop.page_y_top > 0 else crop.staff_y_top
    band_y0 = max(0, round(y_top - ls * 3.8))
    band_y1 = max(band_y0 + 1, round(y_top - ls * 0.55))
    if band_y1 - band_y0 < 10:
        return []

    out: list[AboveStaffAnnotation] = []
    for m_idx in range(n_measures):
        x0 = max(0, min(w - 1, int(bounds[m_idx]) + 6))
        x1 = max(x0 + 1, min(w, int(bounds[m_idx + 1]) - 6))
        cell_w = x1 - x0
        if cell_w < int(ls * 4.5):
            continue

        patch = np.asarray(img.crop((x0, band_y0, x1, band_y1))) < 175
        if not np.any(patch):
            continue

        # Buscar un segmento horizontal continuo largo (sin huecos > 4 px)
        col_has = patch.any(axis=0)
        best_span = (0, 0)
        cur_start: int | None = None
        gap = 0
        for cx, has in enumerate(col_has):
            if has:
                if cur_start is None:
                    cur_start = cx
                gap = 0
            elif cur_start is not None:
                gap += 1
                if gap > 5:
                    end_c = cx - gap + 1
                    if end_c - cur_start > best_span[1] - best_span[0]:
                        best_span = (cur_start, end_c)
                    cur_start = None
                    gap = 0
        if cur_start is not None:
            end_c = len(col_has) - gap
            if end_c - cur_start > best_span[1] - best_span[0]:
                best_span = (cur_start, end_c)

        sx0, sx1 = best_span
        span_w = sx1 - sx0
        if span_w < max(int(ls * 4.0), int(cell_w * 0.34)):
            continue

        sub = patch[:, sx0:sx1]
        ys_all = np.where(sub.any(axis=1))[0]
        if len(ys_all) == 0:
            continue
        total_h = int(ys_all[-1] - ys_all[0] + 1)
        if total_h < max(5, int(ls * 0.45)) or total_h > int(ls * 2.4):
            continue

        # Un regulador `<` / `>` es hueco por dentro: la densidad media de tinta del rectángulo es baja
        bbox_ink = float(sub[ys_all[0] : ys_all[-1] + 1, :].mean())
        if bbox_ink > 0.38 or bbox_ink < 0.03:
            continue

        # Medir apertura vertical (y_max - y_min) en el cuarto izquierdo vs cuarto derecho
        q = max(4, span_w // 4)
        left_ys = np.where(sub[:, :q].any(axis=1))[0]
        right_ys = np.where(sub[:, -q:].any(axis=1))[0]
        if len(left_ys) == 0 or len(right_ys) == 0:
            continue
        left_h = float(left_ys[-1] - left_ys[0] + 1)
        right_h = float(right_ys[-1] - right_ys[0] + 1)

        if right_h >= left_h * 1.65 and right_h >= ls * 0.55:
            out.append(
                AboveStaffAnnotation(
                    measure_index=m_idx,
                    kind="crescendo",
                    x_rel=round(sx0 / float(cell_w), 3),
                )
            )
        elif left_h >= right_h * 1.65 and left_h >= ls * 0.55:
            out.append(
                AboveStaffAnnotation(
                    measure_index=m_idx,
                    kind="diminuendo",
                    x_rel=round(sx0 / float(cell_w), 3),
                )
            )
    return out


def extract_above_staff_expressions(
    crop: StaffCrop,
    *,
    expected_measures: int | None = None,
    page_img_cache: dict[str, Image.Image] | None = None,
    pdf_words: list[tuple[float, float, float, float, str]] | None = None,
    min_score: float = 0.55,
) -> list[AboveStaffAnnotation]:
    """Extrae anotaciones musicales (Fine, molto rit., Più mosso, espressivo…) encima del pentagrama."""
    if crop.page_image_path is None or not crop.page_image_path.is_file() or len(crop.measure_bounds_x) < 2:
        return []

    bounds = _fit_bounds_to_measures(crop.measure_bounds_x, expected_measures)
    n_measures = len(bounds) - 1
    if n_measures <= 0:
        return []

    ls = max(5.0, float(crop.line_spacing or 12.0))
    y_top = crop.page_y_top if crop.page_y_top > 0 else crop.staff_y_top
    band_y0 = max(0, round(y_top - ls * 4.5))
    band_y1 = max(band_y0 + 1, round(y_top - ls * 0.45))
    if band_y1 - band_y0 < 14:
        return []

    raw_items: list[tuple[int, float, str]] = []
    if pdf_words:
        # Agrupar palabras vectoriales de la franja superior por compás
        by_m: dict[int, list[tuple[float, str]]] = {}
        for wx0, wy0, wx1, wy1, word in pdf_words:
            yc = (wy0 + wy1) / 2.0
            if yc < band_y0 or yc > band_y1:
                continue
            xm = (wx0 + wx1) / 2.0
            if xm < bounds[0] - 20 or xm > bounds[-1] + 20:
                continue
            m_idx = n_measures - 1
            for idx in range(n_measures):
                if xm < bounds[idx + 1]:
                    m_idx = idx
                    break
            by_m.setdefault(m_idx, []).append((xm, word.strip()))
        for m_idx, wlist in by_m.items():
            wlist.sort(key=lambda t: t[0])
            phrase = " ".join(t[1] for t in wlist if t[1]).strip()
            if phrase and _MUSICAL_EXPR_RE.search(phrase):
                cell_w = max(1.0, float(bounds[m_idx + 1] - bounds[m_idx]))
                xr = max(0.0, min(1.0, (wlist[0][0] - bounds[m_idx]) / cell_w))
                raw_items.append((m_idx, xr, phrase))
    else:
        cache_key = str(crop.page_image_path)
        if page_img_cache is not None and cache_key in page_img_cache:
            img = page_img_cache[cache_key]
        else:
            img = Image.open(crop.page_image_path).convert("L")
            if page_img_cache is not None:
                page_img_cache[cache_key] = img
        w, _h = img.size
        sx0 = max(0, int(bounds[0]) - 10)
        sx1 = min(w, int(bounds[-1]) + 10)
        if sx1 - sx0 < 24:
            return []
        strip = img.crop((sx0, band_y0, sx1, band_y1))
        if float((np.asarray(strip) < 180).mean()) < 0.002:
            return []
        ocr = _get_ocr()
        res, _ = ocr(np.asarray(strip.convert("RGB")), use_cls=False)
        by_m_ocr: dict[int, list[tuple[float, str]]] = {}
        for box, text, score in res or []:
            if float(score) < min_score or not text:
                continue
            txt = str(text).strip()
            if not _MUSICAL_EXPR_RE.search(txt):
                continue
            xs = [float(pt[0]) + sx0 for pt in box]
            xm = sum(xs) / len(xs)
            m_idx = n_measures - 1
            for idx in range(n_measures):
                if xm < bounds[idx + 1]:
                    m_idx = idx
                    break
            by_m_ocr.setdefault(m_idx, []).append((xm, txt))
        for m_idx, items in by_m_ocr.items():
            items.sort(key=lambda t: t[0])
            phrase = " ".join(t[1] for t in items).strip()
            cell_w = max(1.0, float(bounds[m_idx + 1] - bounds[m_idx]))
            xr = max(0.0, min(1.0, (items[0][0] - bounds[m_idx]) / cell_w))
            raw_items.append((m_idx, xr, phrase))

    return [
        AboveStaffAnnotation(measure_index=m_idx, kind="text", text=txt, x_rel=xr)
        for m_idx, xr, txt in sorted(raw_items, key=lambda t: (t[0], t[1]))
    ]


def attach_above_staff_annotations(
    measures: list[stream.Measure],
    annotations: list[AboveStaffAnnotation],
    *,
    part: stream.Part | None = None,
) -> int:
    """Inyecta expresiones de texto y reguladores `<` / `>` en los compases `music21`."""
    count = 0
    for ann in annotations:
        if not (0 <= ann.measure_index < len(measures)):
            continue
        m = measures[ann.measure_index]
        if ann.kind == "text" and ann.text:
            # Si es cambio de tempo conocido (p. ej. Più mosso), insertar TextExpression arriba
            te = expressions.TextExpression(ann.text)
            te.placement = "above"
            te.style.fontStyle = "italic"
            m.insert(0.0, te)
            # Si menciona "più mosso" o "a tempo", añadir también marca metronómica opcional
            low = ann.text.lower()
            if "più mosso" in low or "piu mosso" in low:
                mm = tempo.MetronomeMark(text=None, number=72.0)
                mm.placement = "above"
                m.insert(0.0, mm)
            count += 1
        elif ann.kind in ("crescendo", "diminuendo") and part is not None:
            notes_in_m = list(m.notesAndRests)
            if not notes_in_m:
                continue
            sp: Any = (
                dynamics.Crescendo(notes_in_m[0], notes_in_m[-1])
                if ann.kind == "crescendo"
                else dynamics.Diminuendo(notes_in_m[0], notes_in_m[-1])
            )
            sp.placement = "above"
            part.insert(0, sp)
            count += 1
    return count
