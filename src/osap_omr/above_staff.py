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


def _connected_components_mask(ink: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Extrae componentes 8-conectados de una máscara booleana pequeña.

    Devuelve `(x0, y0, x1, y1, comp_mask)` en coordenadas locales de `ink`.
    """
    h, w = ink.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(ink)
    comps: list[tuple[int, int, int, int, np.ndarray]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        pts_y: list[int] = []
        pts_x: list[int] = []
        min_x = max_x = sx
        min_y = max_y = sy
        while stack:
            cy, cx = stack.pop()
            pts_y.append(cy)
            pts_x.append(cx)
            if cx < min_x:
                min_x = cx
            elif cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            elif cy > max_y:
                max_y = cy
            y_lo = max(0, cy - 1)
            y_hi = min(h - 1, cy + 1)
            x_lo = max(0, cx - 1)
            x_hi = min(w - 1, cx + 1)
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if ink[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        bw = max_x - min_x + 1
        bh = max_y - min_y + 1
        mask = np.zeros((bh, bw), dtype=bool)
        for py, px in zip(pts_y, pts_x, strict=True):
            mask[py - min_y, px - min_x] = True
        comps.append((min_x, min_y, max_x, max_y, mask))
    return comps


def detect_hairpins_in_system(
    crop: StaffCrop,
    *,
    expected_measures: int | None = None,
    page_img_cache: dict[str, Image.Image] | None = None,
) -> list[AboveStaffAnnotation]:
    """Detecta reguladores `<` (crescendo) y `>` (diminuendo) encima de cada compás del sistema.

    Usa componentes 2D conectados para aislar cada cuña (`<` / `>`) de las plicas inferiores y
    del texto superior (las letras son muchos componentes pequeños, nunca una cuña continua).
    """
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

    sx0 = max(0, int(bounds[0]))
    sx1 = min(w, int(bounds[-1]))
    if sx1 - sx0 < int(ls * 4.5):
        return []

    patch = np.asarray(img.crop((sx0, band_y0, sx1, band_y1))) < 175
    if not np.any(patch):
        return []

    out: list[AboveStaffAnnotation] = []
    seen_measures: set[int] = set()
    for cx0, _cy0, cx1, _cy1, mask in _connected_components_mask(patch):
        bh, bw = mask.shape
        if bw < int(ls * 4.5):
            continue
        if bh < max(5, int(ls * 0.45)) or bh > int(ls * 2.4):
            continue
        # Una cuña `<` o `>` es hueca por dentro y muy fina
        bbox_ink = float(mask.mean())
        if bbox_ink > 0.34 or bbox_ink < 0.03:
            continue

        # Comparar apertura vertical en el extremo izquierdo (20%) vs derecho (20%)
        q = max(4, bw // 5)
        left_ys = np.where(mask[:, :q].any(axis=1))[0]
        right_ys = np.where(mask[:, -q:].any(axis=1))[0]
        if len(left_ys) == 0 or len(right_ys) == 0:
            continue
        left_h = float(left_ys[-1] - left_ys[0] + 1)
        right_h = float(right_ys[-1] - right_ys[0] + 1)

        kind: str | None = None
        if right_h >= left_h * 1.65 and right_h >= ls * 0.55:
            kind = "crescendo"
        elif left_h >= right_h * 1.65 and left_h >= ls * 0.55:
            kind = "diminuendo"
        if kind is None:
            continue

        abs_cx = sx0 + (cx0 + cx1) / 2.0
        m_idx = n_measures - 1
        for idx in range(n_measures):
            if abs_cx < bounds[idx + 1]:
                m_idx = idx
                break
        if m_idx in seen_measures:
            continue
        seen_measures.add(m_idx)
        cell_w = max(1.0, float(bounds[m_idx + 1] - bounds[m_idx]))
        x_rel = max(0.0, min(1.0, (sx0 + cx0 - bounds[m_idx]) / cell_w))
        out.append(
            AboveStaffAnnotation(
                measure_index=m_idx,
                kind=kind,
                x_rel=round(x_rel, 3),
            )
        )
    out.sort(key=lambda a: (a.measure_index, a.x_rel))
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
    # En sistemas >= 1 ampliamos la franja hasta 6.5*ls para captar bloques de 2 líneas
    # como "3rd time / molto rit." o "Più mosso" sin tocar el sistema anterior.
    top_mult = 4.2 if crop.system_index == 0 else 6.5
    band_y0 = max(0, round(y_top - ls * top_mult))
    band_y1 = max(band_y0 + 1, round(y_top - ls * 0.45))
    if band_y1 - band_y0 < 14:
        return []

    raw_items: list[tuple[int, float, str]] = []
    if pdf_words:
        by_m: dict[int, list[tuple[float, float, str]]] = {}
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
            by_m.setdefault(m_idx, []).append((xm, yc, word.strip()))
        for m_idx, wlist in by_m.items():
            wlist.sort(key=lambda t: (round(t[1] / max(ls * 1.2, 1.0)), t[0]))
            phrase = " ".join(t[2] for t in wlist if t[2]).strip()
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
        sx0 = max(0, int(bounds[0]) - 20)
        sx1 = min(w, int(bounds[-1]) + 20)
        if sx1 - sx0 < 24:
            return []
        strip_full = img.crop((sx0, band_y0, sx1, band_y1))
        if float((np.asarray(strip_full) < 180).mean()) < 0.0015:
            return []
        ocr = _get_ocr()
        # Dividir franjas anchas en 2 mitades solapadas con margen blanco vertical para que
        # RapidOCR (DBNet) detecte texto pequeño en los bordes izquierdo y derecho.
        chunks: list[tuple[int, int]] = []
        if sx1 - sx0 > 1200:
            mid = (sx0 + sx1) // 2
            chunks = [(sx0, min(sx1, mid + 140)), (max(sx0, mid - 140), sx1)]
        else:
            chunks = [(sx0, sx1)]

        detected: list[tuple[float, float, str]] = []  # (xm, ym, txt)
        pad_y = 30
        for cx0, cx1 in chunks:
            sub_img = img.crop((cx0, band_y0, cx1, band_y1))
            padded = Image.new("L", (sub_img.width, sub_img.height + 2 * pad_y), 255)
            padded.paste(sub_img, (0, pad_y))
            res, _ = ocr(np.asarray(padded.convert("RGB")), use_cls=False)
            for box, text, score in res or []:
                if float(score) < min_score or not text:
                    continue
                txt = str(text).strip()
                if not _MUSICAL_EXPR_RE.search(txt):
                    continue
                xs = [float(pt[0]) + cx0 for pt in box]
                ys = [float(pt[1]) - pad_y + band_y0 for pt in box]
                xm = sum(xs) / len(xs)
                ym = sum(ys) / len(ys)
                # Deduplicar detecciones en la zona de solape
                if any(abs(xm - ox) < ls * 2.5 and abs(ym - oy) < ls * 1.5 for ox, oy, _ in detected):
                    continue
                detected.append((xm, ym, txt))

        by_m_ocr: dict[int, list[tuple[float, float, str]]] = {}
        for xm, ym, txt in detected:
            m_idx = n_measures - 1
            for idx in range(n_measures):
                if xm < bounds[idx + 1]:
                    m_idx = idx
                    break
            by_m_ocr.setdefault(m_idx, []).append((xm, ym, txt))

        for m_idx, items in by_m_ocr.items():
            # Agrupar por columna horizontal (p. ej. "3rd time" + "molto rit." a la izquierda
            # y "3rd time" + "Fine" a la derecha dentro del mismo compás)
            items.sort(key=lambda t: t[0])
            col_groups: list[list[tuple[float, float, str]]] = []
            for item in items:
                if col_groups and abs(item[0] - col_groups[-1][-1][0]) < ls * 5.0:
                    col_groups[-1].append(item)
                else:
                    col_groups.append([item])
            cell_w = max(1.0, float(bounds[m_idx + 1] - bounds[m_idx]))
            for grp in col_groups:
                grp.sort(key=lambda t: (t[1], t[0]))
                phrase = " ".join(t[2] for t in grp).strip()
                xr = max(0.0, min(1.0, (grp[0][0] - bounds[m_idx]) / cell_w))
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
            # Calcular el offset real dentro del compás a partir de ann.x_rel (p. ej. "3rd time molto rit."
            # en el tiempo 1 y "3rd time Fine" en el tiempo 2 sobre el calderón)
            notes_in_m = list(m.notesAndRests)
            ins_offset = 0.0
            if notes_in_m and ann.x_rel > 0.35:
                idx_n = min(len(notes_in_m) - 1, max(0, round(ann.x_rel * len(notes_in_m) - 0.5)))
                ins_offset = float(notes_in_m[idx_n].offset)
            te = expressions.TextExpression(ann.text)
            te.placement = "above"
            te.style.fontStyle = "italic"
            m.insert(ins_offset, te)
            # Si menciona "più mosso" o "a tempo", añadir también marca metronómica opcional
            low = ann.text.lower()
            if "più mosso" in low or "piu mosso" in low:
                mm = tempo.MetronomeMark(text=None, number=72.0)
                mm.placement = "above"
                m.insert(ins_offset, mm)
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
