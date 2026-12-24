"""OCR de letra coral compás a compás y alineación monótona de sílabas a notas."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from music21 import chord, note, stream
from PIL import Image

from osap_omr.layout import StaffCrop

# Expresiones musicales/dinámicas frecuentes que NO son letra coral
_NON_LYRIC_TOKENS = frozenset(
    {
        "p",
        "pp",
        "ppp",
        "mp",
        "mf",
        "f",
        "ff",
        "fff",
        "sf",
        "sfz",
        "fp",
        "rfz",
        "cresc",
        "cresc.",
        "dim",
        "dim.",
        "decresc",
        "decresc.",
        "rit",
        "rit.",
        "rall",
        "rall.",
        "accel",
        "accel.",
        "fine",
        "d.c.",
        "d.s.",
        "ped",
        "ped.",
        "unis",
        "unis.",
        "div",
        "div.",
        "tutti",
        "solo",
        "cor",
        "veus",
        "s.",
        "a.",
        "t.",
        "b.",
        "sop.",
        "alt.",
        "ten.",
        "bas.",
        "dolce",
        "dolcesa",
        "espress.",
        "espressivo",
        "legato",
        "staccato",
        "marcato",
        "tempo",
        "sotto",
        "voce",
        "canto",
        "molto",
        "poco",
        "piu",
        "più",
        "meno",
        "fl.",
        "flauta",
        "pno.",
        "piano",
    }
)

_OCR_LOCAL = None


def _get_ocr_local() -> Any:
    global _OCR_LOCAL
    if _OCR_LOCAL is None:
        import threading

        _OCR_LOCAL = threading.local()
    return _OCR_LOCAL


@dataclass
class LyricToken:
    text: str
    x_rel: float  # posición horizontal normalizada [0.0, 1.0] dentro del compás o pentagrama
    syllabic: str = "single"  # "single" | "begin" | "middle" | "end"
    verse: int = 1


def _get_ocr() -> Any:
    """Instancia RapidOCR thread-local con det_limit_type='max' (evita reescalar franjas 3x)."""
    local = _get_ocr_local()
    inst = getattr(local, "ocr", None)
    if inst is None:
        import os

        from rapidocr_onnxruntime import RapidOCR

        cores = os.cpu_count() or 2
        threads = 2 if cores >= 4 else 1
        try:
            inst = RapidOCR(
                det_limit_type="max",
                det_limit_side_len=2048,
                intra_op_num_threads=threads,
            )
        except (KeyError, TypeError, ValueError):
            # Algunas versiones de rapidocr_onnxruntime (Linux) fallan con KeyError('model_path')
            # al pasar kwargs de Det sin ruta explícita de modelo.
            try:
                inst = RapidOCR(intra_op_num_threads=threads)
            except (KeyError, TypeError, ValueError):
                inst = RapidOCR()
            for op in getattr(getattr(inst, "text_detector", None), "preprocess_op", []) or []:
                if hasattr(op, "limit_side_len"):
                    op.limit_type = "max"
                    op.limit_side_len = 2048
        local.ocr = inst
    return inst


def _is_non_lyric(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    # Números sueltos (números de compás o página) o solo puntuación
    if re.fullmatch(r"[\d\W_]+", cleaned):
        return True
    # Caracteres aislados de ruido OCR que no son vocales/palabras reales
    if len(cleaned) == 1 and cleaned.lower() not in {"a", "e", "i", "o", "u", "y"}:
        return True
    low = cleaned.lower().strip("()[]*")
    return low in _NON_LYRIC_TOKENS


def _split_box_into_syllables(text: str, x0: float, x1: float, band_width: float) -> list[LyricToken]:
    """Divide una caja de texto OCR en sílabas con su posición horizontal estimada."""
    raw = text.strip()
    if not raw or band_width <= 0:
        return []

    # Normalizar guiones rodeados de espacios ("Vos - tre" -> "Vos-tre") y comas pegadas ("fum,fum").
    # IMPORTANTE: el guion bajo '_' representa sinalefa musical (ej. "u-na_es-ta-bli-a" -> "na‿es" es UNA sola sílaba).
    normalized = re.sub(r"\s*[-–—]\s*", "-", raw)
    normalized = re.sub(r",(?=\S)", ", ", normalized)
    normalized = re.sub(r"\s*_\s*", "\u203f", normalized)
    normalized = re.sub(r"[|~]+", "", normalized).strip()
    if not normalized:
        return []

    total_chars = max(len(normalized), 1)
    box_w = max(x1 - x0, 1.0)
    tokens: list[LyricToken] = []

    cursor = 0
    for word in normalized.split():
        idx = normalized.find(word, cursor)
        if idx < 0:
            idx = cursor
        cursor = idx + len(word)

        if _is_non_lyric(word.strip("-")):
            continue

        leading_dash = word.startswith("-")
        trailing_dash = word.endswith("-")
        parts = [p for p in word.split("-") if p]
        if not parts:
            continue

        sub_cursor = 0
        for p_idx, part in enumerate(parts):
            if _is_non_lyric(part):
                continue
            p_pos = word.find(part, sub_cursor)
            if p_pos < 0:
                p_pos = sub_cursor
            sub_cursor = p_pos + len(part)

            char_mid = idx + p_pos + len(part) / 2.0
            x_px = x0 + (char_mid / total_chars) * box_w
            x_rel = max(0.0, min(1.0, x_px / band_width))

            if len(parts) == 1:
                if leading_dash and trailing_dash:
                    syl = "middle"
                elif leading_dash:
                    syl = "end"
                elif trailing_dash:
                    syl = "begin"
                else:
                    syl = "single"
            elif p_idx == 0:
                syl = "middle" if leading_dash else "begin"
            elif p_idx == len(parts) - 1:
                syl = "middle" if trailing_dash else "end"
            else:
                syl = "middle"

            tokens.append(LyricToken(text=part, x_rel=x_rel, syllabic=syl))

    return tokens


_VOWEL_CHARS = frozenset("aeiouáéíóúàèìòùâêîôûäëïöüAEIOUÁÉÍÓÚÀÈÌÒÙÂÊÎÔÛÄËÏÖÜ")


def _detect_printed_elision_arc_x(
    strip_arr: np.ndarray,
    x0: int,
    x1: int,
    yc: float,
    next_verse_yc: float | None = None,
) -> float | None:
    """Detecta un arco de elisión `‿` aislado justo debajo de la línea base de una sílaba.

    Solo devuelve la posición X absoluta del centro del arco si existe una componente oscura
    horizontal cóncava (`10..34 px` × `2..9 px`) completamente separada por filas blancas tanto
    de las letras superiores (evitando descendentes g/j/p/q/y) como de la estrofa inferior.
    """
    sh, sw = strip_arr.shape[:2]
    ax0 = max(0, x0 - 4)
    ax1 = min(sw, x1 + 4)
    if ax1 - ax0 < 12:
        return None
    y_start = max(0, int(yc + 10))
    y_end = min(sh, int(yc + 28))
    if next_verse_yc is not None:
        y_end = min(y_end, int(next_verse_yc - 15))
    if y_end - y_start < 5:
        return None

    patch = strip_arr[y_start:y_end, ax0:ax1] < 175
    row_has = patch.any(axis=1)
    # Buscar una banda de filas consecutivas con tinta rodeada por filas blancas arriba y abajo
    runs: list[tuple[int, int]] = []
    r0: int | None = None
    for ry, has in enumerate(row_has):
        if has and r0 is None:
            r0 = ry
        elif not has and r0 is not None:
            runs.append((r0, ry))
            r0 = None
    if r0 is not None:
        runs.append((r0, len(row_has)))

    for r_start, r_stop in runs:
        # Debe tener al menos 1 fila blanca encima (separa de la letra/descendente)
        if r_start == 0:
            continue
        rh = r_stop - r_start
        if not (2 <= rh <= 9):
            continue
        sub = patch[r_start:r_stop, :]
        col_has = sub.any(axis=0)
        # Agrupar columnas conexas dentro de esta banda aislada
        c_runs: list[tuple[int, int]] = []
        c0: int | None = None
        for cx, has in enumerate(col_has):
            if has and c0 is None:
                c0 = cx
            elif not has and c0 is not None:
                c_runs.append((c0, cx))
                c0 = None
        if c0 is not None:
            c_runs.append((c0, len(col_has)))
        for c_start, c_stop in c_runs:
            cw = c_stop - c_start
            if not (10 <= cw <= 34) or cw < rh * 1.8:
                continue
            blob = sub[:, c_start:c_stop]
            # Comprobar forma de arco `‿`: la fila superior tiene menos densidad central o dos puntas,
            # o el ancho se estrecha hacia abajo (no un bloque sólido rectangular)
            top_row = blob[0, :]
            bot_row = blob[-1, :]
            top_w = int(top_row.sum())
            bot_w = int(bot_row.sum())
            mid_top_clear = not bool(top_row[cw // 3 : max(cw // 3 + 1, (2 * cw) // 3)].all())
            if mid_top_clear or bot_w <= top_w + 2:
                return float(ax0 + (c_start + c_stop) / 2.0)
    return None


def _split_token_by_elision_arc(
    tok: LyricToken,
    strip_arr: np.ndarray,
    x0_abs: float,
    x1_abs: float,
    yc: float,
    next_verse_yc: float | None = None,
) -> bool:
    """Si una palabra pegada por OCR (ej. `'tao'`) tiene un arco `‿` impreso debajo, inserta `'_'`."""
    txt = tok.text
    if len(txt) < 3 or "_" in txt or "‿" in txt:
        return False
    # Encontrar transiciones vocal -> vocal candidatas dentro del texto
    vowel_splits = [
        i for i in range(1, len(txt)) if txt[i - 1] in _VOWEL_CHARS and txt[i] in _VOWEL_CHARS
    ]
    if not vowel_splits:
        return False
    arc_x = _detect_printed_elision_arc_x(
        strip_arr, int(x0_abs), int(x1_abs), yc, next_verse_yc=next_verse_yc
    )
    if arc_x is None:
        return False
    span = max(1.0, x1_abs - x0_abs)
    arc_rel = max(0.0, min(1.0, (arc_x - x0_abs) / span))
    best_split = min(vowel_splits, key=lambda idx: abs((idx / len(txt)) - arc_rel))
    tok.text = f"{txt[:best_split]}_{txt[best_split:]}"
    return True


def _assign_verses_by_y(
    boxes: list[tuple[int, float, float, float, float, str]],
    line_gap: float,
) -> list[tuple[int, int, float, float, float, float, str]]:
    """Agrupa cajas `(m_idx, bx0, bx1, cell_w, y_center, text)` en estrofas consistentes (1, 2, ...)."""
    if not boxes:
        return []
    ys = sorted(b[4] for b in boxes)
    # Encontrar centros de línea (clusters en Y)
    clusters: list[list[float]] = []
    for y in ys:
        if not clusters or (y - clusters[-1][0]) > line_gap:
            clusters.append([y])
        else:
            clusters[-1].append(y)
    # Soportar hasta 4 estrofas/líneas (p. ej. 2 estrofas bilingües catalán+inglés)
    line_centers = [sum(c) / len(c) for c in clusters[:4]]

    assigned: list[tuple[int, int, float, float, float, float, str]] = []
    for m_idx, bx0, bx1, cell_w, yc, text in boxes:
        verse = min(range(len(line_centers)), key=lambda i: abs(yc - line_centers[i])) + 1
        # Ignorar si está muy lejos del centro de su estrofa (> line_gap)
        if abs(yc - line_centers[verse - 1]) > line_gap * 1.1:
            continue
        assigned.append((m_idx, verse, bx0, bx1, cell_w, yc, text))
    return assigned


def _fit_bounds_to_measures(bounds: list[int], expected_measures: int | None) -> list[int]:
    """Si hay más segmentos detectados que compases reales, fusiona los segmentos más estrechos."""
    fitted = list(bounds)
    if expected_measures is None or expected_measures <= 0:
        return fitted
    while len(fitted) - 1 > expected_measures and len(fitted) > 2:
        # Eliminar la barra interior que produce el segmento más estrecho
        widths = [fitted[i + 1] - fitted[i] for i in range(len(fitted) - 1)]
        min_idx = min(range(len(widths)), key=lambda i: widths[i])
        # Si es el primer segmento, quitar fitted[1]; si es el último, quitar fitted[-2]; si no, su borde interno
        if min_idx == 0:
            fitted.pop(1)
        elif min_idx == len(widths) - 1:
            fitted.pop(-2)
        else:
            # Fusionar con el vecino más estrecho
            if widths[min_idx - 1] <= widths[min_idx + 1]:
                fitted.pop(min_idx)
            else:
                fitted.pop(min_idx + 1)
    return fitted


def extract_lyrics_by_measure(
    crop: StaffCrop,
    *,
    expected_measures: int | None = None,
    min_score: float = 0.55,
    page_img_cache: dict[str, Image.Image] | None = None,
    pdf_words: list[tuple[float, float, float, float, str]] | None = None,
) -> dict[int, list[LyricToken]]:
    """Extrae sílabas compás a compás desde capa de texto PDF (si existe) o RapidOCR."""
    if crop.page_image_path is None or not crop.page_image_path.is_file() or len(crop.measure_bounds_x) < 2:
        return {}

    bounds = _fit_bounds_to_measures(crop.measure_bounds_x, expected_measures)
    n_measures = len(bounds) - 1
    raw_boxes: list[tuple[int, float, float, float, float, str]] = []

    # Camino rápido sin pérdida para PDFs digitales/vectoriales (MuseScore/Sibelius/Finale):
    # 0 errores OCR y <5ms por pentagrama.
    if pdf_words:
        strip_x0_f = float(bounds[0] + 2)
        strip_x1_f = float(bounds[-1] - 2)
        for wx0, wy0, wx1, wy1, word in pdf_words:
            yc = (wy0 + wy1) / 2.0
            if yc < crop.lyric_y0 or yc > crop.lyric_y1:
                continue
            x_mid = (wx0 + wx1) / 2.0
            if x_mid < strip_x0_f or x_mid > strip_x1_f:
                continue
            w_tok = word.strip()
            if not w_tok or _is_non_lyric(w_tok):
                continue
            m_idx = n_measures - 1
            for idx in range(n_measures):
                if x_mid < bounds[idx + 1]:
                    m_idx = idx
                    break
            m_x0 = float(bounds[m_idx])
            m_x1 = float(bounds[m_idx + 1])
            cell_w = max(1.0, m_x1 - m_x0)
            bx0 = max(0.0, wx0 - m_x0)
            bx1 = min(cell_w, wx1 - m_x0)
            raw_boxes.append((m_idx, bx0, bx1, cell_w, yc - crop.lyric_y0, w_tok))
        if raw_boxes:
            line_gap = max(14.0, crop.line_spacing * 1.15)
            assigned = _assign_verses_by_y(raw_boxes, line_gap)
            by_measure: dict[int, list[LyricToken]] = {}
            for m_idx, verse, bx0, bx1, cell_w, _yc, text in assigned:
                for tok in _split_box_into_syllables(text, bx0, bx1, cell_w):
                    tok.verse = verse
                    by_measure.setdefault(m_idx, []).append(tok)
            for tokens in by_measure.values():
                tokens.sort(key=lambda t: (t.verse, t.x_rel))
            return by_measure

    cache_key = str(crop.page_image_path)
    if page_img_cache is not None and cache_key in page_img_cache:
        img = page_img_cache[cache_key]
    else:
        img = Image.open(crop.page_image_path).convert("L")
        if page_img_cache is not None:
            page_img_cache[cache_key] = img
    w, h = img.size
    y0 = max(0, min(h, crop.lyric_y0))
    y1 = max(0, min(h, crop.lyric_y1))
    if (y1 - y0) < 16:
        return {}

    ocr = _get_ocr()
    pad = 16

    # En franjas muy anchas (>1100 px, relación >5:1), dividir exactamente por la barra de compás
    # central para evitar que DBNet (RapidOCR) pierda el texto al reescalar la franja completa.
    strip_x0 = max(0, bounds[0] + 2)
    strip_x1 = min(w, bounds[-1] - 2)
    if (strip_x1 - strip_x0) < 20:
        return {}

    chunks: list[tuple[int, int]]
    if (strip_x1 - strip_x0) > 1100 and n_measures >= 2:
        mid_x = max(strip_x0 + 20, min(strip_x1 - 20, int(bounds[n_measures // 2])))
        chunks = [(strip_x0, mid_x), (mid_x, strip_x1)]
    else:
        chunks = [(strip_x0, strip_x1)]

    for cx0, cx1 in chunks:
        if (cx1 - cx0) < 20:
            continue
        strip_gray = img.crop((cx0, y0, cx1, y1))
        if float((np.asarray(strip_gray) < 185).mean()) < 0.0015:
            continue

        strip_rgb = strip_gray.convert("RGB")
        scale = 1.6 if strip_rgb.height < 140 else 1.0
        if scale != 1.0:
            strip_up = strip_rgb.resize(
                (max(1, round(strip_rgb.width * scale)), max(1, round(strip_rgb.height * scale))),
                Image.Resampling.LANCZOS,
            )
        else:
            strip_up = strip_rgb
        canvas = Image.new("RGB", (strip_up.width + 2 * pad, strip_up.height + 2 * pad), (255, 255, 255))
        canvas.paste(strip_up, (pad, pad))

        result, _ = ocr(np.asarray(canvas), use_cls=False)
        if not result:
            continue

        for box, text, score in result:
            if float(score) < min_score or not text or _is_non_lyric(str(text)):
                continue
            xs = [(float(pt[0]) - pad) / scale + cx0 for pt in box]
            ys = [(float(pt[1]) - pad) / scale for pt in box]
            abs_x0 = max(float(cx0), min(xs))
            abs_x1 = min(float(cx1), max(xs))
            yc = sum(ys) / len(ys)

            # Preservar guiones impresos con espacios alrededor ("cla - rors" -> "cla-rors") antes de
            # repartir palabras por barra de compás, para no perder ningún <syllabic> del original.
            raw_text = re.sub(r"\s*[-–—]\s*", "-", str(text).strip())
            box_span = max(1.0, abs_x1 - abs_x0)
            total_len = max(1, len(raw_text))
            for m_word in re.finditer(r"\S+", raw_text):
                w_tok = m_word.group(0)
                if _is_non_lyric(w_tok):
                    continue
                wx0 = abs_x0 + (m_word.start() / total_len) * box_span
                wx1 = abs_x0 + (m_word.end() / total_len) * box_span
                # Si una palabra con guiones ("cla-rors", "es-guard") cruza o queda dentro de un compás,
                # dividirla por sus sílabas manteniendo su syllabic exacto (begin/middle/end)
                if "-" in w_tok:
                    sub_toks = _split_box_into_syllables(w_tok, wx0, wx1, float(w))
                    for st in sub_toks:
                        st_x = st.x_rel * float(w)
                        m_idx = n_measures - 1
                        for idx in range(n_measures):
                            if st_x < bounds[idx + 1]:
                                m_idx = idx
                                break
                        m_x0 = float(bounds[m_idx])
                        m_x1 = float(bounds[m_idx + 1])
                        cell_w = max(1.0, m_x1 - m_x0)
                        # Codificar el guion real en el texto para que _split_box_into_syllables lo conserve
                        tagged = st.text
                        if st.syllabic == "begin":
                            tagged = f"{st.text}-"
                        elif st.syllabic == "middle":
                            tagged = f"-{st.text}-"
                        elif st.syllabic == "end":
                            tagged = f"-{st.text}"
                        half_w = max(2.0, (wx1 - wx0) / max(2, len(sub_toks) * 2))
                        bx0 = max(0.0, (st_x - half_w) - m_x0)
                        bx1 = min(cell_w, (st_x + half_w) - m_x0)
                        raw_boxes.append((m_idx, bx0, bx1, cell_w, yc, tagged))
                    continue
                x_mid = (wx0 + wx1) / 2.0
                m_idx = n_measures - 1
                for idx in range(n_measures):
                    if x_mid < bounds[idx + 1]:
                        m_idx = idx
                        break
                m_x0 = float(bounds[m_idx])
                m_x1 = float(bounds[m_idx + 1])
                cell_w = max(1.0, m_x1 - m_x0)
                bx0 = max(0.0, wx0 - m_x0)
                bx1 = min(cell_w, wx1 - m_x0)
                raw_boxes.append((m_idx, bx0, bx1, cell_w, yc, w_tok))

    if not raw_boxes:
        return {}

    line_gap = max(14.0, crop.line_spacing * 1.15)
    assigned = _assign_verses_by_y(raw_boxes, line_gap)

    # Pasada quirúrgica por compás para sílabas cortas aisladas (ej. «rè» en compás 6) que DBNet
    # puede omitir al escanear una franja ancha de varios compases.
    present_verses_by_m: dict[int, set[int]] = {}
    all_verses: set[int] = set()
    for m_idx, verse, _bx0, _bx1, _cw, _yc, _txt in assigned:
        present_verses_by_m.setdefault(m_idx, set()).add(verse)
        all_verses.add(verse)

    for m_idx in range(n_measures):
        m_verses = present_verses_by_m.get(m_idx, set())
        if len(m_verses) >= len(all_verses) and m_verses:
            continue
        mx0 = max(0, int(bounds[m_idx]) + 2)
        mx1 = min(w, int(bounds[m_idx + 1]) - 2)
        if mx1 - mx0 < 20:
            continue
        m_crop = img.crop((mx0, y0, mx1, y1))
        if float((np.asarray(m_crop) < 185).mean()) < 0.002:
            continue
        m_res, _ = ocr(np.asarray(m_crop))
        # Si sigue faltando algún verso (p. ej. sílaba corta de 2 letras como "rè" en c.6),
        # reescalar 2.5x con margen blanco para que DBNet no la omita.
        eff_scale = 1.0
        eff_pad = 0
        eff_min_score = min_score
        if not m_res or len(m_res) < len(all_verses):
            up_crop = m_crop.resize(
                (max(1, round(m_crop.width * 2.5)), max(1, round(m_crop.height * 2.5))),
                Image.Resampling.LANCZOS,
            )
            padded_crop = Image.new("L", (up_crop.width + 80, up_crop.height + 80), 255)
            padded_crop.paste(up_crop, (40, 40))
            m_res_up, _ = ocr(np.asarray(padded_crop))
            if m_res_up and (not m_res or len(m_res_up) > len(m_res)):
                m_res = m_res_up
                eff_scale = 2.5
                eff_pad = 40
                eff_min_score = min(min_score, 0.45)
        if not m_res:
            continue
        cell_w = max(1.0, float(bounds[m_idx + 1] - bounds[m_idx]))
        added = False
        for box, text, score in m_res:
            if float(score) < eff_min_score or not text or _is_non_lyric(str(text)):
                continue
            xs = [(float(pt[0]) - eff_pad) / eff_scale + (mx0 - bounds[m_idx]) for pt in box]
            ys = [(float(pt[1]) - eff_pad) / eff_scale for pt in box]
            yc = sum(ys) / len(ys)
            bx0 = max(0.0, min(xs))
            bx1 = min(cell_w, max(xs))
            w_tok = str(text).strip()
            if not w_tok:
                continue
            # Evitar duplicar una caja que ya existía en este compás a la misma altura Y
            if any(
                em == m_idx and abs(eyc - yc) < line_gap * 0.55 and abs(ebx0 - bx0) < 25.0
                for em, ebx0, _ebx1, _ecw, eyc, _etxt in raw_boxes
            ):
                continue
            raw_boxes.append((m_idx, bx0, bx1, cell_w, yc, w_tok))
            added = True
        if added:
            assigned = _assign_verses_by_y(raw_boxes, line_gap)

    by_measure = {}
    tok_geom: dict[int, tuple[float, float, float]] = {}  # id(tok) -> (yc, abs_x0, abs_x1)
    for m_idx, verse, bx0, bx1, cell_w, yc, text in assigned:
        m_x0 = float(bounds[m_idx])
        sub_toks = _split_box_into_syllables(text, bx0, bx1, cell_w)
        n_sub = max(1, len(sub_toks))
        span_box = max(1.0, bx1 - bx0)
        for s_i, tok in enumerate(sub_toks):
            tok.verse = verse
            if n_sub == 1:
                tx0, tx1 = m_x0 + bx0, m_x0 + bx1
            else:
                tx0 = m_x0 + bx0 + (s_i / n_sub) * span_box
                tx1 = m_x0 + bx0 + ((s_i + 1) / n_sub) * span_box
            tok_geom[id(tok)] = (yc, tx0, tx1)
            by_measure.setdefault(m_idx, []).append(tok)

    for tokens in by_measure.values():
        tokens.sort(key=lambda t: (t.verse, t.x_rel))

    # Coherencia óptica con el PDF original:
    # 0) Si una sílaba pegada por OCR (ej. 'tao' de 'tâ‿o') tiene un arco de elisión `‿` impreso
    #    justo debajo de su línea base, restaurar la elisión ('ta_o').
    # 1) Coherencia de guiones entre compases adyacentes cuando uno ya fue leído por OCR.
    # 2) Detección óptica de guion impreso real en la banda vertical EXACTA de cada verso
    #    (nunca invadiendo la estrofa inferior).
    strip_arr = np.asarray(img.crop((0, y0, w, y1)))
    sh = strip_arr.shape[0]
    verses_present = sorted({t.verse for toks in by_measure.values() for t in toks})
    verse_y_avg: dict[int, float] = {}
    for v_num in verses_present:
        v_ys = [
            tok_geom[id(t)][0]
            for toks in by_measure.values()
            for t in toks
            if t.verse == v_num and id(t) in tok_geom
        ]
        if v_ys:
            verse_y_avg[v_num] = sum(v_ys) / len(v_ys)

    for v_idx, v_num in enumerate(verses_present):
        next_v_yc = (
            verse_y_avg.get(verses_present[v_idx + 1]) if v_idx + 1 < len(verses_present) else None
        )
        seq: list[tuple[int, LyricToken, float]] = []
        for m_idx in sorted(by_measure):
            m_x0 = float(bounds[m_idx])
            m_w = max(1.0, float(bounds[m_idx + 1] - bounds[m_idx]))
            for tok in by_measure[m_idx]:
                if tok.verse == v_num:
                    geom = tok_geom.get(id(tok))
                    if geom is not None:
                        _split_token_by_elision_arc(
                            tok, strip_arr, geom[1], geom[2], geom[0], next_verse_yc=next_v_yc
                        )
                    seq.append((m_idx, tok, m_x0 + tok.x_rel * m_w))
        for i in range(len(seq) - 1):
            _m1, t1, x1_abs = seq[i]
            _m2, t2, x2_abs = seq[i + 1]
            # Caso 1: guion ya leído en t2 pero faltaba en t1 (solo entre compases adyacentes)
            if t2.syllabic in ("middle", "end") and t1.syllabic == "single" and _m2 > _m1:
                t1.syllabic = "begin"
                continue
            if t1.syllabic in ("begin", "middle") and t2.syllabic == "single" and _m2 > _m1:
                t2.syllabic = "end"
                continue
            # Caso 2: comprobar si hay un guion impreso real en el hueco entre t1 y t2 en su línea exacta
            if t1.syllabic in ("single", "end") and t2.syllabic in ("single", "begin"):
                if t1.text.endswith((".", ",", ";", ":", "!", "?")):
                    continue
                g1 = tok_geom.get(id(t1))
                g2 = tok_geom.get(id(t2))
                if g1 is not None and g2 is not None:
                    yc_mid = (g1[0] + g2[0]) / 2.0
                    gx0 = int(g1[2] + 4)
                    gx1 = int(g2[1] - 4)
                else:
                    yc_mid = verse_y_avg.get(v_num, sh * 0.5)
                    gx0 = int(x1_abs + max(14.0, len(t1.text) * 6.5))
                    gx1 = int(x2_abs - max(14.0, len(t2.text) * 6.5))
                if gx1 > gx0 + 6 and (gx1 - gx0) < 220:
                    band_y0 = max(0, int(yc_mid - 11))
                    band_y1 = min(sh, int(yc_mid + 11))
                    if next_v_yc is not None:
                        band_y1 = min(band_y1, int(next_v_yc - 16))
                    if band_y1 > band_y0 + 4:
                        patch = strip_arr[band_y0:band_y1, max(0, gx0) : min(w, gx1)] < 175
                        ink_px = int(patch.sum())
                        col_w = int(patch.any(axis=0).sum())
                        row_h = int(patch.any(axis=1).sum())
                        if (
                            6 <= ink_px <= 90
                            and 5 <= col_w <= 24
                            and 1 <= row_h <= 7
                            and col_w >= row_h * 1.8
                        ):
                            t1.syllabic = "middle" if t1.syllabic == "end" else "begin"
                            t2.syllabic = "middle" if t2.syllabic == "begin" else "end"

    return by_measure


def extract_pdf_page_words(
    pdf_path: Any,
    page_number: int,
    *,
    dpi: int = 300,
) -> list[tuple[float, float, float, float, str]]:
    """Extrae palabras vectoriales de texto (excluyendo fuentes musicales) en coordenadas de píxel a `dpi`."""
    try:
        import pymupdf

        doc = pymupdf.open(str(pdf_path))
        try:
            if page_number < 1 or page_number > len(doc):
                return []
            page = doc[page_number - 1]
            scale = dpi / 72.0

            # Identificar fuentes musicales (p. ej. Finale/Maestro/Petrucci) que codifican
            # claves/notas como '&', '˙', 'œ', 'π', 'V', '?' para excluirlas de las letras.
            raw_dict = page.get_text("dict")
            font_samples: dict[str, list[str]] = {}
            for blk in raw_dict.get("blocks", []):
                for ln in blk.get("lines", []):
                    for sp in ln.get("spans", []):
                        txt = str(sp.get("text") or "").strip()
                        if txt:
                            font_samples.setdefault(str(sp.get("font") or ""), []).append(txt)

            music_fonts: set[str] = set()
            music_glyphs = set("&?˙œπŒ‰ÂÊËÎÏÔÖÙÛÜ")

            def _has_smufl(s: str) -> bool:
                return any(0xE000 <= ord(ch) <= 0xF8FF for ch in s)

            for fname, toks in font_samples.items():
                low = fname.lower()
                if any(
                    k in low
                    for k in ("maestro", "petrucci", "opus", "bravura", "leland", "petaluma", "sonata", "engraver", "music")
                ):
                    music_fonts.add(fname)
                    continue
                if len(toks) >= 4 and sum(1 for t in toks if _has_smufl(t)) / len(toks) >= 0.40:
                    music_fonts.add(fname)
                    continue
                if len(toks) >= 8:
                    non_word = sum(
                        1
                        for t in toks
                        if any(ch in music_glyphs for ch in t) or not re.search(r"[A-Za-zÀ-ÿ]{2,}", t)
                    )
                    if non_word / len(toks) >= 0.70:
                        music_fonts.add(fname)

            out: list[tuple[float, float, float, float, str]] = []
            for blk in raw_dict.get("blocks", []):
                for ln in blk.get("lines", []):
                    for sp in ln.get("spans", []):
                        if str(sp.get("font") or "") in music_fonts:
                            continue
                        txt = str(sp.get("text") or "").strip()
                        if not txt or _has_smufl(txt):
                            continue
                        x0, y0, x1, y1 = sp["bbox"]
                        span_w = max(1.0, float(x1) - float(x0))
                        total_len = max(1, len(txt))
                        for m_w in re.finditer(r"\S+", txt):
                            wx0 = float(x0) + (m_w.start() / total_len) * span_w
                            wx1 = float(x0) + (m_w.end() / total_len) * span_w
                            out.append((wx0 * scale, float(y0) * scale, wx1 * scale, float(y1) * scale, m_w.group(0)))
            return out
        finally:
            doc.close()
    except Exception:  # noqa: BLE001
        return []


def extract_lyrics_batch(
    items: list[tuple[StaffCrop, int | None, list[tuple[float, float, float, float, str]] | None]],
    *,
    min_score: float = 0.55,
    max_workers: int | None = None,
) -> list[dict[int, list[LyricToken]]]:
    """Extrae letras para múltiples pentagramas vocales en paralelo (ONNX Runtime libera el GIL)."""
    if not items:
        return []
    import os
    from concurrent.futures import ThreadPoolExecutor

    # Pre-cargar imágenes de página una sola vez (evita lecturas PNG repetidas)
    page_cache: dict[str, Image.Image] = {}
    for crop, _exp, _pw in items:
        if crop.page_image_path is not None and crop.page_image_path.is_file():
            key = str(crop.page_image_path)
            if key not in page_cache:
                page_cache[key] = Image.open(crop.page_image_path).convert("L")

    workers = max_workers or max(1, min(3, (os.cpu_count() or 2) // 2))
    if workers <= 1 or len(items) <= 1:
        return [
            extract_lyrics_by_measure(
                crop, expected_measures=exp, min_score=min_score, page_img_cache=page_cache, pdf_words=pw
            )
            for crop, exp, pw in items
        ]

    def _run_one(arg: tuple[StaffCrop, int | None, list[tuple[float, float, float, float, str]] | None]) -> dict[int, list[LyricToken]]:
        crop, exp, pw = arg
        return extract_lyrics_by_measure(
            crop, expected_measures=exp, min_score=min_score, page_img_cache=page_cache, pdf_words=pw
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_one, items))


def _collect_singable_notes(
    measures: list[stream.Measure],
    *,
    left_margin: float = 0.08,
) -> list[tuple[float, note.NotRest]]:
    """Devuelve lista de `(posición_óptica_normalizada, nota)` para notas cantables.

    En grabado musical el ancho horizontal de una figura crece aproximadamente como `dur ** 0.5`.
    """
    entries: list[tuple[float, note.NotRest]] = []
    optical_x = 0.0
    for m in measures:
        for el in m.notesAndRests:
            dur = max(float(el.duration.quarterLength), 0.125)
            width = dur**0.5
            if isinstance(el, (note.Note, chord.Chord)) and (
                el.tie is None or el.tie.type not in ("stop", "continue")
            ):
                entries.append((optical_x + width * 0.25, el))
            optical_x += width
        if len(measures) > 1:
            optical_x += 0.35

    if not entries or optical_x <= 0:
        return []

    span = max(0.1, 0.96 - left_margin)
    return [(left_margin + span * (pos / optical_x), el) for pos, el in entries]


def _monotonic_align(token_xs: list[float], note_xs: list[float]) -> list[int]:
    """Asigna cada token `i` a un índice de nota estrictamente creciente minimizando sum(|x_i - t_{j_i}|)."""
    k = len(token_xs)
    m = len(note_xs)
    if k == 0 or m == 0:
        return []
    if k >= m:
        return list(range(m))

    inf = float("inf")
    dp = [[inf] * m for _ in range(k)]
    parent = [[-1] * m for _ in range(k)]

    for j in range(m - k + 1):
        dp[0][j] = abs(token_xs[0] - note_xs[j])

    for i in range(1, k):
        best_prev_val = inf
        best_prev_j = -1
        for j in range(i, m - k + i + 1):
            if dp[i - 1][j - 1] < best_prev_val:
                best_prev_val = dp[i - 1][j - 1]
                best_prev_j = j - 1
            dp[i][j] = best_prev_val + abs(token_xs[i] - note_xs[j])
            parent[i][j] = best_prev_j

    last_j = min(range(k - 1, m), key=lambda j: dp[k - 1][j])
    assignment = [0] * k
    cur = last_j
    for i in range(k - 1, -1, -1):
        assignment[i] = cur
        cur = parent[i][cur]
    return assignment


_VOWEL_END_RE = re.compile(r"[aeiouàèéíòóúüïy]['’]?$", re.IGNORECASE)
_VOWEL_START_RE = re.compile(r"^[h']?[aeiouàèéíòóúüïy]", re.IGNORECASE)


def _combine_syllabic(first: str, second: str) -> str:
    starts_word = first in ("single", "begin")
    ends_word = second in ("single", "end")
    if starts_word and ends_word:
        return "single"
    if starts_word and not ends_word:
        return "begin"
    if not starts_word and ends_word:
        return "end"
    return "middle"


@dataclass
class LyricIncidence:
    """Incidencia registrada durante la alineación de letra (sin inventar elisiones)."""

    kind: str  # fallback_non_synalepha_merge | fallback_synalepha_merge | spatial_non_synalepha_merge
    uncertainty: str  # high | medium | low
    text: str
    detail: str


@dataclass
class LyricVerseAudit:
    """Métricas de calidad de letra para una voz, compás y verso."""

    measure_number: int
    verse: int
    alignment_mode: str  # "spatial" | "fallback"
    notes_count: int
    recognized_syllables: int
    attached_syllables: int
    elisions_detected: int
    melismas_count: int
    incidences: list[LyricIncidence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "measure": self.measure_number,
            "verse": self.verse,
            "alignment_mode": self.alignment_mode,
            "notes_count": self.notes_count,
            "recognized_syllables": self.recognized_syllables,
            "attached_syllables": self.attached_syllables,
            "elisions_detected": self.elisions_detected,
            "melismas_count": self.melismas_count,
            "incidences": [asdict(inc) for inc in self.incidences],
        }


def build_lyrics_audit_report(
    entries_by_part: dict[tuple[int, str], list[LyricVerseAudit]],
) -> dict[str, Any]:
    """Construye el informe estructurado de calidad de letra por voz, compás y verso."""
    totals = {
        "entries": 0,
        "recognized_syllables": 0,
        "attached_syllables": 0,
        "elisions_detected": 0,
        "melismas_count": 0,
        "spatial_aligned": 0,
        "fallback_aligned": 0,
        "incidences_count": 0,
        "high_uncertainty_count": 0,
    }
    by_part: list[dict[str, Any]] = []
    for (part_index, part_name), items in sorted(entries_by_part.items()):
        if not items:
            continue
        sorted_items = sorted(items, key=lambda x: (x.measure_number, x.verse))
        part_dict = {
            "part_index": part_index,
            "part_name": part_name,
            "measures": [it.to_dict() for it in sorted_items],
        }
        by_part.append(part_dict)
        for it in sorted_items:
            totals["entries"] += 1
            totals["recognized_syllables"] += it.recognized_syllables
            totals["attached_syllables"] += it.attached_syllables
            totals["elisions_detected"] += it.elisions_detected
            totals["melismas_count"] += it.melismas_count
            if it.alignment_mode == "spatial":
                totals["spatial_aligned"] += 1
            else:
                totals["fallback_aligned"] += 1
            totals["incidences_count"] += len(it.incidences)
            totals["high_uncertainty_count"] += sum(
                1 for inc in it.incidences if inc.uncertainty == "high"
            )
    return {"totals": totals, "by_part": by_part}


def _merge_synalepha_tokens(
    tokens: list[LyricToken],
    target_count: int,
    *,
    incidences: list[LyricIncidence] | None = None,
) -> list[LyricToken]:
    """Reduce `len(tokens)` hasta `target_count` fusionando sinalefas (vocal+vocal) y pares más próximos.

    Si tiene que fusionar dos sílabas que NO forman sinalefa vocálica, las une con espacio (nunca
    con `_`, por lo que no se emite `<elision>`) y registra una incidencia de incertidumbre alta.
    """
    if target_count <= 0:
        return []
    merged = list(tokens)
    while len(merged) > target_count and len(merged) >= 2:
        best_idx = 0
        best_cost = float("inf")
        for i in range(len(merged) - 1):
            a = merged[i]
            b = merged[i + 1]
            dx = max(0.0, b.x_rel - a.x_rel)
            is_synalepha = bool(
                _VOWEL_END_RE.search(a.text) and _VOWEL_START_RE.search(b.text)
            )
            # Priorizar fuertemente sinalefas vocal-vocal reales (y entre ellas, las más cercanas en X)
            cost = dx + (0.0 if is_synalepha else 0.5)
            # Evitar fusionar a través de puntuación fuerte (punto/coma) si hay otra alternativa
            if a.text.endswith((".", ",", ";", ":", "!", "?")):
                cost += 0.8
            if cost < best_cost:
                best_cost = cost
                best_idx = i

        a = merged[best_idx]
        b = merged[best_idx + 1]
        is_synalepha = bool(_VOWEL_END_RE.search(a.text) and _VOWEL_START_RE.search(b.text))
        sep = "_" if is_synalepha else " "
        combined_text = f"{a.text}{sep}{b.text}"
        if incidences is not None:
            if is_synalepha:
                incidences.append(
                    LyricIncidence(
                        kind="fallback_synalepha_merge",
                        uncertainty="medium",
                        text=combined_text,
                        detail=(
                            f"Sinalefa inferida por alineación alternativa sin confirmación espacial ({a.text} + {b.text})."
                        ),
                    )
                )
            else:
                incidences.append(
                    LyricIncidence(
                        kind="fallback_non_synalepha_merge",
                        uncertainty="high",
                        text=combined_text,
                        detail=(
                            f"Fusión forzada en alineación alternativa sin sinalefa vocálica ({a.text} + {b.text}); "
                            "conservada con espacio y NO marcada como <elision>."
                        ),
                    )
                )
        merged[best_idx : best_idx + 2] = [
            LyricToken(
                text=combined_text,
                x_rel=(a.x_rel + b.x_rel) / 2.0,
                syllabic=_combine_syllabic(a.syllabic, b.syllabic),
                verse=a.verse,
            )
        ]
    return merged


def _join_token_group(
    group: list[LyricToken],
    *,
    incidences: list[LyricIncidence] | None = None,
) -> LyricToken:
    """Fusiona varias sílabas que caen bajo la misma cabeza de nota del PDF."""
    if len(group) == 1:
        return group[0]
    acc = group[0]
    for nxt in group[1:]:
        is_synalepha = bool(_VOWEL_END_RE.search(acc.text) and _VOWEL_START_RE.search(nxt.text))
        sep = "_" if is_synalepha else " "
        combined_text = f"{acc.text}{sep}{nxt.text}"
        if not is_synalepha and incidences is not None:
            incidences.append(
                LyricIncidence(
                    kind="spatial_non_synalepha_merge",
                    uncertainty="medium",
                    text=combined_text,
                    detail=(
                        f"Sílabas agrupadas bajo la misma nota en el PDF sin sinalefa vocálica "
                        f"({acc.text} + {nxt.text}); conservada con espacio sin <elision>."
                    ),
                )
            )
        acc = LyricToken(
            text=combined_text,
            x_rel=(acc.x_rel + nxt.x_rel) / 2.0,
            syllabic=_combine_syllabic(acc.syllabic, nxt.syllabic),
            verse=acc.verse,
        )
    return acc


def detect_measure_notehead_xs(
    crop: StaffCrop,
    measure_index: int,
    expected_notes: int,
    *,
    expected_measures: int | None = None,
    page_img_cache: dict[str, Image.Image] | None = None,
    first_lyric_x_rel: float | None = None,
) -> list[float] | None:
    """Detecta las posiciones X reales (normalizadas en [0, 1]) de las cabezas de nota en el PDF.

    Elimina las 5 líneas horizontales del pentagrama y localiza los picos verticales de tinta
    correspondientes a las notas reales grabadas por el autor en ese compás.
    """
    if (
        expected_notes <= 0
        or crop.page_image_path is None
        or not crop.page_image_path.is_file()
        or len(crop.measure_bounds_x) < 2
    ):
        return None
    bounds = _fit_bounds_to_measures(crop.measure_bounds_x, expected_measures)
    if measure_index < 0 or measure_index + 1 >= len(bounds):
        return None

    cache_key = str(crop.page_image_path)
    if page_img_cache is not None and cache_key in page_img_cache:
        img = page_img_cache[cache_key]
    else:
        img = Image.open(crop.page_image_path).convert("L")
        if page_img_cache is not None:
            page_img_cache[cache_key] = img

    w, h = img.size
    x0 = max(0, min(w - 1, int(bounds[measure_index])))
    x1 = max(x0 + 1, min(w, int(bounds[measure_index + 1])))
    cell_w = x1 - x0
    if cell_w < 20:
        return None

    ls = max(4.0, float(crop.line_spacing or 10.0))
    # Banda vertical del pentagrama con un pequeño margen arriba y abajo para líneas adicionales
    y_top = crop.page_y_top if crop.page_y_top > 0 else crop.staff_y_top
    y_bot = crop.page_y_bottom if crop.page_y_bottom > y_top else crop.staff_y_bottom
    y0 = max(0, int(y_top - ls * 1.2))
    y1 = min(h, int(y_bot + ls * 1.2))
    if y1 - y0 < 12:
        return None

    arr = np.asarray(img.crop((x0, y0, x1, y1)))
    dark = arr < 175
    # Descartar filas horizontales de líneas del pentagrama (>50 % de tinta en el ancho del compás)
    row_density = dark.mean(axis=1)
    non_staff_rows = row_density < 0.50
    if not np.any(non_staff_rows):
        return None
    clean = dark[non_staff_rows, :]

    # En el primer compás del sistema omitir la zona izquierda de clave/armadura/compás.
    # Si ya conocemos dónde empieza la primera sílaba del compás, el margen izquierdo nunca
    # puede contener notas cantables muy a la izquierda de esa primera sílaba.
    left_skip = 2
    if measure_index == 0:
        left_skip = min(int(cell_w * 0.35), max(4, round(ls * 2.8)))
        if first_lyric_x_rel is not None and first_lyric_x_rel > 0.08:
            lyric_skip = round(max(0.0, first_lyric_x_rel - 0.05) * cell_w)
            left_skip = min(int(cell_w * 0.60), max(left_skip, lyric_skip))
    right_skip = max(left_skip + 4, cell_w - 2)
    if right_skip <= left_skip + 4:
        return None

    col_ink = clean[:, left_skip:right_skip].sum(axis=0).astype(np.float32)
    if float(col_ink.max()) <= 0.0:
        return None

    k = max(3, round(ls * 0.55))
    if k % 2 == 0:
        k += 1
    kernel = np.ones(k, dtype=np.float32) / float(k)
    smooth = np.convolve(col_ink, kernel, mode="same")

    thresh = max(1.0, float(smooth.max()) * 0.24)
    min_dist = max(4, round(ls * 0.95))

    # Detección voraz de picos locales separados al menos `min_dist` px
    candidates: list[tuple[float, int]] = []
    n_cols = len(smooth)
    for i in range(1, n_cols - 1):
        v = float(smooth[i])
        if v >= thresh and v >= float(smooth[i - 1]) and v >= float(smooth[i + 1]):
            candidates.append((v, i))
    candidates.sort(key=lambda t: t[0], reverse=True)

    picked: list[int] = []
    for _val, idx in candidates:
        if all(abs(idx - p) >= min_dist for p in picked):
            picked.append(idx)
            if len(picked) >= expected_notes + 3:
                break

    if len(picked) < expected_notes:
        return None
    if len(picked) > expected_notes:
        # Conservar los `expected_notes` picos más fuertes (ya vienen ordenados por intensidad)
        picked = picked[:expected_notes]
    picked.sort()
    return [round((left_skip + px) / float(cell_w), 4) for px in picked]


def _is_word_boundary_synalepha(prev_tok: LyricToken, curr_tok: LyricToken) -> bool:
    """True si `prev_tok` termina palabra en vocal y `curr_tok` empieza por vocal."""
    return prev_tok.syllabic in ("single", "end") and bool(
        _VOWEL_END_RE.search(prev_tok.text) and _VOWEL_START_RE.search(curr_tok.text)
    )


def _spatial_assign_tokens_to_notes(
    v_tokens: list[LyricToken],
    note_xs: list[float],
) -> dict[int, list[LyricToken]]:
    """Asigna cada sílaba a la cabeza de nota real más próxima en X manteniendo orden monótono.

    Reglas musicales:
    - Permite que una nota reciba 2+ sílabas cuando forman sinalefa vocálica entre palabras
      (p. ej. ``tre`` + ``al``) o cuando hay más sílabas que notas restantes en el compás.
    - Reserva a la derecha las notas necesarias para las sílabas no-sinaléficas restantes
      (evitando que la primera sílaba salte a la última nota y apelotone las siguientes) y
      avanza a la siguiente nota libre cuando la sílaba actual no forma sinalefa con la anterior.
    """
    m = len(note_xs)
    n = len(v_tokens)
    if not v_tokens or m == 0:
        return {}

    # Número mínimo de notas necesarias desde cada índice i (contando sinalefas reales como compartibles)
    min_slots_from = [1] * n
    for i in range(n - 2, -1, -1):
        shareable = _is_word_boundary_synalepha(v_tokens[i], v_tokens[i + 1])
        min_slots_from[i] = min_slots_from[i + 1] + (0 if shareable else 1)

    buckets: dict[int, list[LyricToken]] = {}
    last_j = 0
    for i, tok in enumerate(v_tokens):
        rem_tokens = n - i
        min_j = last_j
        if last_j in buckets and last_j + 1 < m:
            prev_tok = buckets[last_j][-1]
            is_syn = _is_word_boundary_synalepha(prev_tok, tok)
            must_squeeze = rem_tokens > (m - last_j)
            if not is_syn and not must_squeeze:
                min_j = last_j + 1
        # Reservar notas suficientes a la derecha para las sílabas no-sinaléficas que faltan
        max_j = max(min_j, m - min_slots_from[i])
        best_j = min(range(min_j, max_j + 1), key=lambda j: abs(tok.x_rel - note_xs[j]))
        buckets.setdefault(best_j, []).append(tok)
        last_j = best_j
    return buckets


def attach_lyrics_to_measures(
    measures: list[stream.Measure],
    tokens: list[LyricToken],
    *,
    left_margin: float = 0.08,
    real_note_xs: list[float] | None = None,
    audit_out: list[LyricVerseAudit] | None = None,
) -> int:
    """Inyecta los `LyricToken` como `<lyric>` de `music21` en las notas cantables de los compases."""
    if not tokens or not measures:
        return 0
    singable = _collect_singable_notes(measures, left_margin=left_margin)
    if not singable:
        return 0

    use_spatial = real_note_xs is not None and len(real_note_xs) == len(singable)
    note_xs = list(real_note_xs) if use_spatial and real_note_xs is not None else [x for x, _ in singable]
    by_verse: dict[int, list[LyricToken]] = {}
    for tok in tokens:
        by_verse.setdefault(tok.verse, []).append(tok)

    measure_num = int(measures[0].number or 0)
    attached = 0
    for verse, v_tokens in sorted(by_verse.items()):
        v_tokens.sort(key=lambda t: t.x_rel)
        incidences: list[LyricIncidence] = []
        assigned_indices: set[int] = set()
        elisions_detected = 0
        verse_attached = 0
        if use_spatial:
            buckets = _spatial_assign_tokens_to_notes(v_tokens, note_xs)
            for note_idx, group in sorted(buckets.items()):
                merged_tok = _join_token_group(group, incidences=incidences)
                target_note = singable[note_idx][1]
                lyr = note.Lyric(text=merged_tok.text, number=verse, syllabic=merged_tok.syllabic)
                target_note.lyrics.append(lyr)
                assigned_indices.add(note_idx)
                elisions_detected += merged_tok.text.count("_") + merged_tok.text.count("‿")
                verse_attached += 1
        else:
            effective = (
                _merge_synalepha_tokens(v_tokens, len(singable), incidences=incidences)
                if len(v_tokens) > len(singable)
                else v_tokens
            )
            mapping = _monotonic_align([t.x_rel for t in effective], note_xs)
            for tok, note_idx in zip(effective, mapping, strict=False):
                target_note = singable[note_idx][1]
                lyr = note.Lyric(text=tok.text, number=verse, syllabic=tok.syllabic)
                target_note.lyrics.append(lyr)
                assigned_indices.add(note_idx)
                elisions_detected += tok.text.count("_") + tok.text.count("‿")
                verse_attached += 1
        attached += verse_attached
        if audit_out is not None:
            first_idx = min(assigned_indices) if assigned_indices else len(singable)
            melismas = sum(
                1 for idx in range(len(singable)) if idx > first_idx and idx not in assigned_indices
            )
            audit_out.append(
                LyricVerseAudit(
                    measure_number=measure_num,
                    verse=verse,
                    alignment_mode="spatial" if use_spatial else "fallback",
                    notes_count=len(singable),
                    recognized_syllables=len(v_tokens),
                    attached_syllables=verse_attached,
                    elisions_detected=elisions_detected,
                    melismas_count=melismas,
                    incidences=incidences,
                )
            )
    return attached


def attach_lyrics_by_measure(
    measures: list[stream.Measure],
    tokens_by_measure: dict[int, list[LyricToken]],
    *,
    crop: StaffCrop | None = None,
    audit_out: list[LyricVerseAudit] | None = None,
) -> int:
    """Alinea las sílabas de cada compás usando las posiciones X reales del PDF cuando existen."""
    attached = 0
    page_cache: dict[str, Image.Image] = {}
    for m_idx, tokens in sorted(tokens_by_measure.items()):
        if 0 <= m_idx < len(measures) and tokens:
            m = measures[m_idx]
            real_xs: list[float] | None = None
            if crop is not None:
                n_sing = len(_collect_singable_notes([m], left_margin=0.02))
                if n_sing > 0:
                    first_x = min((t.x_rel for t in tokens), default=None)
                    real_xs = detect_measure_notehead_xs(
                        crop,
                        m_idx,
                        n_sing,
                        expected_measures=len(measures),
                        page_img_cache=page_cache,
                        first_lyric_x_rel=first_x,
                    )
            attached += attach_lyrics_to_measures(
                [m], tokens, left_margin=0.02, real_note_xs=real_xs, audit_out=audit_out
            )
    return attached
