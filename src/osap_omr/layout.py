"""Segmentación geométrica de pentagramas (`StaffBand`) y sistemas (`SystemBand`).

A partir de una página limpia a ~300 DPI:
1. Localiza todas las líneas horizontales de pentagrama mediante proyección de tinta.
2. Agrupa conjuntos de 5 líneas equiespaciadas en pentagramas individuales (`StaffBand`).
3. Agrupa pentagramas en sistemas (`SystemBand`) usando la barra vertical del margen
   izquierdo y los saltos de separación vertical.
4. Recorta cada pentagrama individual con margen seguro (sin invadir pentagramas vecinos)
   para que el motor OMR nunca mezcle ni desalinee voces.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class StaffBand:
    index: int  # 0-based dentro de la página
    y_top: int  # primera línea del pentagrama
    y_bottom: int  # quinta línea del pentagrama
    line_spacing: float
    x_left: int
    x_right: int


@dataclass
class SystemBand:
    index: int  # 0-based dentro de la página
    staves: list[StaffBand]

    @property
    def y_top(self) -> int:
        return self.staves[0].y_top

    @property
    def y_bottom(self) -> int:
        return self.staves[-1].y_bottom


@dataclass
class StaffCrop:
    system_index: int
    staff_index: int
    crop_path: Path
    staff_y_top: int
    staff_y_bottom: int
    staff_x_left: int
    staff_x_right: int
    line_spacing: float
    page_image_path: Path | None = None
    page_y_top: int = 0
    page_y_bottom: int = 0
    lyric_y0: int = 0
    lyric_y1: int = 0
    lyric_x0: int = 0
    lyric_x1: int = 0
    measure_bounds_x: list[int] = field(default_factory=list)


def detect_system_measure_bounds(gray: np.ndarray, sys_band: SystemBand) -> list[int]:
    """Detecta los límites horizontales `[x0, x1, ..., xN]` de cada compás real de un sistema.

    Usa las barras de compás que cruzan el espacio blanco entre pentagramas conectados
    (evitando confundir plicas de notas con barras de compás).
    """
    staves = sys_band.staves
    if not staves:
        return []
    x_left = min(s.x_left for s in staves)
    x_right = max(s.x_right for s in staves)
    ls = float(np.median([s.line_spacing for s in staves]))
    ink = (gray < 180).astype(np.uint8)
    inner: list[int] = []

    if len(staves) >= 2:
        # Priorizar el par inferior (teclado MD-MI), donde las barras de compás siempre conectan limpiamente
        pairs = [(staves[-2], staves[-1])] + [(staves[i], staves[i + 1]) for i in range(len(staves) - 2)]
        for u, low in pairs:
            y0, y1 = u.y_bottom + 4, low.y_top - 4
            if y1 <= y0 + 10:
                continue
            strip = ink[y0:y1, x_left : x_right + 1]
            strong = strip.mean(axis=0) >= 0.85
            xs: list[int] = []
            in_r = False
            st0 = 0
            for i, fl in enumerate(strong):
                if fl and not in_r:
                    in_r, st0 = True, i
                elif not fl and in_r:
                    in_r = False
                    if (i - st0) <= 10:
                        xs.append(x_left + (st0 + i - 1) // 2)
            if in_r and (len(strong) - st0) <= 10:
                xs.append(x_left + (st0 + len(strong) - 1) // 2)

            merged: list[int] = []
            for x in xs:
                if not merged or (x - merged[-1]) > ls * 2.5:
                    merged.append(x)
                else:
                    merged[-1] = x
            cand = [x for x in merged if x > x_left + ls * 4.0]
            if len(cand) >= 2:
                inner = cand
                break
    elif len(staves) == 1:
        # Sistema de 1 solo pentagrama (monodía / voz solista): distinguir barras de compás
        # de plicas de notas comprobando cobertura exacta y_top..y_bottom, sin sobresalir
        # fuera del pentagrama y con aire limpio (sin cabeza de nota) a ambos lados.
        st = staves[0]
        h_img, w_img = ink.shape
        staff_strip = ink[st.y_top : st.y_bottom + 1, x_left : x_right + 1]
        if staff_strip.size > 0:
            strong = staff_strip.mean(axis=0) >= 0.90
            raw_xs: list[int] = []
            in_r = False
            st0 = 0
            for i, fl in enumerate(strong):
                if fl and not in_r:
                    in_r, st0 = True, i
                elif not fl and in_r:
                    in_r = False
                    if (i - st0) <= 10:
                        raw_xs.append(x_left + (st0 + i - 1) // 2)
            if in_r and (len(strong) - st0) <= 10:
                raw_xs.append(x_left + (st0 + len(strong) - 1) // 2)

            # Filas interlineales (descartando las 5 líneas horizontales del pentagrama)
            non_line_rows = staff_strip.mean(axis=1) < 0.45
            y_ab0 = max(0, st.y_top - max(4, round(ls * 0.9)))
            y_ab1 = max(0, st.y_top - max(2, round(ls * 0.25)))
            y_bl0 = min(h_img, st.y_bottom + max(2, round(ls * 0.25)))
            y_bl1 = min(h_img, st.y_bottom + max(4, round(ls * 0.9)))
            side_w = max(4, round(ls * 0.85))

            bar_xs: list[int] = []
            for cx in raw_xs:
                if cx <= x_left + ls * 4.0 or cx >= x_right - ls * 3.0:
                    continue
                x_c0, x_c1 = max(0, cx - 1), min(w_img, cx + 2)
                above_ink = float(ink[y_ab0:y_ab1, x_c0:x_c1].mean()) if y_ab1 > y_ab0 else 0.0
                below_ink = float(ink[y_bl0:y_bl1, x_c0:x_c1].mean()) if y_bl1 > y_bl0 else 0.0
                if above_ink >= 0.45 or below_ink >= 0.45:
                    continue
                if np.any(non_line_rows):
                    lx0, lx1 = max(0, cx - side_w), max(0, cx - 3)
                    rx0, rx1 = min(w_img, cx + 4), min(w_img, cx + side_w + 1)
                    l_band = ink[st.y_top : st.y_bottom + 1, lx0:lx1][non_line_rows, :]
                    r_band = ink[st.y_top : st.y_bottom + 1, rx0:rx1][non_line_rows, :]
                    l_ink = float(l_band.mean()) if l_band.size > 0 else 0.0
                    r_ink = float(r_band.mean()) if r_band.size > 0 else 0.0
                    if l_ink >= 0.14 or r_ink >= 0.14:
                        continue
                bar_xs.append(cx)

            merged_1: list[int] = []
            for x in bar_xs:
                if not merged_1 or (x - merged_1[-1]) > ls * 2.5:
                    merged_1.append(x)
                else:
                    merged_1[-1] = x
            if merged_1:
                inner = merged_1

    # Si la primera barra está muy pegada al borde izquierdo (< 12% del ancho), es barra de repetición inicial (|:)
    min_first_bar = x_left + int((x_right - x_left) * 0.12)
    start_x = x_left + round(ls * 4.0)
    if inner and inner[0] < min_first_bar:
        start_x = inner.pop(0)
    if not inner or inner[-1] < x_right - ls * 3.0:
        inner.append(x_right)
    return [start_x, *inner]


def _find_horizontal_line_centers(ink: np.ndarray, min_density: float = 0.28) -> list[int]:
    """Devuelve el centro vertical (y) de cada línea horizontal larga."""
    row_density = ink.mean(axis=1)
    strong = row_density >= min_density
    centers: list[int] = []
    in_run = False
    start = 0
    for y, flag in enumerate(strong):
        if flag and not in_run:
            in_run = True
            start = y
        elif not flag and in_run:
            in_run = False
            # Ignorar bloques muy gruesos (>12 px) que son barras/márgenes, no líneas de pentagrama
            if (y - start) <= 12:
                centers.append((start + y - 1) // 2)
    if in_run and (len(strong) - start) <= 12:
        centers.append((start + len(strong) - 1) // 2)
    return centers


def detect_staves(gray: np.ndarray) -> list[StaffBand]:
    """Agrupa las líneas horizontales en pentagramas de 5 líneas equiespaciadas.

    Combina dos umbrales de binarización (185 y 215) y un detector de peine de 5 líneas para
    rescatar pentagramas tenues o atravesados por haces densos de corcheas.
    """
    h, w = gray.shape
    ink185 = (gray < 185).astype(np.uint8)
    ink215 = (gray < 215).astype(np.uint8)
    raw = sorted(set(_find_horizontal_line_centers(ink185, 0.24) + _find_horizontal_line_centers(ink215, 0.24)))
    if len(raw) < 5:
        return []

    centers: list[int] = []
    for c in raw:
        if not centers or c - centers[-1] > 4:
            centers.append(c)
        else:
            centers[-1] = (centers[-1] + c) // 2

    row_d = ink215.mean(axis=1)
    min_staff_width = int(w * 0.35)
    staves: list[StaffBand] = []
    used_y = np.zeros(h, dtype=bool)

    for idx_c, y0 in enumerate(centers):
        if used_y[max(0, y0 - 6) : min(h, y0 + 7)].any():
            continue
        cand_gaps = [c - y0 for c in centers[idx_c + 1 : idx_c + 8] if 12 <= (c - y0) <= 45]
        cand_gaps += [(c - y0) // 2 for c in centers[idx_c + 1 : idx_c + 8] if 24 <= (c - y0) <= 90]
        best_s: int | None = None
        best_score = -1.0
        for s in sorted(set(cand_gaps)):
            if not (12 <= s <= 45) or y0 + 4 * s >= h - 4:
                continue
            tooth_vals = [float(row_d[max(0, y0 + k * s - 3) : min(h, y0 + k * s + 4)].max()) for k in range(5)]
            if min(tooth_vals) >= 0.20 and float(np.mean(tooth_vals)) >= 0.30:
                mid_vals = [float(row_d[int(y0 + (k + 0.5) * s)]) for k in range(4)]
                if float(np.mean(tooth_vals)) - float(np.mean(mid_vals)) >= 0.12:
                    sc = float(np.mean(tooth_vals))
                    if sc > best_score:
                        best_score = sc
                        best_s = s
        if best_s is None:
            continue

        y_top = y0
        y_bottom = y0 + 4 * best_s
        # Estimar x_left / x_right del pentagrama ignorando sombras de los bordes del escaneo (3%)
        margin = max(20, int(w * 0.03))
        band_ink = ink215[max(0, y_top - 2) : min(h, y_bottom + 3), margin : w - margin]
        col_hits = band_ink.sum(axis=0) >= 3
        xs = np.where(col_hits)[0]
        x_left = int(xs[0]) + margin if len(xs) > 0 else margin
        x_right = int(xs[-1]) + margin if len(xs) > 0 else w - margin - 1
        if (x_right - x_left) < min_staff_width:
            continue
        staves.append(
            StaffBand(
                index=len(staves),
                y_top=y_top,
                y_bottom=y_bottom,
                line_spacing=float(best_s),
                x_left=x_left,
                x_right=x_right,
            )
        )
        used_y[max(0, y_top - 6) : min(h, y_bottom + 7)] = True
    return staves


def _has_left_connector(ink: np.ndarray, upper: StaffBand, lower: StaffBand) -> bool:
    """Comprueba si existe una barra vertical sólida conectando dos pentagramas en su borde izquierdo."""
    y0 = upper.y_bottom + 4
    y1 = lower.y_top - 4
    if y1 <= y0:
        return True
    # Buscar la barra de sistema en el tercio izquierdo (saltando nombres largos como "Mezzosoprano")
    x_ref = min(upper.x_left, lower.x_left)
    x0 = max(0, x_ref - 4)
    x1 = min(ink.shape[1], max(upper.x_left, lower.x_left, int(ink.shape[1] * 0.32)) + 120)
    if x1 <= x0:
        return False
    strip = ink[y0:y1, x0:x1]
    return float(strip.mean(axis=0).max()) >= 0.72


def group_staves_into_systems(gray: np.ndarray, staves: list[StaffBand]) -> list[SystemBand]:
    """Agrupa pentagramas en sistemas usando la barra vertical continua del margen izquierdo.

    Usa tinta oscura (`gray < 185`) para evitar que sombras grises del lomo de escaneos
    fusionen dos sistemas distintos en uno de 8 pentagramas; solo recurre a `gray < 210`
    si la página tiene fondo blanco limpio y no apareció ningún conector oscuro.
    """
    if not staves:
        return []

    def _split_with_threshold(thr: int) -> list[SystemBand]:
        ink = (gray < thr).astype(np.uint8)
        out: list[SystemBand] = []
        current: list[StaffBand] = [staves[0]]
        for prev, curr in itertools.pairwise(staves):
            if _has_left_connector(ink, prev, curr):
                current.append(curr)
            else:
                out.append(SystemBand(index=len(out), staves=current))
                current = [curr]
        out.append(SystemBand(index=len(out), staves=current))
        return out

    systems = _split_with_threshold(185)
    # Respaldo para PDFs vectoriales con barra de sistema muy fina/tenue sobre fondo blanco puro
    if len(systems) == len(staves) and len(staves) >= 2 and float(np.median(gray)) >= 250.0:
        alt = _split_with_threshold(210)
        if len(alt) < len(systems):
            return alt
    return systems


def crop_staff_images(
    page_image_path: Path,
    systems: list[SystemBand],
    out_dir: Path,
    page_number: int,
) -> list[StaffCrop]:
    """Recorta cada pentagrama individual con margen seguro y borde blanco limpio.

    Devuelve lista de `StaffCrop` con las coordenadas exactas del pentagrama dentro del recorte.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(page_image_path).convert("L")
    gray_arr = np.asarray(img)
    w, h = img.size

    all_staves = [st for sys_band in systems for st in sys_band.staves]
    flat_pos = {st.index: pos for pos, st in enumerate(all_staves)}

    crops: list[StaffCrop] = []
    for sys_band in systems:
        sys_measure_bounds = detect_system_measure_bounds(gray_arr, sys_band)
        tight_system = len(sys_band.staves) >= 5
        for s_idx, st in enumerate(sys_band.staves):
            pos = flat_pos[st.index]
            pad = round(st.line_spacing * (3.2 if tight_system else 4.5))

            # No invadir el pentagrama superior ni inferior en el recorte para OMR musical
            y0 = max(0, st.y_top - pad)
            if pos > 0:
                prev_st = all_staves[pos - 1]
                gap_up = max(0, st.y_top - prev_st.y_bottom)
                # En sistemas apretados (>= 5 pentagramas), dejar más margen al pentagrama superior para no recoger sus letras/notas
                ratio_up = 0.56 if tight_system else 0.50
                mid_up = prev_st.y_bottom + round(gap_up * ratio_up)
                y0 = max(y0, mid_up)

            y1 = min(h, st.y_bottom + pad)
            next_st = all_staves[pos + 1] if pos + 1 < len(all_staves) else None
            if next_st is not None:
                gap_down = max(0, next_st.y_top - st.y_bottom)
                ratio_down = 0.44 if tight_system else 0.50
                mid_down = st.y_bottom + round(gap_down * ratio_down)
                y1 = min(y1, mid_down)

            # Banda de letra completa sobre la página original (sin cortar las letras por la mitad)
            lyric_y0 = min(h, st.y_bottom + max(4, round(st.line_spacing * 0.45)))
            if next_st is not None:
                lyric_y1 = min(h, max(lyric_y0 + 16, next_st.y_top - round(st.line_spacing * 0.6)))
            else:
                lyric_y1 = min(h, st.y_bottom + round(st.line_spacing * 5.0))

            # Incluir margen izquierdo suficiente para clave/armadura/compás pero recortar texto marginal extremo
            x0 = max(0, st.x_left - round(st.line_spacing * 3.0))
            x1 = min(w, st.x_right + round(st.line_spacing * 2.5))

            cropped = img.crop((x0, y0, x1, y1))
            # Añadir un marco blanco generoso (homr trabaja mejor con márgenes blancos limpios)
            border = 60
            canvas = Image.new("L", (cropped.width + 2 * border, cropped.height + 2 * border), 255)
            canvas.paste(cropped, (border, border))

            crop_path = out_dir / f"p{page_number:03d}_sys{sys_band.index + 1:02d}_st{s_idx + 1:02d}.png"
            canvas.save(crop_path)
            crops.append(
                StaffCrop(
                    system_index=sys_band.index,
                    staff_index=s_idx,
                    crop_path=crop_path,
                    staff_y_top=st.y_top - y0 + border,
                    staff_y_bottom=st.y_bottom - y0 + border,
                    staff_x_left=st.x_left - x0 + border,
                    staff_x_right=st.x_right - x0 + border,
                    line_spacing=st.line_spacing,
                    page_image_path=page_image_path,
                    page_y_top=st.y_top,
                    page_y_bottom=st.y_bottom,
                    lyric_y0=lyric_y0,
                    lyric_y1=lyric_y1,
                    lyric_x0=st.x_left,
                    lyric_x1=st.x_right,
                    measure_bounds_x=sys_measure_bounds,
                )
            )
    return crops
