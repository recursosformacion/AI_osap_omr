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
from dataclasses import dataclass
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
    """Agrupa las líneas horizontales en pentagramas de 5 líneas equiespaciadas."""
    ink = (gray < 185).astype(np.uint8)
    h, w = gray.shape
    centers = _find_horizontal_line_centers(ink, min_density=0.26)
    if len(centers) < 5:
        return []

    # Agrupar líneas consecutivas con espaciado típico de pentagrama real (12..45 px a 300 DPI).
    # Un umbral >= 12 px evita detectar facsímiles en miniatura de portadas editoriales.
    min_staff_width = int(w * 0.35)
    staves: list[StaffBand] = []
    i = 0
    while i <= len(centers) - 5:
        window = centers[i : i + 5]
        gaps = [window[k + 1] - window[k] for k in range(4)]
        med = float(np.median(gaps))
        if 12.0 <= med <= 45.0 and all(abs(g - med) <= max(3.5, med * 0.35) for g in gaps):
            y_top = window[0]
            y_bottom = window[-1]
            # Estimar x_left / x_right del pentagrama ignorando sombras de los bordes del escaneo (3%)
            margin = max(20, int(w * 0.03))
            band_ink = ink[max(0, y_top - 2) : min(h, y_bottom + 3), margin : w - margin]
            col_hits = band_ink.sum(axis=0) >= 3
            xs = np.where(col_hits)[0]
            x_left = int(xs[0]) + margin if len(xs) > 0 else margin
            x_right = int(xs[-1]) + margin if len(xs) > 0 else w - margin - 1
            if (x_right - x_left) < min_staff_width:
                i += 1
                continue
            staves.append(
                StaffBand(
                    index=len(staves),
                    y_top=y_top,
                    y_bottom=y_bottom,
                    line_spacing=med,
                    x_left=x_left,
                    x_right=x_right,
                )
            )
            i += 5
        else:
            i += 1
    return staves


def _has_left_connector(ink: np.ndarray, upper: StaffBand, lower: StaffBand) -> bool:
    """Comprueba si existe una barra vertical sólida conectando dos pentagramas en su borde izquierdo."""
    y0 = upper.y_bottom + 4
    y1 = lower.y_top - 4
    if y1 <= y0:
        return True
    # Buscar la barra de sistema justo desde el borde izquierdo hacia la derecha (saltando la llave '{')
    x_ref = min(upper.x_left, lower.x_left)
    x0 = max(0, x_ref - 4)
    x1 = min(ink.shape[1], max(upper.x_left, lower.x_left) + 180)
    if x1 <= x0:
        return False
    strip = ink[y0:y1, x0:x1]
    return float(strip.mean(axis=0).max()) >= 0.80


def group_staves_into_systems(gray: np.ndarray, staves: list[StaffBand]) -> list[SystemBand]:
    """Agrupa pentagramas en sistemas usando la barra vertical continua del margen izquierdo."""
    if not staves:
        return []
    ink = (gray < 185).astype(np.uint8)
    systems: list[SystemBand] = []
    current: list[StaffBand] = [staves[0]]

    for prev, curr in itertools.pairwise(staves):
        if _has_left_connector(ink, prev, curr):
            current.append(curr)
        else:
            systems.append(SystemBand(index=len(systems), staves=current))
            current = [curr]
    systems.append(SystemBand(index=len(systems), staves=current))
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
    w, h = img.size

    all_staves = [st for sys_band in systems for st in sys_band.staves]
    flat_pos = {st.index: pos for pos, st in enumerate(all_staves)}

    crops: list[StaffCrop] = []
    for sys_band in systems:
        for s_idx, st in enumerate(sys_band.staves):
            pos = flat_pos[st.index]
            pad = round(st.line_spacing * 4.5)

            # No invadir el pentagrama superior ni inferior
            y0 = max(0, st.y_top - pad)
            if pos > 0:
                prev_st = all_staves[pos - 1]
                mid_up = (prev_st.y_bottom + st.y_top) // 2
                y0 = max(y0, mid_up)

            y1 = min(h, st.y_bottom + pad)
            if pos + 1 < len(all_staves):
                next_st = all_staves[pos + 1]
                mid_down = (st.y_bottom + next_st.y_top) // 2
                y1 = min(y1, mid_down)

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
                )
            )
    return crops
