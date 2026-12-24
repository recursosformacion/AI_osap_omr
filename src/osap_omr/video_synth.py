"""Generador de vídeos MP4 de ensayo coral sincronizados con partitura completa y cursor deslizante.

Renderiza las páginas de la partitura en formato panorámico 16:9 (1280×720) con Verovio + resvg-py,
resalta con una banda suave la cuerda elegida (manteniendo visibles todas las voces del coro),
dibuja un cursor vertical sincronizado compás a compás y lo combina con el audio coral de FluidSynth
en un MP4 H.264 + AAC listo para WhatsApp, móvil, YouTube o Chorus.

Soporta tanto un vídeo individual (`focus`, `tutti`, `solo`) como un pack ZIP con todos los vídeos
por cuerda de la partitura de una sola vez.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import resvg_py
import verovio
from music21 import converter, tempo
from PIL import Image, ImageDraw, ImageFont

from .vocal_synth import build_canonical_measure_grid, list_synth_parts, synthesize_score_audio

VIDEO_W = 1280
VIDEO_H = 720
HEADER_H = 54
BODY_H = VIDEO_H - HEADER_H
VIDEO_FPS = 20
PLAYHEAD_X = 280
INTRO_SECONDS = 5.0
SITE_URL_DISPLAY = "openmusicrepository.com"
SITE_URL_FULL = "https://app.openmusicrepository.com"

_PATH_LINE_RE = re.compile(r"M\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+L\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
_TIMES_FONT_RE = re.compile(r'font-family="Times(?: New Roman)?(?:,\s*serif)?"', re.IGNORECASE)
_LEIPZIG_ELISION_RE = re.compile(r'<tspan\s+font-family="Leipzig"[^>]*>\ue551</tspan>')
_SYL_ELISION_PAIR_RE = re.compile(
    r'(<text\s+x="(-?\d+(?:\.\d+)?)"\s+y="(-?\d+(?:\.\d+)?)"[^>]*>(?:(?!</text>).)*?)'
    r'<tspan\s+font-family="Leipzig"[^>]*>\ue551</tspan>'
    r'((?:(?!</text>).)*?</text>)(\s*</g>\s*<g[^>]*class="syl"[^>]*>\s*<text\s+x="(-?\d+(?:\.\d+)?)"\s+y="(-?\d+(?:\.\d+)?)"[^>]*>)',
    re.DOTALL,
)


def _replace_elision_with_vector_arc(svg_str: str) -> str:
    """Sustituye el glifo Leipzig U+E551 de Verovio por un arco SVG `<path>` limpio.

    Evita mezclar fuentes dentro del `<text>` de la sílaba (que en `resvg` provocaba
    negrita/cursiva y cambio de tamaño en la primera sílaba) y centra el arco `‿`
    exactamente en el punto de unión entre las dos sílabas elididas.
    """

    def _repl(match: re.Match[str]) -> str:
        pre_text = match.group(1)
        y1 = float(match.group(3))
        post_text = match.group(4)
        between_and_next = match.group(5)
        x2 = float(match.group(6))
        # El arco `‿` se centra justo antes del inicio de la segunda sílaba (x2)
        xc = x2 - 45.0
        half_w = 95.0
        y_top = y1 + 18.0
        y_ctrl = y1 + 112.0
        arc_path = (
            f'<path d="M {xc - half_w:.1f},{y_top:.1f} '
            f'Q {xc:.1f},{y_ctrl:.1f} {xc + half_w:.1f},{y_top:.1f}" '
            f'fill="none" stroke="#000000" stroke-width="26" stroke-linecap="round"/>'
        )
        return f"{pre_text}{post_text}{arc_path}{between_and_next}"

    out = _SYL_ELISION_PAIR_RE.sub(_repl, svg_str)
    # Eliminar cualquier resto aislado de U+E551 sin sílaba siguiente
    return _LEIPZIG_ELISION_RE.sub("", out)


def _svg_to_png_bytes(svg_str: str, width: int) -> bytes:
    """Rasteriza SVG de Verovio asegurando fuentes serif/sans reales para letra y etiquetas.

    En Linux sin fuentes propietarias `Times`, `resvg_py` omite silenciosamente los `<text>`
    si no se remapea a una fuente instalada (`DejaVu Serif`) ni se indican `font_dirs`.
    """
    font_dirs: list[str] = []
    for candidate in ("/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts"):
        if Path(candidate).is_dir():
            font_dirs.append(candidate)

    is_linux_liberation = Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf").is_file() or Path(
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf"
    ).is_file()
    is_linux_dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf").is_file()
    if is_linux_liberation:
        serif = "Liberation Serif"
        sans = "Liberation Sans"
    elif is_linux_dejavu:
        serif = "DejaVu Serif"
        sans = "DejaVu Sans"
    else:
        serif = "Times New Roman"
        sans = "Arial"

    patched_svg = _TIMES_FONT_RE.sub(f'font-family="{serif}, serif"', svg_str)
    patched_svg = _replace_elision_with_vector_arc(patched_svg)
    return resvg_py.svg_to_bytes(
        svg_string=patched_svg,
        width=width,
        font_dirs=font_dirs or None,
        font_family=serif,
        serif_family=serif,
        sans_serif_family=sans,
    )


@dataclass
class _MeasureBox:
    page_idx: int
    measure_idx: int
    measure_number: int
    start_s: float
    end_s: float
    x0: int
    y0: int
    x1: int
    y1: int


@dataclass
class _StaffBox:
    page_idx: int
    staff_idx: int  # 1-based
    x0: int
    y0: int
    x1: int
    y1: int


def _detect_bpm(xml_path: Path, bpm_override: float | None) -> float:
    if bpm_override and 30.0 <= bpm_override <= 220.0:
        return float(bpm_override)
    score = converter.parse(str(xml_path), forceSource=True)
    for mm in score.recurse().getElementsByClass(tempo.MetronomeMark):
        val = mm.getQuarterBPM()
        if val and 30.0 <= float(val) <= 220.0:
            return float(val)
    return 88.0


def _extract_measure_timings(xml_path: Path, bpm: float) -> list[tuple[int, float, float]]:
    """Devuelve `[(measure_number, start_s, end_s), ...]` usando la rejilla canónica compartida con FluidSynth."""
    score = converter.parse(str(xml_path), forceSource=True)
    grid = build_canonical_measure_grid(score, bpm)
    return [(int(g["number"]), float(g["start_s"]), float(g["end_s"])) for g in grid]


def _render_landscape_pages_and_boxes(
    xml_path: Path,
    timings: list[tuple[int, float, float]],
) -> tuple[list[Image.Image], list[_MeasureBox], list[_StaffBox]]:
    """Renderiza la partitura en tira continua horizontal (desplazamiento derecha->izquierda).

    Si la partitura es extremadamente larga (>24 000 px de ancho), hace fallback automático a
    páginas 16:9 para mantener el consumo de memoria acotado.
    """
    verovio.enableLog(verovio.LOG_OFF)
    data_dir = Path(verovio.__file__).resolve().parent / "data"
    tk = verovio.toolkit(False)
    if data_dir.is_dir():
        tk.setResourcePath(str(data_dir))
    tk.setOptions(
        {
            "breaks": "none",
            "adjustPageWidth": True,
            "adjustPageHeight": True,
            "scale": 44,
            "lyricSize": 3.6,
            "spacingLinear": 0.38,
            "spacingNonLinear": 0.65,
            "pageMarginTop": 34,
            "pageMarginBottom": 28,
            "pageMarginLeft": 35,
            "pageMarginRight": 35,
            "svgViewBox": True,
            "mnumInterval": 1,
            "footer": "none",
            "header": "none",
        }
    )
    tk.loadData(xml_path.read_text(encoding="utf-8", errors="ignore").replace("\u203f", "_"))
    ribbon_svg = tk.renderToSVG(1)
    r_root = ET.fromstring(ribbon_svg)
    r_inner_vb = None
    for el in r_root.iter():
        if el is not r_root and el.tag.split("}")[-1] == "svg" and "viewBox" in el.attrib:
            r_inner_vb = el.attrib["viewBox"]
            break
    r_vb_str = r_inner_vb or r_root.attrib.get("viewBox", "0 0 22000 4000")
    r_vb = [float(v) for v in r_vb_str.split()]
    r_vb_w = r_vb[2] if len(r_vb) >= 4 and r_vb[2] > 0 else 22000.0
    r_vb_h = r_vb[3] if len(r_vb) >= 4 and r_vb[3] > 0 else 4000.0

    # Escalar para que la altura útil quepa holgada dentro de BODY_H
    target_h = min(BODY_H - 24, max(260, round(BODY_H * 0.88)))
    target_w = max(VIDEO_W, round(target_h * (r_vb_w / max(1.0, r_vb_h))))

    if target_w <= 24000:
        png_bytes = _svg_to_png_bytes(ribbon_svg, width=target_w)
        rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        if rgba.height > BODY_H - 12:
            sc = (BODY_H - 12) / rgba.height
            rgba = rgba.resize((max(1, round(rgba.width * sc)), max(1, round(rgba.height * sc))), Image.Resampling.LANCZOS)
        off_y = max(0, (BODY_H - rgba.height) // 2)
        canvas = Image.new("RGBA", (rgba.width + VIDEO_W * 2, BODY_H), (255, 255, 255, 255))
        pad_left = PLAYHEAD_X
        canvas.alpha_composite(rgba, (pad_left, off_y))

        sx = rgba.width / r_vb_w
        sy = rgba.height / r_vb_h
        m_boxes: list[_MeasureBox] = []
        s_boxes: list[_StaffBox] = []
        m_cursor = 0
        for el in r_root.iter():
            if el.attrib.get("class") != "measure":
                continue
            staves = [c for c in el if c.attrib.get("class") == "staff"]
            m_xs: list[float] = []
            m_ys: list[float] = []
            for s_idx, st_el in enumerate(staves, start=1):
                s_xs: list[float] = []
                s_ys: list[float] = []
                for p_el in st_el.iter():
                    if p_el.tag.split("}")[-1] != "path":
                        continue
                    match = _PATH_LINE_RE.match(p_el.attrib.get("d", ""))
                    if match:
                        x1_v, y1_v, x2_v, y2_v = (float(match.group(k)) for k in (1, 2, 3, 4))
                        if abs(y1_v - y2_v) < 5.0 and abs(x2_v - x1_v) > 80.0:
                            s_xs.extend([x1_v, x2_v])
                            s_ys.extend([y1_v, y2_v])
                if s_xs and s_ys:
                    m_xs.extend(s_xs)
                    m_ys.extend(s_ys)
                    s_boxes.append(
                        _StaffBox(
                            page_idx=0,
                            staff_idx=s_idx,
                            x0=pad_left + round(min(s_xs) * sx),
                            y0=off_y + round(min(s_ys) * sy) - 6,
                            x1=pad_left + round(max(s_xs) * sx),
                            y1=off_y + round(max(s_ys) * sy) + 6,
                        )
                    )
            if m_xs and m_ys and m_cursor < len(timings):
                m_num, st_s, en_s = timings[m_cursor]
                m_boxes.append(
                    _MeasureBox(
                        page_idx=0,
                        measure_idx=m_cursor,
                        measure_number=m_num,
                        start_s=st_s,
                        end_s=en_s,
                        x0=pad_left + round(min(m_xs) * sx),
                        y0=off_y + round(min(m_ys) * sy) - 10,
                        x1=pad_left + round(max(m_xs) * sx),
                        y1=off_y + round(max(m_ys) * sy) + 10,
                    )
                )
                m_cursor += 1
        if m_boxes:
            return [canvas.convert("RGB")], m_boxes, s_boxes

    # Fallback a páginas 16:9 si la partitura es demasiado larga para una sola tira
    tk.setOptions(
        {
            "breaks": "auto",
            "pageWidth": 2200,
            "pageHeight": 1140,
            "scale": 44,
            "pageMarginTop": 35,
            "pageMarginBottom": 35,
            "pageMarginLeft": 45,
            "pageMarginRight": 45,
            "adjustPageHeight": False,
            "svgViewBox": True,
            "mnumInterval": 1,
            "footer": "none",
            "header": "none",
        }
    )
    tk.loadData(xml_path.read_text(encoding="utf-8", errors="ignore").replace("\u203f", "_"))
    n_pages = max(1, int(tk.getPageCount()))

    page_images: list[Image.Image] = []
    measure_boxes: list[_MeasureBox] = []
    staff_boxes: list[_StaffBox] = []
    m_cursor = 0

    for p_idx in range(n_pages):
        svg_str = tk.renderToSVG(p_idx + 1)
        png_bytes = _svg_to_png_bytes(svg_str, width=VIDEO_W)
        rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        # Ajustar al área útil (VIDEO_W × BODY_H) manteniendo relación de aspecto
        scale = min(VIDEO_W / max(1, rgba.width), BODY_H / max(1, rgba.height))
        new_w = max(1, round(rgba.width * scale))
        new_h = max(1, round(rgba.height * scale))
        resized = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (VIDEO_W, BODY_H), (255, 255, 255, 255))
        off_x = (VIDEO_W - new_w) // 2
        off_y = (BODY_H - new_h) // 2
        canvas.alpha_composite(resized, (off_x, off_y))
        page_images.append(canvas.convert("RGB"))

        # Extraer viewBox interno de Verovio y las cajas exactas de cada <g class="measure"> y <g class="staff">
        root = ET.fromstring(svg_str)
        inner_vb = None
        for el in root.iter():
            if el is not root and el.tag.split("}")[-1] == "svg" and "viewBox" in el.attrib:
                inner_vb = el.attrib["viewBox"]
                break
        vb_str = inner_vb or root.attrib.get("viewBox", "0 0 22000 11400")
        vb_parts = [float(v) for v in vb_str.split()]
        vb_w = vb_parts[2] if len(vb_parts) >= 4 and vb_parts[2] > 0 else 22000.0
        vb_h = vb_parts[3] if len(vb_parts) >= 4 and vb_parts[3] > 0 else 11400.0

        sx = new_w / vb_w
        sy = new_h / vb_h

        for el in root.iter():
            if el.attrib.get("class") != "measure":
                continue
            staves = [c for c in el if c.attrib.get("class") == "staff"]
            m_xs: list[float] = []
            m_ys: list[float] = []
            for s_idx, st_el in enumerate(staves, start=1):
                s_xs: list[float] = []
                s_ys: list[float] = []
                for p_el in st_el.iter():
                    if p_el.tag.split("}")[-1] != "path":
                        continue
                    d_attr = p_el.attrib.get("d", "")
                    match = _PATH_LINE_RE.match(d_attr)
                    if match:
                        x1_v, y1_v, x2_v, y2_v = (float(match.group(k)) for k in (1, 2, 3, 4))
                        # Solo líneas horizontales de pentagrama (y1 == y2 y longitud apreciable)
                        if abs(y1_v - y2_v) < 5.0 and abs(x2_v - x1_v) > 80.0:
                            s_xs.extend([x1_v, x2_v])
                            s_ys.extend([y1_v, y2_v])
                if s_xs and s_ys:
                    m_xs.extend(s_xs)
                    m_ys.extend(s_ys)
                    staff_boxes.append(
                        _StaffBox(
                            page_idx=p_idx,
                            staff_idx=s_idx,
                            x0=off_x + round(min(s_xs) * sx),
                            y0=off_y + round(min(s_ys) * sy) - 6,
                            x1=off_x + round(max(s_xs) * sx),
                            y1=off_y + round(max(s_ys) * sy) + 6,
                        )
                    )

            if m_xs and m_ys and m_cursor < len(timings):
                m_num, st_s, en_s = timings[m_cursor]
                measure_boxes.append(
                    _MeasureBox(
                        page_idx=p_idx,
                        measure_idx=m_cursor,
                        measure_number=m_num,
                        start_s=st_s,
                        end_s=en_s,
                        x0=off_x + round(min(m_xs) * sx),
                        y0=off_y + round(min(m_ys) * sy) - 10,
                        x1=off_x + round(max(m_xs) * sx),
                        y1=off_y + round(max(m_ys) * sy) + 10,
                    )
                )
                m_cursor += 1

    return page_images, measure_boxes, staff_boxes


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf", "segoeuib.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf", "arial.ttf")
        if bold
        else ("LiberationSans-Regular.ttf", "DejaVuSans.ttf", "arial.ttf", "segoeui.ttf")
    )
    for cand in candidates:
        try:
            return ImageFont.truetype(cand, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _find_osap_logo() -> Path | None:
    candidates = [
        Path(__file__).resolve().parent / "assets" / "osap-logo.png",
        Path("/home/ocw/openmusicrepository.com/app/android-chrome-192x192.png"),
        Path("d:/Proyectos/AI_OSAP/osap-api/web/public/android-chrome-192x192.png"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: int, max_lines: int = 2) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        test = f"{cur} {w}"
        bb = draw.textbbox((0, 0), test, font=font)
        if bb[2] - bb[0] <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    lines.append(cur)
    # Si quedaron palabras sin caber en la última línea, truncar limpio con …
    if len(" ".join(lines).split()) < len(words):
        last = lines[-1]
        while last and draw.textbbox((0, 0), last + "…", font=font)[2] > max_w:
            last = last[:-1].rstrip()
        lines[-1] = (last + "…") if last else "…"
    return lines[:max_lines]


def _render_intro_frame(
    *,
    title: str,
    subtitle: str,
    author_name: str | None = None,
) -> Image.Image:
    """Genera la carátula inicial de 5 segundos (1280×720) con logo, dirección, título, voz y autor público."""
    bg = Image.new("RGBA", (VIDEO_W, VIDEO_H), (30, 51, 45, 255))
    draw = ImageDraw.Draw(bg)

    # Panel central elegante con borde suave
    pad_x, pad_y = 96, 68
    draw.rounded_rectangle(
        [pad_x, pad_y, VIDEO_W - pad_x, VIDEO_H - pad_y],
        radius=28,
        fill=(22, 38, 34, 255),
        outline=(124, 58, 237, 170),
        width=3,
    )

    # Logo OSAP centrado arriba
    y_cursor = pad_y + 42
    logo_path = _find_osap_logo()
    logo_size = 112
    if logo_path is not None:
        try:
            logo_im = Image.open(logo_path).convert("RGBA").resize((logo_size, logo_size), Image.Resampling.LANCZOS)
            bg.alpha_composite(logo_im, ((VIDEO_W - logo_size) // 2, y_cursor))
            y_cursor += logo_size + 18
        except Exception:  # noqa: BLE001
            logo_path = None
    if logo_path is None:
        cx, cy, r = VIDEO_W // 2, y_cursor + 48, 48
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(124, 58, 237, 255))
        f_mark = _load_font(34, bold=True)
        bb = draw.textbbox((0, 0), "OSAP", font=f_mark)
        draw.text((cx - (bb[2] - bb[0]) // 2, cy - (bb[3] - bb[1]) // 2 - 4), "OSAP", fill=(255, 255, 255), font=f_mark)
        y_cursor += 112

    # Dirección web destacada
    f_url = _load_font(22, bold=True)
    bb_url = draw.textbbox((0, 0), SITE_URL_DISPLAY, font=f_url)
    draw.text(((VIDEO_W - (bb_url[2] - bb_url[0])) // 2, y_cursor), SITE_URL_DISPLAY, fill=(196, 181, 253), font=f_url)
    y_cursor += 54

    # Separador fino
    draw.line([(VIDEO_W // 2 - 140, y_cursor), (VIDEO_W // 2 + 140, y_cursor)], fill=(124, 58, 237, 140), width=2)
    y_cursor += 32

    # Título de la obra (grande, 1–2 líneas)
    f_title = _load_font(46, bold=True)
    title_lines = _wrap_text(draw, title.strip() or "Partitura", f_title, VIDEO_W - pad_x * 2 - 96, max_lines=2)
    for line in title_lines:
        bb = draw.textbbox((0, 0), line, font=f_title)
        draw.text(((VIDEO_W - (bb[2] - bb[0])) // 2, y_cursor), line, fill=(255, 255, 255), font=f_title)
        y_cursor += 58

    y_cursor += 16

    # Pastilla con la voz / modo
    f_voice = _load_font(26, bold=True)
    voice_txt = subtitle.strip() or "Tutti (todas las voces)"
    bb_v = draw.textbbox((0, 0), voice_txt, font=f_voice)
    vw, vh = bb_v[2] - bb_v[0], bb_v[3] - bb_v[1]
    pill_x0 = (VIDEO_W - vw) // 2 - 28
    pill_x1 = (VIDEO_W + vw) // 2 + 28
    pill_y0 = y_cursor
    pill_y1 = y_cursor + vh + 24
    draw.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=24, fill=(124, 58, 237, 255))
    draw.text(((VIDEO_W - vw) // 2, pill_y0 + 10), voice_txt, fill=(255, 255, 255), font=f_voice)
    y_cursor = pill_y1 + 28

    # Nombre público de la persona (si existe)
    clean_author = (author_name or "").strip()
    if clean_author:
        f_author = _load_font(22)
        author_txt = f"Preparado por {clean_author[:64]}"
        bb_a = draw.textbbox((0, 0), author_txt, font=f_author)
        draw.text(((VIDEO_W - (bb_a[2] - bb_a[0])) // 2, y_cursor), author_txt, fill=(216, 235, 228), font=f_author)

    # Pie discreto con la dirección completa
    f_foot = _load_font(16)
    foot_txt = f"{SITE_URL_FULL}  ·  Partitura sincronizada y ensayo coral"
    bb_f = draw.textbbox((0, 0), foot_txt, font=f_foot)
    draw.text(
        ((VIDEO_W - (bb_f[2] - bb_f[0])) // 2, VIDEO_H - pad_y - 36),
        foot_txt,
        fill=(148, 179, 169),
        font=f_foot,
    )

    return bg.convert("RGB")


def _compose_page_with_highlight(
    base_page: Image.Image,
    page_idx: int,
    staff_boxes: list[_StaffBox],
    highlight_part_index: int | None,
) -> Image.Image:
    """Aplica una banda de resaltado suave sobre el pentagrama de la voz destacada."""
    if highlight_part_index is None:
        return base_page.copy()
    rgba = base_page.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for sb in staff_boxes:
        if sb.page_idx == page_idx and sb.staff_idx == highlight_part_index:
            draw.rectangle(
                [sb.x0, max(0, sb.y0 - 4), sb.x1, min(BODY_H - 1, sb.y1 + 4)],
                fill=(147, 51, 234, 42),
            )
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def _encode_video_from_layout(
    page_images: list[Image.Image],
    measure_boxes: list[_MeasureBox],
    staff_boxes: list[_StaffBox],
    audio_path: Path,
    out_mp4: Path,
    *,
    title: str,
    subtitle: str,
    highlight_part_index: int | None,
    total_duration_s: float,
    author_name: str | None = None,
) -> Path:
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg no está instalado en el sistema.")

    highlighted_pages = [
        _compose_page_with_highlight(img, idx, staff_boxes, highlight_part_index)
        for idx, img in enumerate(page_images)
    ]
    font_title = _load_font(21)
    font_sub = _load_font(16)
    intro_frames = round(INTRO_SECONDS * VIDEO_FPS)
    intro_ms = round(INTRO_SECONDS * 1000)
    intro_bytes = _render_intro_frame(title=title, subtitle=subtitle, author_name=author_name).tobytes()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{VIDEO_W}x{VIDEO_H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "pipe:0",
        "-i",
        str(audio_path),
        "-af",
        f"adelay={intro_ms}:all=1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "stillimage",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_mp4),
    ]

    err_log = out_mp4.with_suffix(".ffmpeg.log")
    with err_log.open("wb") as err_f:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        assert proc.stdin is not None

        n_frames = max(VIDEO_FPS, int((total_duration_s + 0.8) * VIDEO_FPS))
        m_idx = 0
        n_measures = len(measure_boxes)

        is_ribbon = len(highlighted_pages) == 1 and highlighted_pages[0].width > VIDEO_W
        ribbon_img = highlighted_pages[0] if is_ribbon else None

        try:
            for _ in range(intro_frames):
                proc.stdin.write(intro_bytes)

            for f_i in range(n_frames):
                t = f_i / VIDEO_FPS
                while m_idx + 1 < n_measures and t >= measure_boxes[m_idx].end_s:
                    m_idx += 1

                cur_box = measure_boxes[m_idx] if n_measures > 0 else None

                frame = Image.new("RGB", (VIDEO_W, VIDEO_H), (255, 255, 255))
                if is_ribbon and ribbon_img is not None:
                    # Desplazamiento continuo suave de derecha a izquierda con cursor fijo en PLAYHEAD_X
                    if cur_box is not None:
                        dur = max(0.05, cur_box.end_s - cur_box.start_s)
                        frac = min(1.0, max(0.0, (t - cur_box.start_s) / dur))
                        world_x = cur_box.x0 + (cur_box.x1 - cur_box.x0) * frac
                    else:
                        world_x = float(PLAYHEAD_X)
                    cam_x = max(0, min(ribbon_img.width - VIDEO_W, round(world_x - PLAYHEAD_X)))
                    viewport = ribbon_img.crop((cam_x, 0, cam_x + VIDEO_W, BODY_H))
                    frame.paste(viewport, (0, HEADER_H))
                else:
                    p_idx = cur_box.page_idx if cur_box is not None else 0
                    page_img = highlighted_pages[min(p_idx, len(highlighted_pages) - 1)]
                    frame.paste(page_img, (0, HEADER_H))

                draw = ImageDraw.Draw(frame)

                # Cabecera limpia
                draw.rectangle([0, 0, VIDEO_W, HEADER_H], fill=(36, 59, 53))
                draw.text((22, 14), title[:64], fill=(255, 255, 255), font=font_title)
                right_txt = (
                    f"{subtitle}  ·  Compás {cur_box.measure_number}  ·  openmusicrepository.com"
                    if cur_box is not None
                    else f"{subtitle}  ·  openmusicrepository.com"
                )
                bbox = draw.textbbox((0, 0), right_txt, font=font_sub)
                tw = bbox[2] - bbox[0]
                draw.text((max(22, VIDEO_W - tw - 22), 18), right_txt, fill=(216, 235, 228), font=font_sub)

                # Cursor vertical sincronizado
                if cur_box is not None and t <= cur_box.end_s + 0.5:
                    if is_ribbon:
                        cx = PLAYHEAD_X
                    else:
                        dur = max(0.05, cur_box.end_s - cur_box.start_s)
                        frac = min(1.0, max(0.0, (t - cur_box.start_s) / dur))
                        cx = round(cur_box.x0 + (cur_box.x1 - cur_box.x0) * frac)
                    cy0 = HEADER_H + max(0, cur_box.y0)
                    cy1 = HEADER_H + min(BODY_H - 1, cur_box.y1)
                    draw.rectangle([cx - 2, cy0, cx + 2, cy1], fill=(126, 34, 206))

                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()

        rc = proc.wait()

    err_txt = err_log.read_text(encoding="utf-8", errors="ignore") if err_log.is_file() else ""
    err_log.unlink(missing_ok=True)
    if rc != 0 or not out_mp4.is_file():
        raise RuntimeError(f"ffmpeg falló al generar el vídeo MP4 (rc={rc}): {err_txt[:300]}")
    return out_mp4


def synthesize_rehearsal_video(
    xml_path: Path,
    out_mp4: Path,
    *,
    mode: str = "focus",  # "focus" | "tutti" | "solo"
    part_index: int | None = None,
    bpm_override: float | None = None,
    title: str | None = None,
    author_name: str | None = None,
) -> Path:
    """Genera un vídeo MP4 HD con partitura completa sincronizada, voz resaltada y audio FluidSynth."""
    eff_mode = mode.strip().lower() if mode else "focus"
    if eff_mode not in ("focus", "tutti", "solo"):
        eff_mode = "focus"

    bpm = _detect_bpm(xml_path, bpm_override)
    timings = _extract_measure_timings(xml_path, bpm)
    total_s = timings[-1][2] if timings else 10.0
    page_images, measure_boxes, staff_boxes = _render_landscape_pages_and_boxes(xml_path, timings)

    parts_info = list_synth_parts(xml_path)
    part_label = "Todas las voces"
    hl_idx: int | None = None
    if eff_mode in ("focus", "solo") and part_index is not None:
        hl_idx = part_index
        found = next((p for p in parts_info if p.part_index == part_index), None)
        pname = found.part_name if found else f"Voz {part_index}"
        part_label = f"{pname} destacada + coro" if eff_mode == "focus" else f"Solo {pname}"
    else:
        part_label = "Tutti (todas las voces)"

    safe_title = (title or xml_path.stem.replace("_assembled", "").replace("_unrolled", "")).strip() or "Partitura"

    with tempfile.TemporaryDirectory() as td:
        audio_tmp = synthesize_score_audio(
            xml_path,
            Path(td) / "track.mp3",
            mode=eff_mode,
            part_index=part_index,
            audio_format="mp3",
            bpm_override=bpm,
        )
        return _encode_video_from_layout(
            page_images,
            measure_boxes,
            staff_boxes,
            audio_tmp,
            out_mp4,
            title=safe_title,
            subtitle=part_label,
            highlight_part_index=hl_idx,
            total_duration_s=total_s,
            author_name=author_name,
        )


def synthesize_all_voices_video_pack(
    xml_path: Path,
    out_zip: Path,
    *,
    bpm_override: float | None = None,
    title: str | None = None,
    include_tutti: bool = True,
    author_name: str | None = None,
) -> Path:
    """Genera un ZIP con un vídeo MP4 por cada voz (en modo voz destacada + coro) y opcionalmente Tutti.

    Reutiliza el renderizado Verovio y las cajas de compases una sola vez para todas las voces.
    """
    bpm = _detect_bpm(xml_path, bpm_override)
    timings = _extract_measure_timings(xml_path, bpm)
    total_s = timings[-1][2] if timings else 10.0
    page_images, measure_boxes, staff_boxes = _render_landscape_pages_and_boxes(xml_path, timings)

    parts_info = list_synth_parts(xml_path)
    vocal_parts = [p for p in parts_info if p.is_vocal] or parts_info
    safe_title = (title or xml_path.stem.replace("_assembled", "").replace("_unrolled", "")).strip() or "Partitura"
    stem_clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", safe_title).strip("_") or "partitura"

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        generated_files: list[Path] = []

        for p in vocal_parts:
            p_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", p.part_name).strip("_") or f"Voz_{p.part_index}"
            audio_mp3 = synthesize_score_audio(
                xml_path,
                tmp_dir / f"a_{p.part_index}.mp3",
                mode="focus",
                part_index=p.part_index,
                audio_format="mp3",
                bpm_override=bpm,
            )
            mp4_path = tmp_dir / f"{stem_clean}_{p.part_index}_{p_slug}.mp4"
            _encode_video_from_layout(
                page_images,
                measure_boxes,
                staff_boxes,
                audio_mp3,
                mp4_path,
                title=safe_title,
                subtitle=f"{p.part_name} destacada + coro",
                highlight_part_index=p.part_index,
                total_duration_s=total_s,
                author_name=author_name,
            )
            generated_files.append(mp4_path)

        if include_tutti:
            audio_tutti = synthesize_score_audio(
                xml_path,
                tmp_dir / "a_tutti.mp3",
                mode="tutti",
                audio_format="mp3",
                bpm_override=bpm,
            )
            mp4_tutti = tmp_dir / f"{stem_clean}_0_Tutti.mp4"
            _encode_video_from_layout(
                page_images,
                measure_boxes,
                staff_boxes,
                audio_tutti,
                mp4_tutti,
                title=safe_title,
                subtitle="Tutti (todas las voces)",
                highlight_part_index=None,
                total_duration_s=total_s,
                author_name=author_name,
            )
            generated_files.append(mp4_tutti)

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for f in generated_files:
                zf.write(f, arcname=f.name)

    return out_zip
