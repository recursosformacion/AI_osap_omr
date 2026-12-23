"""Comparación óptica compás a compás 100 % portable (`verovio` + `pymupdf`) e informe HTML."""

from __future__ import annotations

import base64
import html
import io
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import resvg_py
from music21 import clef, converter, key, meter, stream
from music21.musicxml.m21ToXml import GeneralObjectExporter, ScoreExporter
from PIL import Image, ImageFilter

from osap_omr.assembler import MeasureVisualRef
from osap_omr.postprocess import AuditReport


@dataclass
class MeasureVisualResult:
    part_index: int
    part_name: str
    measure_number: int
    optical_score: float  # 0..100
    x_profile_corr: float
    sim_2d: float
    ink_similarity: float
    suspicious: bool
    audit_issues: list[str]
    hints: list[str] = field(default_factory=list)
    orig_b64: str = ""
    rendered_b64: str = ""


@dataclass
class VisualVerifySummary:
    html_path: Path
    checked_measures: int
    suspicious_measures: int
    mean_optical_score: float
    results: list[MeasureVisualResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "html_path": str(self.html_path),
            "checked_measures": self.checked_measures,
            "suspicious_measures": self.suspicious_measures,
            "mean_optical_score": self.mean_optical_score,
            "worst_measures": [
                {
                    k: v
                    for k, v in asdict(r).items()
                    if k not in ("orig_b64", "rendered_b64")
                }
                for r in sorted(self.results, key=lambda x: x.optical_score)[:15]
            ],
            "measure_scores": [
                {
                    "p": r.part_index,
                    "m": r.measure_number,
                    "s": round(r.optical_score, 1),
                    "susp": r.suspicious,
                    "h": r.hints[:2],
                }
                for r in self.results
            ],
        }


def _img_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _strip_staff_lines(gray: np.ndarray) -> np.ndarray:
    """Devuelve imagen binaria (0..1) con las 5 líneas horizontales del pentagrama eliminadas."""
    ink = (gray < 185).astype(np.float32)
    row_cov = ink.mean(axis=1)
    # Filas con cobertura > 55 % son líneas de pentagrama
    staff_rows = row_cov > 0.55
    cleaned = ink.copy()
    cleaned[staff_rows, :] = 0.0
    return cleaned


def _extract_symbol_mask(
    img: Image.Image,
    *,
    drop_left_px: int = 0,
    drop_left_fraction: float = 0.0,
) -> np.ndarray:
    """Extrae la máscara binaria de símbolos musicales (sin líneas de pentagrama), recortada a su caja de tinta."""
    gray = np.asarray(img.convert("L"))
    # Primero recortar márgenes blancos externos (clave para que el recorte izquierdo sea sobre el pentagrama real)
    any_ink = gray < 210
    all_cols = np.where(any_ink.any(axis=0))[0]
    if len(all_cols) > 10:
        gray = gray[:, int(all_cols[0]) : int(all_cols[-1]) + 1]
    _h, w = gray.shape
    x0 = max(drop_left_px, int(w * drop_left_fraction))
    if x0 >= w - 12:
        x0 = 0
    sub = gray[:, x0:]
    # Quitar las 5 líneas horizontales del pentagrama antes de calcular la caja de tinta de notas/silencios
    sym = _strip_staff_lines(sub)
    # Quitar barras de compás verticales en los bordes extremos (4 px)
    if sym.shape[1] > 14:
        sym[:, :4] = 0.0
        sym[:, -4:] = 0.0

    # Si es un escaneo con trazo muy grueso (tinta > 22%), erosionar 1 px suavemente para igualar a Verovio
    if float(sym.mean()) > 0.16:
        sym_u8 = (sym * 255).astype(np.uint8)
        sym_eroded = np.asarray(Image.fromarray(sym_u8).filter(ImageFilter.MinFilter(3)), dtype=np.float32) / 255.0
        if float(sym_eroded.mean()) > 0.015:
            sym = sym_eroded

    rows = np.where(sym.sum(axis=1) > 1.5)[0]
    cols = np.where(sym.sum(axis=0) > 1.5)[0]
    if len(rows) == 0 or len(cols) == 0:
        return np.zeros((64, 160), dtype=np.float32)

    y0 = max(0, int(rows[0]) - 4)
    y1 = min(sym.shape[0], int(rows[-1]) + 5)
    c0 = max(0, int(cols[0]) - 4)
    c1 = min(sym.shape[1], int(cols[-1]) + 5)
    cropped = sym[y0:y1, c0:c1]
    pil = Image.fromarray((cropped * 255).astype(np.uint8)).resize((160, 64), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.astype(np.float64).ravel()
    b_flat = b.astype(np.float64).ravel()
    a_std = float(np.std(a_flat))
    b_std = float(np.std(b_flat))
    if a_std < 1e-8 or b_std < 1e-8:
        if a_std < 1e-8 and b_std < 1e-8:
            return 1.0
        return 0.0
    corr = float(np.corrcoef(a_flat, b_flat)[0, 1])
    return 0.0 if np.isnan(corr) else corr


def _max_shifted_pearson(a: np.ndarray, b: np.ndarray, max_shift: int = 14) -> float:
    """Correlación de Pearson máxima permitiendo un pequeño desplazamiento horizontal (±max_shift)."""
    best = _pearson(a, b)
    n = len(a)
    for shift in range(-max_shift, max_shift + 1, 2):
        if shift == 0:
            continue
        if shift > 0:
            val = _pearson(a[shift:], b[: n - shift])
        else:
            val = _pearson(a[: n + shift], b[-shift:])
        best = max(best, val)
    return best


def _dtw_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Similitud elástica [0..1] entre dos perfiles 1D usando Dynamic Time Warping normalizado.

    Tolera diferencias de espaciado horizontal entre editoriales (p. ej. notas apretadas a la izquierda
    para hacer hueco a otra voz) manteniendo sensibilidad ante notas perdidas o añadidas.
    """
    # Submuestrear a 40 puntos para que tarde < 0.5 ms por compás
    n = 40
    idx_a = np.linspace(0, len(a) - 1, n).astype(int)
    idx_b = np.linspace(0, len(b) - 1, n).astype(int)
    sa = a[idx_a].astype(np.float64)
    sb = b[idx_b].astype(np.float64)
    sa_max = float(sa.max())
    sb_max = float(sb.max())
    if sa_max < 1e-6 and sb_max < 1e-6:
        return 1.0
    if sa_max < 1e-6 or sb_max < 1e-6:
        return 0.0
    sa = sa / sa_max
    sb = sb / sb_max

    inf = float("inf")
    dp = np.full((n + 1, n + 1), inf, dtype=np.float64)
    dp[0, 0] = 0.0
    band = 10  # ventana Sakoe-Chiba (~25% del ancho del compás)
    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(n, i + band)
        for j in range(j_lo, j_hi + 1):
            cost = abs(sa[i - 1] - sb[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    mean_dist = float(dp[n, n]) / (1.5 * n)
    return max(0.0, min(1.0, 1.0 - mean_dist * 1.4))


def _count_profile_peaks(profile: np.ndarray) -> int:
    """Cuenta picos horizontales (eventos musicales / grupos de notas) en un perfil de tinta suavizado."""
    p_max = float(profile.max())
    if p_max < 15.0:
        return 0
    thr = max(12.0, p_max * 0.25)
    above = profile >= thr
    peaks = 0
    in_peak = False
    for flag in above:
        if flag and not in_peak:
            in_peak = True
            peaks += 1
        elif not flag and in_peak:
            in_peak = False
    return peaks


def compare_measure_images(
    orig_img: Image.Image,
    ren_img: Image.Image,
    *,
    is_whole_rest: bool = False,
    drop_left_px: int = 0,
) -> tuple[float, float, float, float, list[str]]:
    """Calcula `(optical_score, x_dtw, y_corr, ink_sim, hints)` entre el compás original y el renderizado.

    Invariante al grosor de tinta entre escaneos y Verovio:
    - Recorta opcionalmente el prefijo de clave/armadura en el 1er compás de cada sistema (`drop_left_px`).
    - Trata limpiamente los compases de silencio de compás completo.
    - Usa DTW 1D elástico sobre el perfil horizontal (normalizado a [0..1], independiente del grosor de tinta).
    - Compara el perfil vertical `y` (distribución de alturas de notas en el pentagrama).
    - Compara el número de bloques/eventos musicales (evitando falsos positivos por tinta o marcas editoriales).
    """
    orig_bin = _extract_symbol_mask(orig_img, drop_left_px=drop_left_px)
    ren_bin = _extract_symbol_mask(ren_img, drop_left_px=0)
    ink_o = float(orig_bin.mean())
    ink_r = float(ren_bin.mean())
    hints: list[str] = []

    # Caso especial: compás de silencio de compás completo en el MusicXML generado
    if is_whole_rest:
        if ink_o < 0.065:
            return 95.0, 1.0, 1.0, 1.0, []
        hints.append("El original parece contener notas, pero el compás generado es un silencio completo")
        return 18.0, 0.0, 0.0, 0.15, hints

    orig_blur = np.asarray(
        Image.fromarray((orig_bin * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=4.5)),
        dtype=np.float32,
    )
    ren_blur = np.asarray(
        Image.fromarray((ren_bin * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=4.5)),
        dtype=np.float32,
    )

    prof_x_o = orig_blur.mean(axis=0)
    prof_x_r = ren_blur.mean(axis=0)
    x_dtw = _dtw_similarity(prof_x_o, prof_x_r)

    # Perfil vertical elástico (DTW en Y: inmune al desplazamiento vertical entre márgenes del PDF y Verovio)
    prof_y_o = orig_blur.mean(axis=1)
    prof_y_r = ren_blur.mean(axis=1)
    y_dtw = _dtw_similarity(prof_y_o, prof_y_r)
    y_shifted = max(0.0, _max_shifted_pearson(prof_y_o, prof_y_r, max_shift=16))
    y_sim = max(y_dtw, y_shifted)

    peaks_o = _count_profile_peaks(prof_x_o)
    peaks_r = _count_profile_peaks(prof_x_r)
    if max(peaks_o, peaks_r) == 0:
        event_sim = 1.0
    else:
        diff_peaks = abs(peaks_o - peaks_r)
        event_sim = max(0.0, 1.0 - diff_peaks / max(peaks_o, peaks_r))
        # Solo avisar por diferencia de bloques si el DTW horizontal también acusa discrepancia
        if diff_peaks >= 3 and x_dtw < 0.72:
            hints.append(
                f"Posible nota o silencio perdido/añadido (original ~{peaks_o} bloques, generado ~{peaks_r})"
            )

    # Similitud de tinta solo informativa (el grosor de trazo entre escaneo y Verovio varía mucho)
    ink_sim = 1.0 - abs(ink_o - ink_r) / max(ink_o, ink_r, 1e-4)
    ink_sim = max(0.0, min(1.0, ink_sim))
    # Solo avisar por densidad si además el DTW horizontal o vertical es bajo
    ink_ratio = max(ink_o, 1e-4) / max(ink_r, 1e-4)
    if (ink_ratio > 4.5 or ink_ratio < 0.22) and x_dtw < 0.68 and abs(peaks_o - peaks_r) >= 2:
        hints.append("Diferencia notable de contenido musical (posibles acordes o notas omitidas)")

    # Puntuación estructural invariante al grosor de tinta y al desplazamiento vertical
    score = 100.0 * (0.45 * x_dtw + 0.35 * y_sim + 0.20 * event_sim)
    return round(score, 1), round(x_dtw, 3), round(y_sim, 3), round(ink_sim, 3), hints


def _render_single_measure_verovio(
    tk: Any,
    m: stream.Measure,
    active_clef: clef.Clef,
    active_ks: key.KeySignature,
    active_ts: meter.TimeSignature,
    *,
    strip_lyrics: bool = False,
    hide_clef_key: bool = False,
    hide_meter: bool = False,
    hide_dynamics: bool = False,
) -> Image.Image:
    """Renderiza un único compás `music21` a imagen PNG usando Verovio + resvg-py."""
    mini_score = stream.Score()
    mini_part = stream.Part(id="P1")
    m_copy = deepcopy(m)
    m_copy.number = 1

    # Eliminar atributos previos para insertar los vigentes limpios
    for cls in (clef.Clef, key.KeySignature, meter.TimeSignature):
        for el in list(m_copy.getElementsByClass(cls)):
            m_copy.remove(el)
    if strip_lyrics:
        for n in m_copy.recurse().notes:
            n.lyrics = []

    m_copy.insert(0, deepcopy(active_clef))
    m_copy.insert(0, deepcopy(active_ks))
    m_copy.insert(0, deepcopy(active_ts))
    mini_part.append(m_copy)
    mini_score.append(mini_part)

    try:
        xml_bytes = GeneralObjectExporter(mini_score).parse()
    except Exception:  # noqa: BLE001
        try:
            xml_elem = ScoreExporter(mini_score, makeNotation=False).parse()
            xml_bytes = GeneralObjectExporter().xmlToBytes(xml_elem)
        except Exception:  # noqa: BLE001
            return Image.new("RGB", (200, 80), (255, 255, 255))
    xml_str = xml_bytes.decode("utf-8", errors="replace")

    tk.loadData(xml_str)
    svg = tk.renderToSVG(1)
    hidden_selectors: list[str] = []
    if hide_clef_key:
        hidden_selectors.extend([".clef", ".keySig"])
    if hide_meter:
        hidden_selectors.append(".meterSig")
    if hide_dynamics:
        hidden_selectors.append(".dynam")
    if hidden_selectors:
        css = ",".join(hidden_selectors) + "{display:none !important;}"
        svg = svg.replace("</defs>", f"</defs><style>{css}</style>", 1)
    if not svg or "<svg" not in svg:
        return Image.new("RGB", (200, 80), (255, 255, 255))
    try:
        png_bytes = resvg_py.svg_to_bytes(svg_string=svg)
    except (ValueError, RuntimeError):
        return Image.new("RGB", (200, 80), (255, 255, 255))
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    # Recortar márgenes blancos sobrantes para que la tarjeta HTML quede alineada con el original
    arr = np.asarray(rgb.convert("L"))
    ink = arr < 235
    rs = np.where(ink.any(axis=1))[0]
    cs = np.where(ink.any(axis=0))[0]
    if len(rs) > 0 and len(cs) > 0:
        return rgb.crop(
            (
                max(0, int(cs[0]) - 8),
                max(0, int(rs[0]) - 8),
                min(rgb.width, int(cs[-1]) + 9),
                min(rgb.height, int(rs[-1]) + 9),
            )
        )
    return rgb


def _write_visual_diff_html(
    html_path: Path,
    results: list[MeasureVisualResult],
    *,
    title: str,
    threshold: float,
) -> None:
    parts = sorted({r.part_name for r in results})
    suspicious_count = sum(1 for r in results if r.suspicious)
    mean_score = round(sum(r.optical_score for r in results) / len(results), 1) if results else 0.0

    cards_html: list[str] = []
    for idx, r in enumerate(results):
        badge_cls = "bad" if r.optical_score < threshold else ("warn" if r.optical_score < 75 else "ok")
        issues_html = "".join(
            f'<span class="issue">{html.escape(iss)}</span>' for iss in r.audit_issues
        ) + "".join(
            f'<span class="hint">{html.escape(h)}</span>' for h in r.hints
        )
        cards_html.append(
            f"""<article class="card" data-suspicious="{str(r.suspicious).lower()}" data-part="{html.escape(r.part_name)}" data-part-index="{r.part_index}" data-measure="{r.measure_number}" data-score="{r.optical_score}" data-order="{idx}">
  <header>
    <strong>{html.escape(r.part_name)} · Compás {r.measure_number}</strong>
    <span class="badge {badge_cls}">Similitud óptica: {r.optical_score:.1f}%</span>
    <span class="meta">x={r.x_profile_corr:.2f} · 2d={r.sim_2d:.2f} · tinta={r.ink_similarity:.2f}</span>
    {issues_html}
    <span class="card-actions">
      <button type="button" class="btn-edit" onclick="toggleEditor(this)">✎ Corregir compás aquí</button>
      <button type="button" class="btn-muse" onclick="openMuse({r.part_index}, {r.measure_number})">Abrir en MuseEncore ↗</button>
    </span>
  </header>
  <div class="row"><label>Original (PDF)</label><img src="data:image/png;base64,{r.orig_b64}" alt="Original"></div>
  <div class="row"><label>Generado (Verovio)</label><img class="rendered-img" src="data:image/png;base64,{r.rendered_b64}" alt="Generado"></div>
  <div class="editor-box" style="display:none"></div>
</article>"""
        )

    part_options = '<option value="ALL">Todas las partes</option>' + "".join(
        f'<option value="{html.escape(p)}">{html.escape(p)}</option>' for p in parts
    )

    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Comparación óptica — {html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f6f7f9; color: #1f2937; }}
  h1 {{ margin: 0 0 8px; font-size: 1.4rem; }}
  .stats {{ display: flex; gap: 16px; margin-bottom: 14px; font-size: 0.95rem; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 18px; padding: 10px 14px; background: #fff; border-radius: 8px; border: 1px solid #e5e7eb; }}
  select, button, input {{ padding: 5px 9px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; font-size: 0.85rem; }}
  button {{ cursor: pointer; }}
  button.active {{ background: #1d4ed8; color: #fff; border-color: #1d4ed8; }}
  .grid {{ display: flex; flex-direction: column; gap: 14px; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; }}
  .card header {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }}
  .card-actions {{ margin-left: auto; display: none; gap: 6px; align-items: center; }}
  body.has-api .card-actions {{ display: inline-flex; }}
  .btn-edit {{ background: #eff6ff; color: #1d4ed8; border-color: #93c5fd; font-weight: 600; }}
  .btn-edit:hover {{ background: #dbeafe; }}
  .btn-muse {{ background: #f8fafc; color: #334155; }}
  .btn-muse:hover {{ border-color: #1d4ed8; color: #1d4ed8; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .badge.bad {{ background: #fee2e2; color: #991b1b; }}
  .issue {{ background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 6px; font-size: 0.8rem; }}
  .hint {{ background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 6px; font-size: 0.8rem; }}
  .guide-link {{ margin-left: auto; font-size: 0.88rem; color: #1d4ed8; text-decoration: none; font-weight: 600; }}
  .guide-link:hover {{ text-decoration: underline; }}
  .meta {{ color: #6b7280; font-size: 0.82rem; }}
  .row {{ margin-bottom: 6px; }}
  .row label {{ display: block; font-size: 0.78rem; color: #6b7280; margin-bottom: 2px; }}
  .row img {{ max-width: 100%; height: auto; max-height: 150px; border: 1px solid #e5e7eb; background: #fff; }}
  .editor-box {{ margin-top: 10px; padding: 12px; border-radius: 8px; background: #f8fafc; border: 1px solid #bfdbfe; }}
  .ev-table {{ width: 100%; border-collapse: collapse; margin: 8px 0; }}
  .ev-table th, .ev-table td {{ text-align: left; padding: 4px 6px; border-bottom: 1px solid #e2e8f0; font-size: 0.82rem; }}
  .ev-pitch {{ width: 68px; font-family: monospace; text-align: center; }}
  .ev-lyric {{ width: 110px; }}
  .ed-bar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-top: 8px; }}
  .rhythm-ok {{ color: #166534; font-weight: 600; }}
  .rhythm-bad {{ color: #991b1b; font-weight: 600; }}
  .btn-save {{ background: #15803d; color: #fff; border-color: #15803d; font-weight: 600; }}
  .btn-save:hover {{ background: #166534; }}
</style>
</head>
<body>
  <h1>Comparación óptica compás a compás — {html.escape(title)}</h1>
  <div class="stats">
    <span><strong>Compases verificados:</strong> {len(results)}</span>
    <span><strong>Sospechosos:</strong> {suspicious_count}</span>
    <span><strong>Similitud media:</strong> {mean_score:.1f}%</span>
  </div>
  <div class="controls">
    <button id="btnSusp" class="active" onclick="setFilter(true)">Solo sospechosos ({suspicious_count})</button>
    <button id="btnAll" onclick="setFilter(false)">Todos ({len(results)})</button>
    <select id="partSel" onchange="apply()">{part_options}</select>
    <select id="sortSel" onchange="apply()">
      <option value="score">Ordenar: mayor discrepancia primero</option>
      <option value="order">Ordenar: orden de partitura</option>
    </select>
    <a class="guide-link" href="/manual-omr.html#comparador" target="_blank" rel="noopener">¿Cómo leer este informe? (Manual)</a>
  </div>
  <section class="grid" id="grid">
    {"".join(cards_html)}
  </section>
<!-- OSAP_DIFF_CTX -->
<script>
const CTX = window.__OSAP_DIFF_CTX__ || null;
if (CTX && CTX.apiBase) {{
  document.body.classList.add('has-api');
}}
let onlySusp = {str(suspicious_count > 0).lower()};
function setFilter(v) {{
  onlySusp = v;
  document.getElementById('btnSusp').classList.toggle('active', v);
  document.getElementById('btnAll').classList.toggle('active', !v);
  apply();
}}
function apply() {{
  const part = document.getElementById('partSel').value;
  const sortBy = document.getElementById('sortSel').value;
  const grid = document.getElementById('grid');
  const cards = Array.from(grid.querySelectorAll('.card'));
  cards.sort((a, b) => sortBy === 'score'
    ? parseFloat(a.dataset.score) - parseFloat(b.dataset.score)
    : parseInt(a.dataset.order) - parseInt(b.dataset.order));
  cards.forEach(c => {{
    const okSusp = !onlySusp || c.dataset.suspicious === 'true';
    const okPart = part === 'ALL' || c.dataset.part === part;
    c.style.display = (okSusp && okPart) ? '' : 'none';
    grid.appendChild(c);
  }});
}}
setFilter(onlySusp);

const DUR_OPTS = [
  [4.0, 'Redonda (4)'], [3.0, 'Blanca. (3)'], [2.0, 'Blanca (2)'],
  [1.5, 'Negra. (1.5)'], [1.0, 'Negra (1)'], [0.75, 'Corchea. (0.75)'],
  [0.5, 'Corchea (0.5)'], [0.25, 'Semicorchea (0.25)']
];
const CHROM = ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B'];
function shiftPitch(pStr, delta) {{
  const m = String(pStr || 'C4').trim().match(/^([A-Ga-g])([#b-]?)(\\d)$/);
  if (!m) return pStr;
  const map = {{C:0,'C#':1,DB:1,'D-':1,D:2,'D#':3,EB:3,'E-':3,E:4,F:5,'F#':6,GB:6,'G-':6,G:7,'G#':8,AB:8,'A-':8,A:9,'A#':10,BB:10,'B-':10,B:11}};
  const key = (m[1].toUpperCase() + m[2].toUpperCase());
  const semi = map[key];
  if (semi === undefined) return pStr;
  let midi = (parseInt(m[3], 10) + 1) * 12 + semi + delta;
  midi = Math.max(24, Math.min(96, midi));
  return CHROM[midi % 12] + (Math.floor(midi / 12) - 1);
}}
function openMuse(partIdx, measureNo) {{
  if (!CTX || !CTX.museUrl) return;
  const u = CTX.museUrl + '#part=' + partIdx + '&measure=' + measureNo;
  window.open(u, '_blank', 'noopener');
}}
async function toggleEditor(btn) {{
  if (!CTX || !CTX.apiBase) return;
  const card = btn.closest('.card');
  const box = card.querySelector('.editor-box');
  if (box.style.display !== 'none') {{
    box.style.display = 'none';
    return;
  }}
  box.style.display = 'block';
  box.innerHTML = '<span class="meta">Cargando notas del compás…</span>';
  const pIdx = parseInt(card.dataset.partIndex, 10);
  const mNo = parseInt(card.dataset.measure, 10);
  const qs = 'part_index=' + pIdx + '&measure_number=' + mNo + (CTX.viewToken ? '&vt=' + encodeURIComponent(CTX.viewToken) : '');
  try {{
    const res = await fetch(CTX.apiBase + '/measure?' + qs);
    const json = await res.json();
    if (!res.ok) throw new Error(json?.error?.message || json?.detail || 'Error al cargar compás');
    const data = json.data || json;
    renderEditor(card, box, data);
  }} catch (err) {{
    box.innerHTML = '<span class="rhythm-bad">' + (err.message || err) + '</span>';
  }}
}}
function renderEditor(card, box, data) {{
  const state = {{ expected: data.expected_ql || 4, ts: data.time_signature || '4/4', events: data.events || [] }};
  function draw() {{
    const sum = state.events.reduce((a, e) => a + (parseFloat(e.duration_ql) || 0), 0);
    const ok = Math.abs(sum - state.expected) <= 0.02;
    const rows = state.events.map((ev, i) => {{
      const durHtml = DUR_OPTS.map(([v, lbl]) =>
        '<option value="' + v + '"' + (Math.abs(v - ev.duration_ql) < 0.01 ? ' selected' : '') + '>' + lbl + '</option>'
      ).join('') + (DUR_OPTS.some(([v]) => Math.abs(v - ev.duration_ql) < 0.01) ? '' : '<option value="' + ev.duration_ql + '" selected>' + ev.duration_ql + '</option>');
      const isRest = ev.kind === 'rest';
      return '<tr>' +
        '<td>' + (i + 1) + '</td>' +
        '<td><select data-i="' + i + '" data-f="kind">' +
          '<option value="note"' + (ev.kind === 'note' ? ' selected' : '') + '>Nota</option>' +
          '<option value="rest"' + (isRest ? ' selected' : '') + '>Silencio</option>' +
          (ev.kind === 'chord' ? '<option value="chord" selected>Acorde</option>' : '') +
        '</select></td>' +
        '<td>' + (isRest ? '<span class="meta">—</span>' :
          '<button type="button" data-i="' + i + '" data-shift="-1">▼</button> ' +
          '<input class="ev-pitch" data-i="' + i + '" data-f="pitch" value="' + (ev.pitch || 'C4') + '"> ' +
          '<button type="button" data-i="' + i + '" data-shift="1">▲</button>') + '</td>' +
        '<td><select data-i="' + i + '" data-f="duration_ql">' + durHtml + '</select></td>' +
        '<td>' + (isRest ? '' : '<input class="ev-lyric" data-i="' + i + '" data-f="lyric" value="' + (ev.lyric || '').replace(/"/g, '&quot;') + '" placeholder="sílaba">') + '</td>' +
        '<td><button type="button" data-add="' + i + '" title="Añadir después">+</button> <button type="button" data-del="' + i + '" title="Eliminar">×</button></td>' +
      '</tr>';
    }}).join('');
    box.innerHTML =
      '<div style="font-size:0.84rem;margin-bottom:4px;"><strong>Corrector rápido — ' + data.part_name + ' · Compás ' + data.measure_number + '</strong> (compás ' + state.ts + ')</div>' +
      '<table class="ev-table"><thead><tr><th>#</th><th>Tipo</th><th>Altura (ej. F#4, Bb4)</th><th>Duración</th><th>Letra</th><th>Acciones</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<div class="ed-bar">' +
        '<span class="' + (ok ? 'rhythm-ok' : 'rhythm-bad') + '">Duración: ' + sum.toFixed(2) + ' / ' + state.expected.toFixed(2) + ' negras ' + (ok ? '✓' : '⚠') + '</span>' +
        '<div><button type="button" class="btn-add-end">+ Añadir nota</button> <button type="button" class="btn-save">Guardar corrección y actualizar vista</button></div>' +
      '</div><div class="ed-msg" style="margin-top:6px;font-size:0.82rem;"></div>';

    box.querySelectorAll('select[data-f], input[data-f]').forEach(el => {{
      el.addEventListener('change', () => {{
        const i = parseInt(el.dataset.i, 10);
        const f = el.dataset.f;
        if (f === 'duration_ql') state.events[i][f] = parseFloat(el.value);
        else state.events[i][f] = el.value;
        if (f === 'kind' && el.value === 'note' && !state.events[i].pitch) state.events[i].pitch = 'C4';
        draw();
      }});
    }});
    box.querySelectorAll('button[data-shift]').forEach(b => {{
      b.addEventListener('click', () => {{
        const i = parseInt(b.dataset.i, 10);
        state.events[i].pitch = shiftPitch(state.events[i].pitch, parseInt(b.dataset.shift, 10));
        draw();
      }});
    }});
    box.querySelectorAll('button[data-add]').forEach(b => {{
      b.addEventListener('click', () => {{
        const i = parseInt(b.dataset.add, 10);
        state.events.splice(i + 1, 0, {{ kind: 'note', pitch: state.events[i]?.pitch || 'C4', duration_ql: 0.5, lyric: '' }});
        draw();
      }});
    }});
    box.querySelectorAll('button[data-del]').forEach(b => {{
      b.addEventListener('click', () => {{
        const i = parseInt(b.dataset.del, 10);
        state.events.splice(i, 1);
        draw();
      }});
    }});
    box.querySelector('.btn-add-end').addEventListener('click', () => {{
      state.events.push({{ kind: 'note', pitch: 'C4', duration_ql: 1.0, lyric: '' }});
      draw();
    }});
    box.querySelector('.btn-save').addEventListener('click', async () => {{
      const msg = box.querySelector('.ed-msg');
      msg.textContent = 'Guardando y renderizando compás con Verovio…';
      const qs = CTX.viewToken ? '?vt=' + encodeURIComponent(CTX.viewToken) : '';
      try {{
        const res = await fetch(CTX.apiBase + '/measure' + qs, {{
          method: 'PATCH',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            part_index: parseInt(card.dataset.partIndex, 10),
            measure_number: parseInt(card.dataset.measure, 10),
            events: state.events
          }})
        }});
        const json = await res.json();
        if (!res.ok) throw new Error(json?.error?.message || json?.detail || 'Error al guardar');
        const out = json.data || json;
        if (out.rendered_b64) {{
          card.querySelector('.rendered-img').src = 'data:image/png;base64,' + out.rendered_b64;
        }}
        card.dataset.suspicious = 'false';
        const badge = card.querySelector('.badge');
        if (badge) {{ badge.className = 'badge ok'; badge.textContent = '✓ Corregido (' + out.actual_ql + '/' + out.expected_ql + ')'; }}
        msg.innerHTML = '<span class="rhythm-ok">✓ Compás guardado en la partitura. Las descargas (MusicXML, PDF y MuseEncore) ya incluyen este cambio.</span>';
      }} catch (err) {{
        msg.innerHTML = '<span class="rhythm-bad">' + (err.message || err) + '</span>';
      }}
    }});
  }}
  draw();
}}
</script>
</body>
</html>"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(page, encoding="utf-8")


def run_visual_verification(
    xml_path: Path,
    measure_refs: list[MeasureVisualRef],
    audit_report: AuditReport,
    out_html: Path,
    *,
    extra_warnings: list[tuple[str, int, str]] | None = None,
    suspicious_threshold: float = 48.0,
) -> VisualVerifySummary:
    """Compara ópticamente cada compás del PDF original contra su renderizado Verovio."""
    import verovio

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit(False)
    res_dir = Path(verovio.__file__).resolve().parent / "data"
    if res_dir.is_dir():
        tk.setResourcePath(str(res_dir))
    tk.setOptions(
        {
            "adjustPageHeight": True,
            "pageWidth": 900,
            "pageMarginTop": 10,
            "pageMarginBottom": 10,
            "pageMarginLeft": 10,
            "pageMarginRight": 10,
            "scale": 45,
            "footer": "none",
            "header": "none",
        }
    )

    score = converter.parse(str(xml_path))
    parts = list(score.parts) if hasattr(score, "parts") else [score]

    # Indexar compases y estado activo (clave, armadura, compás) por (part_idx, measure_number)
    measure_lookup: dict[tuple[int, int], tuple[stream.Measure, clef.Clef, key.KeySignature, meter.TimeSignature]] = {}
    for p_idx, part in enumerate(parts, start=1):
        cur_clef: clef.Clef = clef.TrebleClef()
        cur_ks: key.KeySignature = key.KeySignature(0)
        cur_ts: meter.TimeSignature = meter.TimeSignature("4/4")
        for m in part.getElementsByClass(stream.Measure):
            for c in m.getElementsByClass(clef.Clef):
                cur_clef = c
            for ks in m.getElementsByClass(key.KeySignature):
                cur_ks = ks
            for ts in m.getElementsByClass(meter.TimeSignature):
                cur_ts = ts
            measure_lookup[(p_idx, int(m.number))] = (m, cur_clef, cur_ks, cur_ts)

    # Indexar incidencias de auditoría por (part_idx, measure_number) y avisos musicales por (part_name, measure_number)
    issues_map: dict[tuple[int, int], list[str]] = {}
    for iss in audit_report.issues:
        issues_map.setdefault((iss.part_index, iss.measure_number), []).append(f"{iss.kind}: {iss.detail}")
    extra_map: dict[tuple[str, int], list[str]] = {}
    for pname, m_num, msg in extra_warnings or []:
        extra_map.setdefault((pname, m_num), []).append(msg)

    page_cache: dict[Path, Image.Image] = {}
    results: list[MeasureVisualResult] = []

    # Detectar el primer compás de cada sistema (para saltar la clave + armadura del PDF original al comparar)
    min_x0_by_row: dict[tuple[Path, int, int], int] = {}
    for ref in measure_refs:
        row_key = (ref.page_image_path, ref.part_index, round(ref.y_top / 10))
        prev = min_x0_by_row.get(row_key)
        if prev is None or ref.x0 < prev:
            min_x0_by_row[row_key] = ref.x0

    for ref in measure_refs:
        entry = measure_lookup.get((ref.part_index, ref.measure_number))
        if entry is None or not ref.page_image_path.is_file():
            continue
        m_obj, cur_clef, cur_ks, cur_ts = entry

        if ref.page_image_path not in page_cache:
            page_cache[ref.page_image_path] = Image.open(ref.page_image_path).convert("RGB")
        page_img = page_cache[ref.page_image_path]
        pw, ph = page_img.size

        # Banda musical estricta para comparación (evita letras abajo y textos/dinámicas arriba)
        pad_y = round(ref.line_spacing * 1.15)
        y0 = max(0, ref.y_top - pad_y)
        y1 = min(ph, ref.y_bottom + pad_y)
        x0 = max(0, ref.x0 - 4)
        x1 = min(pw, ref.x1 + 4)
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            continue
        orig_crop = page_img.crop((x0, y0, x1, y1))

        row_key = (ref.page_image_path, ref.part_index, round(ref.y_top / 10))
        is_first_in_system = abs(ref.x0 - min_x0_by_row.get(row_key, ref.x0)) <= 12
        sharps_cnt = abs(int(cur_ks.sharps)) if cur_ks is not None else 0
        # Si es el 1er compás del sistema en el PDF, saltar clave (~4.2 sp) + armadura (~1.1 sp × alteraciones)
        # y compás inicial (~2.5 sp si es compás 0 o 1) para alinear con Verovio (que oculta clave/armadura)
        drop_left_px = 0
        if is_first_in_system:
            meter_sp = 2.5 if ref.measure_number <= 1 else 0.0
            drop_left_px = round(ref.line_spacing * (4.2 + 1.1 * sharps_cnt + meter_sp))

        # Renderizar para comparación (sin letra, dinámicas ni clave/armadura/compás salvo cambio real)
        # y para vista HTML (mostrando el compás SOLO si hay cambio real de compás en este compás).
        has_explicit_meter = m_obj.timeSignature is not None
        ren_music = _render_single_measure_verovio(
            tk,
            m_obj,
            cur_clef,
            cur_ks,
            cur_ts,
            strip_lyrics=True,
            hide_clef_key=True,
            hide_meter=not has_explicit_meter,
            hide_dynamics=True,
        )
        ren_display = _render_single_measure_verovio(
            tk,
            m_obj,
            cur_clef,
            cur_ks,
            cur_ts,
            strip_lyrics=False,
            hide_clef_key=True,
            hide_meter=not has_explicit_meter,
            hide_dynamics=False,
        )

        is_whole_rest = len(list(m_obj.recurse().notes)) == 0
        opt_score, x_corr, sim_2d, ink_sim, hints = compare_measure_images(
            orig_crop, ren_music, is_whole_rest=is_whole_rest, drop_left_px=drop_left_px
        )
        m_issues = issues_map.get((ref.part_index, ref.measure_number), [])
        m_extra = extra_map.get((ref.part_name, ref.measure_number), [])
        hints = [*m_extra, *hints]
        # Marcar solo si tiene incidencia rítmica real, aviso musical homofónico o baja similitud óptica
        has_rhythm_issue = any(
            iss.startswith(("duration_short", "duration_long", "empty_measure")) for iss in m_issues
        )
        is_suspicious = (opt_score < suspicious_threshold) or has_rhythm_issue or bool(m_extra)

        # Para la vista HTML, mostrar algo más de margen inferior en voces para ver también la letra original
        disp_y1 = min(ph, ref.y_bottom + round(ref.line_spacing * 4.2))
        orig_disp = page_img.crop((x0, y0, x1, disp_y1))

        results.append(
            MeasureVisualResult(
                part_index=ref.part_index,
                part_name=ref.part_name,
                measure_number=ref.measure_number,
                optical_score=opt_score,
                x_profile_corr=x_corr,
                sim_2d=sim_2d,
                ink_similarity=ink_sim,
                suspicious=is_suspicious,
                audit_issues=m_issues,
                hints=hints,
                orig_b64=_img_to_b64_png(orig_disp),
                rendered_b64=_img_to_b64_png(ren_display),
            )
        )

    _write_visual_diff_html(out_html, results, title=xml_path.stem, threshold=suspicious_threshold)
    susp_count = sum(1 for r in results if r.suspicious)
    mean_score = round(sum(r.optical_score for r in results) / len(results), 1) if results else 0.0
    return VisualVerifySummary(
        html_path=out_html,
        checked_measures=len(results),
        suspicious_measures=susp_count,
        mean_optical_score=mean_score,
        results=results,
    )


@dataclass
class OpticalRepairSummary:
    checked: int
    repaired: int
    mean_gain_pct: float
    details: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "repaired": self.repaired,
            "mean_gain_pct": self.mean_gain_pct,
            "details": self.details[:20],
        }


def _generate_measure_hypotheses(m_obj: stream.Measure) -> list[tuple[str, stream.Measure]]:
    """Genera hipótesis musicales acotadas para reparar un compás sospechoso (válido en PDF digital y escaneo)."""
    from copy import deepcopy
    from music21 import note as m21_note

    notes = [el for el in m_obj.recurse().notes if isinstance(el, m21_note.Note)]
    if not notes:
        return []

    bar_ql = float(m_obj.barDuration.quarterLength) if getattr(m_obj, "barDuration", None) else 4.0
    act_ql = float(m_obj.duration.quarterLength)
    cands: list[tuple[str, stream.Measure]] = []

    # 1. Transposición ±1 octava del compás completo (clave o línea adicional mal leída)
    for shift, lbl in ((-12, "octave_down"), (12, "octave_up")):
        m_copy = deepcopy(m_obj)
        ok_range = True
        for n in m_copy.recurse().notes:
            if isinstance(n, m21_note.Note):
                nv = int(n.pitch.midi) + shift
                if not (36 <= nv <= 88):
                    ok_range = False
                    break
                n.pitch.midi = nv
        if ok_range:
            cands.append((lbl, m_copy))

    # 2. Reparar nota outlier aislada (±12 semitonos si salta >= 10 st respecto a la mediana del compás)
    if len(notes) >= 2:
        med_midi = sorted(int(n.pitch.midi) for n in notes)[len(notes) // 2]
        outlier_idx = max(range(len(notes)), key=lambda i: abs(int(notes[i].pitch.midi) - med_midi))
        if abs(int(notes[outlier_idx].pitch.midi) - med_midi) >= 10:
            for shift, lbl in ((-12, "outlier_octave_down"), (12, "outlier_octave_up")):
                m_copy = deepcopy(m_obj)
                c_notes = [el for el in m_copy.recurse().notes if isinstance(el, m21_note.Note)]
                if outlier_idx < len(c_notes):
                    nv = int(c_notes[outlier_idx].pitch.midi) + shift
                    if 36 <= nv <= 88 and abs(nv - med_midi) < abs(int(notes[outlier_idx].pitch.midi) - med_midi):
                        c_notes[outlier_idx].pitch.midi = nv
                        cands.append((lbl, m_copy))

    # 3. Escala rítmica ×2 o ÷2 cuando el OMR leyó corcheas como negras (con o sin silencio de relleno al final)
    if bar_ql > 0 and act_ql > 0:
        all_items = list(m_obj.notesAndRests)
        # Detectar si hay silencios finales añadidos de relleno (p. ej. music21 al guardar MusicXML)
        last_note_pos = max((i for i, el in enumerate(all_items) if not isinstance(el, m21_note.Rest)), default=-1)
        trailing_rests = all_items[last_note_pos + 1 :] if last_note_pos >= 0 else []
        trailing_rest_ql = sum(float(r.duration.quarterLength) for r in trailing_rests)
        effective_ql = act_ql - trailing_rest_ql if trailing_rests else act_ql

        ratio_eff = effective_ql / bar_ql
        ratio_full = act_ql / bar_ql
        scale_factor: float | None = None
        lbl_scale = ""
        drop_trailing = False
        if 0.42 <= ratio_eff <= 0.62:
            scale_factor, lbl_scale, drop_trailing = 2.0, "duration_x2", bool(trailing_rests)
        elif 1.75 <= ratio_full <= 2.25:
            scale_factor, lbl_scale, drop_trailing = 0.5, "duration_div2", False

        if scale_factor is not None:
            m_copy = deepcopy(m_obj)
            items = list(m_copy.notesAndRests)
            cut_idx = (
                max((i for i, el in enumerate(items) if not isinstance(el, m21_note.Rest)), default=-1) + 1
                if drop_trailing
                else len(items)
            )
            for idx_el, el in enumerate(items):
                old_off = float(el.offset)
                old_ql = float(el.duration.quarterLength)
                m_copy.remove(el)
                if idx_el >= cut_idx:
                    continue
                el.duration.quarterLength = max(0.125, old_ql * scale_factor)
                if hasattr(el, "beams") and el.beams is not None:
                    el.beams.beamsList = []
                m_copy.insert(old_off * scale_factor, el)
            if float(m_copy.highestTime) <= bar_ql + 0.05:
                cands.append((lbl_scale, m_copy))

    return cands


def repair_suspicious_measures_via_optical_diff(
    xml_path: Path,
    measure_refs: list[MeasureVisualRef],
    *,
    trigger_threshold: float = 62.0,
    min_gain: float = 4.0,
    max_repairs: int = 16,
) -> OpticalRepairSummary:
    """Auto-reparación en lazo cerrado: prueba hipótesis musicales y solo acepta si mejora el Diff óptico.

    Funciona exactamente igual sobre PDFs digitales, escaneos antiguos o imágenes, porque usa
    el recorte real del PDF como oráculo objetivo contra el render Verovio de cada hipótesis.
    """
    import verovio

    if not xml_path.is_file() or not measure_refs:
        return OpticalRepairSummary(checked=0, repaired=0, mean_gain_pct=0.0, details=[])

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit(False)
    res_dir = Path(verovio.__file__).resolve().parent / "data"
    if res_dir.is_dir():
        tk.setResourcePath(str(res_dir))
    tk.setOptions(
        {
            "adjustPageHeight": True,
            "pageWidth": 900,
            "pageMarginTop": 10,
            "pageMarginBottom": 10,
            "pageMarginLeft": 10,
            "pageMarginRight": 10,
            "scale": 45,
            "footer": "none",
            "header": "none",
        }
    )

    score = converter.parse(str(xml_path))
    parts = list(score.parts) if hasattr(score, "parts") else [score]

    measure_lookup: dict[tuple[int, int], tuple[stream.Part, stream.Measure, clef.Clef, key.KeySignature, meter.TimeSignature]] = {}
    for p_idx, part in enumerate(parts, start=1):
        cur_clef: clef.Clef = clef.TrebleClef()
        cur_ks: key.KeySignature = key.KeySignature(0)
        cur_ts: meter.TimeSignature = meter.TimeSignature("4/4")
        for m in part.getElementsByClass(stream.Measure):
            for c in m.getElementsByClass(clef.Clef):
                cur_clef = c
            for ks in m.getElementsByClass(key.KeySignature):
                cur_ks = ks
            for ts in m.getElementsByClass(meter.TimeSignature):
                cur_ts = ts
            measure_lookup[(p_idx, int(m.number))] = (part, m, cur_clef, cur_ks, cur_ts)

    min_x0_by_row: dict[tuple[Path, int, int], int] = {}
    for ref in measure_refs:
        row_key = (ref.page_image_path, ref.part_index, round(ref.y_top / 10))
        prev = min_x0_by_row.get(row_key)
        if prev is None or ref.x0 < prev:
            min_x0_by_row[row_key] = ref.x0

    page_cache: dict[Path, Image.Image] = {}
    checked = 0
    repaired = 0
    gains: list[float] = []
    details: list[dict[str, Any]] = []

    for ref in measure_refs:
        if repaired >= max_repairs:
            break
        entry = measure_lookup.get((ref.part_index, ref.measure_number))
        if entry is None or not ref.page_image_path.is_file():
            continue
        part_obj, m_obj, cur_clef, cur_ks, cur_ts = entry
        if len(list(m_obj.recurse().notes)) == 0:
            continue

        if ref.page_image_path not in page_cache:
            page_cache[ref.page_image_path] = Image.open(ref.page_image_path).convert("RGB")
        page_img = page_cache[ref.page_image_path]
        pw, ph = page_img.size
        pad_y = round(ref.line_spacing * 1.15)
        y0, y1 = max(0, ref.y_top - pad_y), min(ph, ref.y_bottom + pad_y)
        x0, x1 = max(0, ref.x0 - 4), min(pw, ref.x1 + 4)
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            continue
        orig_crop = page_img.crop((x0, y0, x1, y1))

        row_key = (ref.page_image_path, ref.part_index, round(ref.y_top / 10))
        is_first = abs(ref.x0 - min_x0_by_row.get(row_key, ref.x0)) <= 12
        sharps_cnt = abs(int(cur_ks.sharps)) if cur_ks is not None else 0
        drop_left_px = round(ref.line_spacing * (4.2 + 1.1 * sharps_cnt + (2.5 if ref.measure_number <= 1 else 0.0))) if is_first else 0

        has_explicit_meter = m_obj.timeSignature is not None
        base_img = _render_single_measure_verovio(
            tk, m_obj, cur_clef, cur_ks, cur_ts,
            strip_lyrics=True, hide_clef_key=True, hide_meter=not has_explicit_meter, hide_dynamics=True,
        )
        base_score, _, _, _, _ = compare_measure_images(orig_crop, base_img, is_whole_rest=False, drop_left_px=drop_left_px)
        checked += 1

        bar_ql = float(m_obj.barDuration.quarterLength) if getattr(m_obj, "barDuration", None) else 4.0
        base_rhythm_err = abs(float(m_obj.duration.quarterLength) - bar_ql)
        if base_score >= trigger_threshold and base_rhythm_err <= 0.12:
            continue

        best_score = base_score
        best_cand: tuple[str, stream.Measure] | None = None
        for hyp_name, hyp_m in _generate_measure_hypotheses(m_obj):
            hyp_rhythm_err = abs(float(hyp_m.duration.quarterLength) - bar_ql)
            if hyp_rhythm_err > base_rhythm_err + 0.05:
                continue
            hyp_img = _render_single_measure_verovio(
                tk, hyp_m, cur_clef, cur_ks, cur_ts,
                strip_lyrics=True, hide_clef_key=True, hide_meter=not has_explicit_meter, hide_dynamics=True,
            )
            hyp_score, _, _, _, _ = compare_measure_images(
                orig_crop, hyp_img, is_whole_rest=False, drop_left_px=drop_left_px
            )
            if hyp_score > best_score:
                best_score = hyp_score
                best_cand = (hyp_name, hyp_m)

        if best_cand is not None and (best_score - base_score) >= min_gain:
            hyp_name, hyp_m = best_cand
            part_obj.replace(m_obj, hyp_m)
            repaired += 1
            gain = round(best_score - base_score, 1)
            gains.append(gain)
            details.append(
                {
                    "part": ref.part_name,
                    "measure": ref.measure_number,
                    "hypothesis": hyp_name,
                    "before": round(base_score, 1),
                    "after": round(best_score, 1),
                    "gain": gain,
                }
            )

    if repaired > 0:
        try:
            score.write("musicxml", fp=str(xml_path))
        except Exception:  # noqa: BLE001
            score.write("musicxml", fp=str(xml_path), makeNotation=False)

    mean_gain = round(sum(gains) / len(gains), 1) if gains else 0.0
    return OpticalRepairSummary(checked=checked, repaired=repaired, mean_gain_pct=mean_gain, details=details)
