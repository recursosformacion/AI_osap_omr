"""Mapa de confianza por compás y cuerda en 3 ejes independientes (óptico, rítmico, armónico).

Combina:
1. Eje óptico: puntuación de similitud contra el PDF original (`visual_verify.py`).
2. Eje rítmico: auditoría de duraciones y compases completos (`postprocess.audit_musicxml`).
3. Eje armónico/melódico: tesituras por cuerda, saltos, armonía sobre voces activas y letra (`score_review.py`).

Clasifica cada `(voz, compás)` en `green` (🟢), `yellow` (🟡) o `red` (🔴), manteniendo
visible qué eje exacto disparó cada aviso para que el músico pueda saltar directamente al
siguiente compás sospechoso.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from music21 import converter, stream

from osap_omr.postprocess import audit_musicxml
from osap_omr.score_review import review_musicxml

_LEVEL_RANK = {"green": 0, "yellow": 1, "red": 2}


def _worst_level(*levels: str | None) -> str:
    best = "green"
    for lv in levels:
        if lv and _LEVEL_RANK.get(lv, 0) > _LEVEL_RANK[best]:
            best = lv
    return best


def _optical_level(score: float | None, suspicious: bool = False) -> str | None:
    if score is None:
        return None
    if suspicious or score < 48.0:
        return "red"
    if score < 70.0:
        return "yellow"
    return "green"


def build_confidence_map(
    xml_path: Path,
    *,
    visual_verification: dict[str, Any] | None = None,
    classical_counterpoint: bool = False,
) -> dict[str, Any]:
    """Construye el mapa de confianza 🟢/🟡/🔴 por `(parte, compás)` en 3 ejes."""
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts) if hasattr(score, "parts") else [score]

    audit = audit_musicxml(xml_path)
    review = review_musicxml(xml_path, classical_counterpoint=classical_counterpoint)

    # 1. Indexar eje óptico desde visual_verification (measure_scores completo o worst_measures legado)
    opt_by_key: dict[tuple[int, int], tuple[float, bool, list[str]]] = {}
    if isinstance(visual_verification, dict):
        for item in visual_verification.get("measure_scores") or []:
            k = (int(item.get("p", 0)), int(item.get("m", 0)))
            opt_by_key[k] = (
                float(item.get("s", 0.0)),
                bool(item.get("susp", False)),
                [str(h) for h in (item.get("h") or [])],
            )
        if not opt_by_key:
            for item in visual_verification.get("worst_measures") or []:
                k = (int(item.get("part_index", 0)), int(item.get("measure_number", 0)))
                opt_by_key[k] = (
                    float(item.get("optical_score", 0.0)),
                    bool(item.get("suspicious", False)),
                    [str(h) for h in (item.get("hints") or [])[:2]],
                )
    has_optical = bool(opt_by_key) or bool(
        isinstance(visual_verification, dict) and int(visual_verification.get("checked_measures", 0) or 0) > 0
    )
    fallback_opt_mean = (
        float(visual_verification.get("mean_optical_score", 80.0))
        if isinstance(visual_verification, dict) and has_optical
        else None
    )

    # 2. Indexar eje rítmico por (part_index, measure_number)
    rhythm_issues: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for iss in audit.issues:
        k = (int(iss.part_index), int(iss.measure_number))
        sev = "red" if iss.kind in ("duration_short", "duration_long", "empty_measure") else "yellow"
        rhythm_issues.setdefault(k, []).append((sev, f"Ritmo: {iss.detail}"))

    # 3. Indexar eje armónico/melódico desde score_review por (part_name, measure)
    part_name_to_idx: dict[str, int] = {}
    for p_idx, p in enumerate(parts, start=1):
        pname = str(p.partName or f"Parte {p_idx}")
        part_name_to_idx[pname] = p_idx
        part_name_to_idx[pname.lower()] = p_idx

    harm_issues: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for f in review.get("findings") or []:
        f_part = str(f.get("part") or "")
        f_meas = int(f.get("measure") or 0)
        f_sev = "red" if f.get("severity") == "error" else "yellow"
        f_msg = f"{f.get('title', '')}: {f.get('detail', '')}".strip(": ")
        if f_meas <= 0:
            continue
        p_idx = part_name_to_idx.get(f_part) or part_name_to_idx.get(f_part.lower())
        if p_idx is not None:
            harm_issues.setdefault((p_idx, f_meas), []).append((f_sev, f_msg))
        else:
            # Hallazgo armónico global (p. ej. "Coro / Armonía"): marcar en la parte 1 para navegación
            harm_issues.setdefault((1, f_meas), []).append((f_sev, f_msg))

    measures_out: list[dict[str, Any]] = []
    parts_summary: list[dict[str, Any]] = []
    counts = {"green": 0, "yellow": 0, "red": 0, "total": 0}
    axes = {
        "optical": {"green": 0, "yellow": 0, "red": 0, "available": has_optical},
        "rhythm": {"green": 0, "yellow": 0, "red": 0},
        "harmonic": {"green": 0, "yellow": 0, "red": 0},
    }

    for p_idx, p in enumerate(parts, start=1):
        pname = str(p.partName or f"Parte {p_idx}")
        p_counts = {"green": 0, "yellow": 0, "red": 0}

        for m_i, m in enumerate(p.getElementsByClass(stream.Measure)):
            m_num = int(m.number) if isinstance(m.number, int) else m_i + 1
            k = (p_idx, m_num)
            reasons: list[str] = []

            # Eje óptico
            opt_entry = opt_by_key.get(k)
            if opt_entry is not None:
                opt_score, opt_susp, opt_hints = opt_entry
                opt_lv = _optical_level(opt_score, opt_susp)
                if opt_lv != "green":
                    reasons.append(f"Óptico ({opt_score:.0f}%): " + (opt_hints[0] if opt_hints else "baja similitud con PDF"))
            elif has_optical and fallback_opt_mean is not None:
                opt_score = fallback_opt_mean
                opt_lv = "green"
            else:
                opt_score = None
                opt_lv = None

            # Eje rítmico
            r_list = rhythm_issues.get(k, [])
            rhy_lv = "green"
            for sev, msg in r_list:
                rhy_lv = _worst_level(rhy_lv, sev)
                reasons.append(msg)

            # Eje armónico/melódico
            h_list = harm_issues.get(k, [])
            harm_lv = "green"
            for sev, msg in h_list:
                harm_lv = _worst_level(harm_lv, sev)
                reasons.append(msg)

            overall = _worst_level(opt_lv, rhy_lv, harm_lv)
            counts[overall] += 1
            counts["total"] += 1
            p_counts[overall] += 1
            if opt_lv is not None:
                axes["optical"][opt_lv] += 1
            axes["rhythm"][rhy_lv] += 1
            axes["harmonic"][harm_lv] += 1

            measures_out.append(
                {
                    "part_index": p_idx,
                    "part_name": pname,
                    "measure": m_num,
                    "level": overall,
                    "optical": opt_lv,
                    "optical_score": round(opt_score, 1) if opt_score is not None else None,
                    "rhythm": rhy_lv,
                    "harmonic": harm_lv,
                    "reasons": reasons[:4],
                }
            )

        parts_summary.append(
            {
                "part_index": p_idx,
                "part_name": pname,
                **p_counts,
            }
        )

    return {
        "parts": parts_summary,
        "counts": counts,
        "axes_summary": axes,
        "measures": measures_out,
    }
