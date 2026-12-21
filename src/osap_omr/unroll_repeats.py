"""Desplegado lineal de repeticiones musicales (`|: :|`, casillas 1ª/2ª, D.C./D.S. al Fine/Coda).

Genera un MusicXML «entero» (sin saltos, compases correlativos 1..M) listo para leer,
estudiar, imprimir en PDF o reproducir de principio a fin en MuseEncore.
"""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from music21 import bar, clef, converter, expressions, key, layout, meter, repeat, spanner, stream

_RE_FINE = re.compile(r"\bfine\b", re.IGNORECASE)
_RE_DC = re.compile(r"\b(d\.?\s*c\.?|da\s+capo)\b", re.IGNORECASE)
_RE_DS = re.compile(r"\b(d\.?\s*s\.?|dal\s+segno)\b", re.IGNORECASE)
_RE_AL_FINE = re.compile(r"\bal\s+fine\b", re.IGNORECASE)
_RE_AL_CODA = re.compile(r"\bal\s+coda\b", re.IGNORECASE)
_RE_TO_CODA = re.compile(r"\b(to\s+coda|a\s+la\s+coda)\b", re.IGNORECASE)
_RE_NO_REPEAT = re.compile(r"(sense\s+repeticions|senza\s+ripetizioni|sin\s+repeticiones|no\s+repeats)", re.IGNORECASE)


@dataclass
class UnrollSummary:
    original_measures: int
    expanded_measures: int
    repeats_found: int
    voltas_found: int
    has_da_capo: bool
    has_dal_segno: bool
    changed: bool
    method: str  # "deterministic" | "music21" | "unchanged"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_structure(score: stream.Score) -> dict[str, Any]:
    """Extrae por consenso entre todas las partes las marcas de repetición, casillas y D.C./D.S."""
    parts = list(score.parts)
    if not parts:
        return {"n_measures": 0}

    n_measures = max(len(list(p.getElementsByClass(stream.Measure))) for p in parts)
    if n_measures == 0:
        return {"n_measures": 0}

    start_votes: Counter[int] = Counter()
    end_votes: Counter[int] = Counter()
    volta_votes: dict[int, Counter[int]] = {}  # m_idx -> Counter(ending_number)
    fine_votes: Counter[int] = Counter()
    segno_votes: Counter[int] = Counter()
    dc_votes: Counter[int] = Counter()
    ds_votes: Counter[int] = Counter()
    to_coda_votes: Counter[int] = Counter()
    coda_votes: Counter[int] = Counter()
    dc_al_fine = False
    ds_al_fine = False
    ds_al_coda = False
    no_repeat_on_dc = True  # Por convención clásica, D.C./D.S. no repite salvo indicación

    for p in parts:
        ms = list(p.getElementsByClass(stream.Measure))
        m_id_to_idx = {id(m): i for i, m in enumerate(ms)}

        # 1. Spanners de casillas (RepeatBracket / Volta)
        for rb in p.getElementsByClass(spanner.RepeatBracket):
            num_str = str(getattr(rb, "number", "") or "")
            nums = [int(x) for x in re.findall(r"\d+", num_str)]
            if not nums:
                continue
            for sp_el in rb.getSpannedElements():
                idx = m_id_to_idx.get(id(sp_el))
                if idx is not None:
                    for num in nums:
                        volta_votes.setdefault(idx, Counter())[num] += 1

        # 2. Barras de repetición y marcas por compás
        for i, m in enumerate(ms):
            for el in m.elements:
                if isinstance(el, bar.Repeat):
                    if el.direction == "start":
                        start_votes[i] += 1
                    elif el.direction == "end":
                        end_votes[i] += 1
                elif isinstance(el, repeat.Fine):
                    fine_votes[i] += 1
                elif isinstance(el, repeat.Segno):
                    segno_votes[i] += 1
                elif isinstance(el, repeat.DaCapoAlFine):
                    dc_votes[i] += 1
                    dc_al_fine = True
                elif isinstance(el, repeat.DaCapo):
                    dc_votes[i] += 1
                elif isinstance(el, repeat.DalSegnoAlFine):
                    ds_votes[i] += 1
                    ds_al_fine = True
                elif isinstance(el, repeat.DalSegnoAlCoda):
                    ds_votes[i] += 1
                    ds_al_coda = True
                elif isinstance(el, repeat.DalSegno):
                    ds_votes[i] += 1
                elif isinstance(el, repeat.Coda):
                    coda_votes[i] += 1
                elif isinstance(el, expressions.TextExpression):
                    txt = str(el.content or "").strip()
                    if not txt:
                        continue
                    if _RE_DC.search(txt):
                        dc_votes[i] += 1
                        if _RE_AL_FINE.search(txt):
                            dc_al_fine = True
                        if _RE_NO_REPEAT.search(txt):
                            no_repeat_on_dc = True
                    elif _RE_DS.search(txt):
                        ds_votes[i] += 1
                        if _RE_AL_FINE.search(txt):
                            ds_al_fine = True
                        if _RE_AL_CODA.search(txt):
                            ds_al_coda = True
                    elif _RE_TO_CODA.search(txt):
                        to_coda_votes[i] += 1
                    elif _RE_FINE.search(txt):
                        fine_votes[i] += 1

    # Umbral de consenso: al menos 1 voto si hay <= 2 partes, o >= mitad de partes si hay >= 3
    min_votes = 1 if len(parts) <= 2 else max(2, (len(parts) + 1) // 2)

    repeat_starts = {i for i, c in start_votes.items() if c >= min_votes}
    repeat_ends = {i for i, c in end_votes.items() if c >= min_votes}

    # Casillas por compás (ending 1, 2, 3...)
    volta_map: dict[int, set[int]] = {}
    for idx, cnt in volta_votes.items():
        nums = {n for n, c in cnt.items() if c >= min_votes}
        if nums:
            volta_map[idx] = nums

    fine_idx = fine_votes.most_common(1)[0][0] if fine_votes else None
    segno_idx = segno_votes.most_common(1)[0][0] if segno_votes else None
    dc_idx = dc_votes.most_common(1)[0][0] if dc_votes else None
    ds_idx = ds_votes.most_common(1)[0][0] if ds_votes else None
    to_coda_idx = to_coda_votes.most_common(1)[0][0] if to_coda_votes else None
    coda_idx = coda_votes.most_common(1)[0][0] if coda_votes else None

    return {
        "n_measures": n_measures,
        "repeat_starts": repeat_starts,
        "repeat_ends": repeat_ends,
        "volta_map": volta_map,
        "fine_idx": fine_idx,
        "segno_idx": segno_idx,
        "dc_idx": dc_idx,
        "ds_idx": ds_idx,
        "to_coda_idx": to_coda_idx,
        "coda_idx": coda_idx,
        "dc_al_fine": dc_al_fine or (dc_idx is not None and fine_idx is not None),
        "ds_al_fine": ds_al_fine or (ds_idx is not None and fine_idx is not None and not ds_al_coda),
        "ds_al_coda": ds_al_coda or (ds_idx is not None and coda_idx is not None),
        "no_repeat_on_dc": no_repeat_on_dc,
    }


def _compute_playback_sequence(info: dict[str, Any]) -> list[int]:
    """Calcula la secuencia exacta de índices de compás (0..n-1) al interpretar la pieza entera."""
    n = int(info["n_measures"])
    if n <= 0:
        return []

    repeat_starts: set[int] = info["repeat_starts"]
    repeat_ends: set[int] = info["repeat_ends"]
    volta_map: dict[int, set[int]] = info["volta_map"]
    fine_idx: int | None = info["fine_idx"]
    segno_idx: int | None = info["segno_idx"]
    dc_idx: int | None = info["dc_idx"]
    ds_idx: int | None = info["ds_idx"]
    to_coda_idx: int | None = info["to_coda_idx"]
    coda_idx: int | None = info["coda_idx"]
    dc_al_fine: bool = bool(info["dc_al_fine"])
    ds_al_fine: bool = bool(info["ds_al_fine"])
    ds_al_coda: bool = bool(info["ds_al_coda"])
    no_repeat_on_dc: bool = bool(info["no_repeat_on_dc"])

    seq: list[int] = []
    max_steps = max(n * 4, 400)

    def _walk(start_i: int, end_stop: int | None, *, allow_repeats: bool, stop_at_to_coda: bool) -> None:
        i = start_i
        section_start = start_i
        pass_num = 1
        completed_ends: set[int] = set()
        steps = 0

        while 0 <= i < n and steps < max_steps:
            steps += 1
            if i in repeat_starts and i > section_start:
                section_start = i
                pass_num = 1

            # Si estamos en una casilla (volta), comprobar si corresponde a la vuelta actual
            endings = volta_map.get(i)
            if endings:
                if not allow_repeats:
                    # En D.C./D.S. "sense repeticions", saltar casilla 1ª y tomar la última casilla (2ª)
                    max_end = max(endings)
                    # Si este compás es solo casilla 1ª y existe casilla > 1 más adelante, saltarlo
                    if max_end == 1 and any(max(v) >= 2 for k, v in volta_map.items() if k > i):
                        i += 1
                        continue
                elif pass_num not in endings:
                    i += 1
                    continue

            seq.append(i)

            if stop_at_to_coda and to_coda_idx is not None and i == to_coda_idx:
                return
            if end_stop is not None and i == end_stop:
                return

            # Si hay barra de fin de repetición `: |`
            if allow_repeats and i in repeat_ends and i not in completed_ends:
                # Comprobar si existe una casilla superior (2ª, 3ª) para otra vuelta
                next_pass = pass_num + 1
                has_more_voltas = any(next_pass in v for v in volta_map.values())
                if pass_num == 1 or has_more_voltas:
                    if not has_more_voltas:
                        completed_ends.add(i)
                    pass_num = next_pass
                    i = section_start
                    continue
                completed_ends.add(i)
                pass_num = 1
                section_start = i + 1

            # Si estamos en el compás del Da Capo o Dal Segno, terminar primera pasada para saltar
            if allow_repeats and dc_idx is not None and i == dc_idx:
                return
            if allow_repeats and ds_idx is not None and i == ds_idx:
                return

            i += 1

    # Pasada principal
    _walk(0, None, allow_repeats=True, stop_at_to_coda=False)

    # Salto Da Capo (D.C. / D.C. al Fine)
    if dc_idx is not None:
        stop_i = fine_idx if (dc_al_fine and fine_idx is not None) else None
        _walk(0, stop_i, allow_repeats=not no_repeat_on_dc, stop_at_to_coda=False)
    # Salto Dal Segno (D.S. al Fine / D.S. al Coda)
    elif ds_idx is not None:
        s_start = segno_idx if segno_idx is not None else 0
        if ds_al_coda and coda_idx is not None:
            _walk(s_start, None, allow_repeats=not no_repeat_on_dc, stop_at_to_coda=True)
            _walk(coda_idx, None, allow_repeats=False, stop_at_to_coda=False)
        else:
            stop_i = fine_idx if (ds_al_fine and fine_idx is not None) else None
            _walk(s_start, stop_i, allow_repeats=not no_repeat_on_dc, stop_at_to_coda=False)

    return seq


def _strip_repeat_marks(m: stream.Measure) -> None:
    """Elimina barras de repetición y marcas de salto ya resueltas en la copia lineal."""
    for el in list(m.elements):
        if isinstance(
            el,
            (
                bar.Repeat,
                repeat.Fine,
                repeat.Segno,
                repeat.DaCapo,
                repeat.DalSegno,
                repeat.Coda,
                layout.SystemLayout,
                layout.PageLayout,
            ),
        ):
            m.remove(el)
        elif isinstance(el, expressions.TextExpression):
            txt = str(el.content or "")
            if _RE_DC.search(txt) or _RE_DS.search(txt) or _RE_FINE.search(txt) or _RE_TO_CODA.search(txt):
                m.remove(el)


def unroll_musicxml(src_xml: Path, dst_xml: Path) -> UnrollSummary:
    """Despliega todas las repeticiones, casillas 1ª/2ª y D.C./D.S. en un MusicXML lineal."""
    score = converter.parse(str(src_xml), forceSource=True)
    info = _extract_structure(score)
    n_orig = int(info.get("n_measures") or 0)
    if n_orig == 0:
        dst_xml.parent.mkdir(parents=True, exist_ok=True)
        score.write("musicxml", fp=str(dst_xml))
        return UnrollSummary(0, 0, 0, 0, False, False, False, "unchanged")

    seq = _compute_playback_sequence(info)
    repeats_found = len(info["repeat_ends"])
    voltas_found = len({v for vs in info["volta_map"].values() for v in vs})
    has_dc = info["dc_idx"] is not None
    has_ds = info["ds_idx"] is not None

    if seq == list(range(n_orig)):
        # No había repeticiones que desplegar; escribir copia limpia
        dst_xml.parent.mkdir(parents=True, exist_ok=True)
        score.write("musicxml", fp=str(dst_xml))
        return UnrollSummary(n_orig, n_orig, repeats_found, voltas_found, has_dc, has_ds, False, "unchanged")

    new_score = stream.Score()
    if score.metadata is not None:
        new_score.metadata = deepcopy(score.metadata)
        if new_score.metadata.title and "(entera)" not in str(new_score.metadata.title).lower():
            new_score.metadata.title = f"{new_score.metadata.title} (entera)"

    for orig_part in score.parts:
        orig_ms = list(orig_part.getElementsByClass(stream.Measure))
        # Precalcular estado activo (clave, armadura, compás) en cada compás original
        active_clef: list[clef.Clef | None] = []
        active_ks: list[key.KeySignature | None] = []
        active_ts: list[meter.TimeSignature | None] = []
        c_cur: clef.Clef | None = None
        k_cur: key.KeySignature | None = None
        t_cur: meter.TimeSignature | None = None
        for m in orig_ms:
            for c in m.getElementsByClass(clef.Clef):
                c_cur = c
            for ks in m.getElementsByClass(key.KeySignature):
                k_cur = ks
            for ts in m.getElementsByClass(meter.TimeSignature):
                t_cur = ts
            active_clef.append(c_cur)
            active_ks.append(k_cur)
            active_ts.append(t_cur)

        new_part = stream.Part(id=orig_part.id)
        new_part.partName = orig_part.partName
        new_part.partAbbreviation = orig_part.partAbbreviation

        prev_ks_sharps: int | None = None
        prev_ts_ratio: str | None = None
        for out_num, src_idx in enumerate(seq, start=1):
            if src_idx >= len(orig_ms):
                continue
            m_copy = deepcopy(orig_ms[src_idx])
            _strip_repeat_marks(m_copy)
            m_copy.number = out_num

            # Limpiar claves/armaduras/compases redundantes y reinyectar solo al principio o en cambio real
            for cls in (clef.Clef, key.KeySignature, meter.TimeSignature):
                for old_el in list(m_copy.getElementsByClass(cls)):
                    m_copy.remove(old_el)

            c_need = active_clef[src_idx]
            k_need = active_ks[src_idx]
            t_need = active_ts[src_idx]
            k_sharps = int(k_need.sharps) if k_need is not None else 0
            t_ratio = t_need.ratioString if t_need is not None else "4/4"

            if out_num == 1:
                if c_need is not None:
                    m_copy.insert(0, deepcopy(c_need))
                if k_need is not None:
                    m_copy.insert(0, deepcopy(k_need))
                if t_need is not None:
                    m_copy.insert(0, deepcopy(t_need))
            else:
                if prev_ks_sharps is not None and k_sharps != prev_ks_sharps and k_need is not None:
                    m_copy.insert(0, deepcopy(k_need))
                if prev_ts_ratio is not None and t_ratio != prev_ts_ratio and t_need is not None:
                    m_copy.insert(0, deepcopy(t_need))

            prev_ks_sharps = k_sharps
            prev_ts_ratio = t_ratio
            new_part.append(m_copy)

        new_score.append(new_part)

    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    new_score.write("musicxml", fp=str(dst_xml))
    return UnrollSummary(
        original_measures=n_orig,
        expanded_measures=len(seq),
        repeats_found=repeats_found,
        voltas_found=voltas_found,
        has_da_capo=has_dc,
        has_dal_segno=has_ds,
        changed=True,
        method="deterministic",
    )
