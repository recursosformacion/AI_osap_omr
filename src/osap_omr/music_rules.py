"""Capa de conocimiento musical: reglas armónicas, rítmicas, polifónicas y de fraseo sobre el `Score`.

Aplica correcciones seguras y deterministas antes de exportar el MusicXML final:
1. Consenso de cambios de compás en compases interiores (si >= 50% de las partes cambian a 3/4,
   propaga el cambio a todas las partes del mismo compás).
2. Limpieza de silencios fantasma en voces desbordadas (silencios tras `bar_ql` o silencios aislados
   cuya duración coincide exactamente con el exceso, ej. `Rest(0.2)` en `21/5`).
3. Cuadre de grupos irregulares (tuplets de 5/6/7 notas mal escalados por OMR al tiempo restante).
4. Separación de redonda de compás completo (`dur == bar_ql`) cuando OMR pegó detrás en la misma voz
   un pasaje perteneciente a la voz paralela (ej. redonda + septillo en piano).
5. Reparación por repetición de frase en voces corales: si una voz empieza con un silencio inicial
   corto sospechoso (mientras las demás voces atacan al inicio) y las >= 4 notas siguientes coinciden
   exactamente en altura y duración con otro compás de la misma voz, restaura la nota perdida.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction

from music21 import duration, meter, note, stream

# Tesituras corales habituales en MIDI (margen cómodo con 2 semitonos de tolerancia)
VOCAL_RANGES_MIDI: dict[str, tuple[int, int]] = {
    "Soprano": (58, 84),     # Bb3 .. C6
    "Contralto": (52, 77),   # E3 .. F5
    "Tenor": (46, 72),       # Bb2 .. C5
    "Bajo": (38, 66),        # D2 .. F#4
    "Voz 1": (55, 84),
    "Voz 2": (50, 79),
    "Voz": (50, 81),
}


@dataclass
class MusicalRuleReport:
    propagated_meters: int = 0
    repaired_overfull: int = 0
    repaired_tuplets: int = 0
    repaired_polyphony: int = 0
    repaired_phrase_rests: int = 0
    homophonic_rest_warnings: list[tuple[str, int, str]] = field(default_factory=list)


def _propagate_interior_time_signatures(score: stream.Score) -> int:
    """Propaga cambios de compás detectados por consenso en compases interiores a todas las partes."""
    parts = list(score.parts)
    if len(parts) < 2:
        return 0

    measures_by_num: dict[int, list[stream.Measure]] = {}
    for p in parts:
        for m in p.getElementsByClass(stream.Measure):
            measures_by_num.setdefault(int(m.number), []).append(m)

    propagated = 0
    prev_ratio: str | None = None
    for m_num in sorted(measures_by_num.keys()):
        ms = measures_by_num[m_num]
        votes: Counter[str] = Counter()
        for m in ms:
            if m.timeSignature is not None:
                votes[m.timeSignature.ratioString] += 1
        if not votes:
            continue
        winner, count = votes.most_common(1)[0]
        if prev_ratio is None:
            prev_ratio = winner
            continue
        if winner != prev_ratio and count >= 2 and count * 2 >= len(ms):
            for m in ms:
                if m.timeSignature is None or m.timeSignature.ratioString != winner:
                    for old_ts in list(m.getElementsByClass(meter.TimeSignature)):
                        m.remove(old_ts)
                    m.insert(0, deepcopy(meter.TimeSignature(winner)))
                    propagated += 1
            prev_ratio = winner
        elif winner == prev_ratio:
            for m in ms:
                if m_num > 1 and m.timeSignature is not None and m.timeSignature.ratioString == prev_ratio:
                    m.remove(m.timeSignature)
    return propagated


def _iter_containers(m: stream.Measure) -> list[stream.Stream]:
    voices = list(m.voices)
    return list(voices) if voices else [m]


def _repack_offsets(container: stream.Stream) -> None:
    """Recalcula offsets secuenciales limpios tras eliminar o reescalar elementos."""
    elems = list(container.notesAndRests)
    cur = 0.0
    for el in elems:
        container.remove(el)
    for el in elems:
        container.insert(cur, el)
        cur += float(el.duration.quarterLength)


def _clean_phantom_rests_and_tuplets(score: stream.Score) -> tuple[int, int, int]:
    """Aplica reglas de teoría musical sobre voces desbordadas (silencios fantasma, tuplets, polifonía)."""
    repaired_overfull = 0
    repaired_tuplets = 0
    repaired_polyphony = 0

    for part in score.parts:
        cur_bar_ql = 4.0
        cur_ts_ratio = "4/4"
        for m in part.getElementsByClass(stream.Measure):
            if m.timeSignature is not None:
                cur_bar_ql = float(m.timeSignature.barDuration.quarterLength)
                cur_ts_ratio = str(m.timeSignature.ratioString)

            # Regla 0: silencio de compás completo (redonda = 4.0) en compases distintos de 4/4 (ej. 6/8 = 3.0)
            for container in _iter_containers(m):
                c_els = list(container.notesAndRests)
                if (
                    len(c_els) == 1
                    and isinstance(c_els[0], note.Rest)
                    and abs(float(c_els[0].duration.quarterLength) - 4.0) <= 0.02
                    and abs(cur_bar_ql - 4.0) > 0.02
                ):
                    c_els[0].duration = duration.Duration(cur_bar_ql)
                    repaired_overfull += 1

            # Regla A: en compás polifónico, si Voice 1 empieza con una redonda (== bar_ql)
            # seguida de notas en offset >= bar_ql, mover esa cola a Voice 2 (pasaje paralelo).
            voices = list(m.voices)
            if len(voices) >= 2:
                v0 = voices[0]
                v0_els = list(v0.notesAndRests)
                if (
                    len(v0_els) >= 3
                    and not isinstance(v0_els[0], note.Rest)
                    and abs(float(v0_els[0].duration.quarterLength) - cur_bar_ql) <= 0.01
                ):
                    tail = v0_els[1:]
                    # Mover la cola a Voice 2 (sustituyendo si Voice 2 solo tenía silencios + 1 nota suelta)
                    v1 = voices[1]
                    v1_notes = [e for e in v1.notesAndRests if not isinstance(e, note.Rest)]
                    if len(v1_notes) <= 1:
                        for el in tail:
                            v0.remove(el)
                        # Limpiar silencios/notas residuales al final de v1 para encajar la cola en el último tiempo
                        tail_notes = [e for e in tail if not isinstance(e, note.Rest)]
                        if v1_notes:
                            tail_notes.append(v1_notes[0])
                        n_run = len(tail_notes)
                        if n_run >= 5:
                            for old_el in list(v1.notesAndRests):
                                v1.remove(old_el)
                            prefix_ql = max(0.0, cur_bar_ql - 1.0)
                            if prefix_ql > 0:
                                v1.insert(0.0, note.Rest(quarterLength=prefix_ql))
                            # Encajar las n_run notas como tuplet exacto en 1.0 negra
                            tup_ql = Fraction(1, n_run)
                            cur_off = Fraction(int(prefix_ql), 1)
                            for tn in tail_notes:
                                tn_copy = deepcopy(tn)
                                tn_copy.duration = duration.Duration(tup_ql)
                                v1.insert(float(cur_off), tn_copy)
                                cur_off += tup_ql
                            repaired_polyphony += 1

            # Reglas B, C y D sobre cada voz/compás desbordado o con dosillo perdido en 6/8
            for container in _iter_containers(m):
                actual_ql = float(container.highestTime)
                # Regla D (6/8): si falta exactamente 0.50 negra (2.50 en vez de 3.00) y hay un par de
                # corcheas (0.5 + 0.5) alineado en un pulso de 1.50, restaurar el dosillo (2:3 corcheas).
                if cur_ts_ratio == "6/8" and abs(actual_ql - 2.5) <= 0.02:
                    d_els = list(container.notesAndRests)
                    # Caso 1: los dos últimos elementos son dos corcheas empezando en offset 1.50
                    if (
                        len(d_els) >= 2
                        and abs(float(d_els[-2].offset) - 1.5) <= 0.02
                        and abs(float(d_els[-2].duration.quarterLength) - 0.5) <= 0.01
                        and abs(float(d_els[-1].duration.quarterLength) - 0.5) <= 0.01
                    ):
                        for pair_el in (d_els[-2], d_els[-1]):
                            d_tup = duration.Duration(0.5)
                            d_tup.appendTuplet(duration.Tuplet(2, 3, "eighth"))
                            pair_el.duration = d_tup
                        _repack_offsets(container)
                        repaired_tuplets += 1
                        continue
                    # Caso 2: los dos primeros elementos son dos corcheas seguidas de 1.50 negras
                    if (
                        len(d_els) >= 2
                        and abs(float(d_els[0].offset)) <= 0.02
                        and abs(float(d_els[0].duration.quarterLength) - 0.5) <= 0.01
                        and abs(float(d_els[1].duration.quarterLength) - 0.5) <= 0.01
                    ):
                        for pair_el in (d_els[0], d_els[1]):
                            d_tup = duration.Duration(0.5)
                            d_tup.appendTuplet(duration.Tuplet(2, 3, "eighth"))
                            pair_el.duration = d_tup
                        _repack_offsets(container)
                        repaired_tuplets += 1
                        continue

                excess = actual_ql - cur_bar_ql
                if excess <= 0.02:
                    continue

                els = list(container.notesAndRests)
                if not els:
                    continue

                # Regla B1: eliminar silencios al final que empiezan en >= bar_ql
                removed_any = False
                while els and isinstance(els[-1], note.Rest) and float(els[-1].offset) >= cur_bar_ql - 0.01:
                    container.remove(els.pop())
                    removed_any = True
                if removed_any:
                    repaired_overfull += 1
                    actual_ql = float(container.highestTime)
                    excess = actual_ql - cur_bar_ql
                    if excess <= 0.02:
                        continue

                # Regla B2: eliminar un silencio fantasma aislado cuya duración coincide con el exceso (ej. Rest(0.2))
                phantom = next(
                    (
                        e
                        for e in els
                        if isinstance(e, note.Rest) and abs(float(e.duration.quarterLength) - excess) <= 0.025
                    ),
                    None,
                )
                if phantom is not None:
                    container.remove(phantom)
                    _repack_offsets(container)
                    repaired_overfull += 1
                    continue

                # Regla C: grupo irregular (5..9 notas consecutivas de igual duración al final del compás)
                # que desborda por estar mal escalado (ej. septillo leído como 7 × 0.2 = 1.4 en lugar de 1.0)
                run_end = len(els)
                run_start = run_end - 1
                last_dur = float(els[-1].duration.quarterLength)
                while (
                    run_start > 0
                    and not isinstance(els[run_start - 1], note.Rest)
                    and abs(float(els[run_start - 1].duration.quarterLength) - last_dur) <= 0.01
                ):
                    run_start -= 1
                run_len = run_end - run_start
                if run_len >= 5 and not isinstance(els[-1], note.Rest):
                    prefix_dur = sum(float(e.duration.quarterLength) for e in els[:run_start])
                    target_span = cur_bar_ql - prefix_dur
                    # Encajar en un número entero de tiempos (ej. 1.0 o 2.0 negras)
                    if target_span >= 0.5 and abs(target_span - round(target_span * 2) / 2.0) <= 0.02:
                        new_unit = Fraction(round(target_span * 2), 2 * run_len)
                        for el in els[run_start:run_end]:
                            el.duration = duration.Duration(new_unit)
                        _repack_offsets(container)
                        repaired_tuplets += 1
                        continue

                # Regla D: exceso leve residual (<= 0.55 negras) absorbido por la última figura/silencio
                if 0.02 < excess <= 0.55:
                    last_el = els[-1]
                    last_ql = float(last_el.duration.quarterLength)
                    new_ql = round((last_ql - excess) * 8) / 8.0
                    if new_ql >= 0.25:
                        last_el.duration.quarterLength = new_ql
                        repaired_overfull += 1

    return repaired_overfull, repaired_tuplets, repaired_polyphony


def _note_sig(el: note.NotRest) -> tuple[str, float]:
    name = getattr(el, "nameWithOctave", None) or str(getattr(el, "pitchedCommonName", ""))
    return (name, round(float(el.duration.quarterLength), 3))


def _repair_and_flag_homophonic_rests(score: stream.Score) -> tuple[int, list[tuple[str, int, str]]]:
    """Detecta silencios iniciales sospechosos en coro homofónico y los repara si la frase se repite exacta."""
    vocal_parts = [p for p in score.parts if str(p.partName or "") in VOCAL_RANGES_MIDI]
    if len(vocal_parts) < 3:
        return 0, []

    by_num: dict[int, list[tuple[str, stream.Part, stream.Measure]]] = {}
    for p in vocal_parts:
        pname = str(p.partName or "")
        for m in p.getElementsByClass(stream.Measure):
            by_num.setdefault(int(m.number), []).append((pname, p, m))

    repaired = 0
    warnings: list[tuple[str, int, str]] = []

    for m_num, entries in sorted(by_num.items()):
        note_starts = 0
        short_rest_starters: list[tuple[str, stream.Part, stream.Measure, float]] = []
        for pname, part, m in entries:
            els = list(m.notesAndRests)
            if not els:
                continue
            first = els[0]
            if isinstance(first, note.Rest):
                r_ql = float(first.duration.quarterLength)
                if 0.0 < r_ql <= 1.0 and any(not isinstance(e, note.Rest) for e in els[1:]):
                    short_rest_starters.append((pname, part, m, r_ql))
            else:
                note_starts += 1

        if note_starts >= len(entries) - 1 and short_rest_starters:
            for pname, part, m, r_ql in short_rest_starters:
                els = list(m.notesAndRests)
                tail_notes = [e for e in els[1:] if isinstance(e, note.NotRest)]
                tail_sig = [_note_sig(e) for e in tail_notes]

                # Buscar en la MISMA voz otro compás con las >= 4 notas siguientes idénticas en altura y duración
                matched_first: note.NotRest | None = None
                if len(tail_sig) >= 4:
                    for other_m in part.getElementsByClass(stream.Measure):
                        if int(other_m.number) == m_num:
                            continue
                        o_els = list(other_m.notesAndRests)
                        if len(o_els) != len(els) or isinstance(o_els[0], note.Rest):
                            continue
                        if abs(float(o_els[0].duration.quarterLength) - r_ql) > 0.02:
                            continue
                        o_tail = [e for e in o_els[1:] if isinstance(e, note.NotRest)]
                        if [_note_sig(e) for e in o_tail] == tail_sig:
                            matched_first = o_els[0]
                            break

                if matched_first is not None:
                    # Restaurar la nota perdida por repetición exacta de frase
                    rest_el = els[0]
                    restored = deepcopy(matched_first)
                    restored.lyrics = []
                    m.replace(rest_el, restored)
                    repaired += 1
                else:
                    warnings.append(
                        (
                            pname,
                            m_num,
                            f"Silencio inicial sospechoso ({r_ql:.2f} negras) mientras las otras {note_starts} voces atacan al inicio",
                        )
                    )
    return repaired, warnings


def apply_musical_rules(score: stream.Score) -> MusicalRuleReport:
    """Aplica el conjunto de reglas de teoría musical al `Score` ensamblado."""
    report = MusicalRuleReport()
    report.propagated_meters = _propagate_interior_time_signatures(score)
    rep_ov, rep_tup, rep_poly = _clean_phantom_rests_and_tuplets(score)
    report.repaired_overfull = rep_ov
    report.repaired_tuplets = rep_tup
    report.repaired_polyphony = rep_poly
    rep_phr, warns = _repair_and_flag_homophonic_rests(score)
    report.repaired_phrase_rests = rep_phr
    report.homophonic_rest_warnings = warns
    return report
