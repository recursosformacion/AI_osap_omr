"""Capa de conocimiento musical: reglas armónicas, rítmicas y de tesitura sobre el `Score` ensamblado.

Aplica correcciones seguras y deterministas antes de exportar el MusicXML final:
1. Consenso de cambios de compás en compases interiores (si >= 50% de las partes cambian a 3/4,
   propaga el cambio a todas las partes del mismo compás).
2. Saneado de tuplets / duraciones fraccionarias anómalas que desbordan levemente el compás
   (ej. `21/5` en `4/4`), evitando warnings de `overfull measure` en MuseScore y Verovio.
3. Detección de avisos musicales de alto valor: silencios sospechosos en pasajes corales homofónicos
   (cuando 3 voces cantan al unísono rítmico y 1 voz empieza con un silencio corto espurio).
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field

from music21 import meter, note, stream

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
    homophonic_rest_warnings: list[tuple[str, int, str]] = field(default_factory=list)
    range_warnings: list[tuple[str, int, str]] = field(default_factory=list)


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
        # Si al menos el 50 % de las partes (y >= 2) declaran un cambio real de compás, propagarlo a todas
        if winner != prev_ratio and count >= 2 and count * 2 >= len(ms):
            for m in ms:
                if m.timeSignature is None or m.timeSignature.ratioString != winner:
                    for old_ts in list(m.getElementsByClass(meter.TimeSignature)):
                        m.remove(old_ts)
                    m.insert(0, deepcopy(meter.TimeSignature(winner)))
                    propagated += 1
            prev_ratio = winner
        elif winner == prev_ratio:
            # Limpiar repeticiones redundantes dentro del mismo compás
            for m in ms:
                if m_num > 1 and m.timeSignature is not None and m.timeSignature.ratioString == prev_ratio:
                    m.remove(m.timeSignature)
    return propagated


def _repair_slight_overfull_measures(score: stream.Score) -> int:
    """Corrige desbordamientos leves (<= 0.5 negras) causados por tuplets mal escalados de OMR."""
    repaired = 0
    for part in score.parts:
        cur_bar_ql = 4.0
        for m in part.getElementsByClass(stream.Measure):
            if m.timeSignature is not None:
                cur_bar_ql = float(m.timeSignature.barDuration.quarterLength)
            actual_ql = float(m.highestTime)
            excess = actual_ql - cur_bar_ql
            if 0.02 < excess <= 0.55:
                # Ajustar la última figura/silencio del compás si absorbe limpiamente el exceso
                elems = list(m.notesAndRests)
                if elems:
                    last_el = elems[-1]
                    last_ql = float(last_el.duration.quarterLength)
                    new_ql = round((last_ql - excess) * 8) / 8.0
                    if new_ql >= 0.25:
                        last_el.duration.quarterLength = new_ql
                        repaired += 1
    return repaired


def _detect_homophonic_spurious_rests(score: stream.Score) -> list[tuple[str, int, str]]:
    """Detecta silencios iniciales sospechosos en una voz coral cuando las demás cantan al unísono rítmico."""
    vocal_parts = [p for p in score.parts if str(p.partName or "") in VOCAL_RANGES_MIDI]
    if len(vocal_parts) < 3:
        return []

    by_num: dict[int, list[tuple[str, stream.Measure]]] = {}
    for p in vocal_parts:
        pname = str(p.partName or "")
        for m in p.getElementsByClass(stream.Measure):
            by_num.setdefault(int(m.number), []).append((pname, m))

    warnings: list[tuple[str, int, str]] = []
    for m_num, entries in sorted(by_num.items()):
        # Contar cuántas voces empiezan el compás cantando (nota en offset 0) vs. silencio inicial corto
        note_starts = 0
        short_rest_starters: list[tuple[str, float]] = []
        for pname, m in entries:
            els = list(m.notesAndRests)
            if not els:
                continue
            first = els[0]
            if isinstance(first, note.Rest):
                r_ql = float(first.duration.quarterLength)
                # Silencio corto al principio seguido de notas en el mismo compás
                if 0.0 < r_ql <= 1.0 and any(not isinstance(e, note.Rest) for e in els[1:]):
                    short_rest_starters.append((pname, r_ql))
            else:
                note_starts += 1
        if note_starts >= len(entries) - 1 and short_rest_starters:
            for pname, r_ql in short_rest_starters:
                warnings.append(
                    (
                        pname,
                        m_num,
                        f"Silencio inicial sospechoso ({r_ql:.2f} negras) mientras las otras {note_starts} voces atacan al inicio",
                    )
                )
    return warnings


def apply_musical_rules(score: stream.Score) -> MusicalRuleReport:
    """Aplica el conjunto de reglas musicales al `Score` ensamblado."""
    report = MusicalRuleReport()
    report.propagated_meters = _propagate_interior_time_signatures(score)
    report.repaired_overfull = _repair_slight_overfull_measures(score)
    report.homophonic_rest_warnings = _detect_homophonic_spurious_rests(score)
    return report
