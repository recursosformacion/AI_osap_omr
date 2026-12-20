"""Capa 3: auditoría musical y detección de compases dudosos con `music21`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from music21 import converter, note, stream


@dataclass
class MeasureIssue:
    part_index: int
    part_name: str
    measure_number: int
    kind: str  # "duration_short" | "duration_long" | "large_leap" | "empty_measure"
    detail: str
    expected_ql: float | None = None
    actual_ql: float | None = None


@dataclass
class AuditReport:
    source_xml: str
    parts_count: int
    total_measures: int
    rhythmically_valid_measures: int
    rhythm_accuracy_pct: float
    total_notes: int
    issues: list[MeasureIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_musicxml(
    xml_path: Path,
    *,
    annotated_out: Path | None = None,
    max_leap_semitones: int = 14,
) -> AuditReport:
    """Audita cada compás de cada parte en un MusicXML y opcionalmente guarda versión anotada."""
    score = converter.parse(str(xml_path), forceSource=True)
    parts = list(score.parts) if hasattr(score, "parts") else [score]

    total_measures = 0
    valid_measures = 0
    total_notes = 0
    issues: list[MeasureIssue] = []

    for p_idx, part in enumerate(parts, start=1):
        part_name = str(part.partName or f"Part {p_idx}")
        current_ts_ql: float = 4.0
        prev_midi: int | None = None

        measures = list(part.getElementsByClass(stream.Measure))
        for m in measures:
            total_measures += 1
            m_num = int(m.number) if isinstance(m.number, int) else total_measures
            ts = m.timeSignature
            if ts is not None:
                current_ts_ql = float(ts.barDuration.quarterLength)

            # Duración real del compás (ignorando anacrusa del compás 0/1 si es parcial)
            actual_ql = float(m.highestTime)
            is_pickup = m_num in (0, 1) and 0 < actual_ql < current_ts_ql

            # Comprobar duración rítmica
            diff = actual_ql - current_ts_ql
            if is_pickup or abs(diff) <= 0.01:
                valid_measures += 1
            elif actual_ql == 0:
                issues.append(
                    MeasureIssue(
                        part_index=p_idx,
                        part_name=part_name,
                        measure_number=m_num,
                        kind="empty_measure",
                        detail="Compás vacío detectado",
                        expected_ql=current_ts_ql,
                        actual_ql=0.0,
                    )
                )
            elif diff < -0.01:
                issues.append(
                    MeasureIssue(
                        part_index=p_idx,
                        part_name=part_name,
                        measure_number=m_num,
                        kind="duration_short",
                        detail=f"Faltan {abs(diff):.2f} negras (esperado {current_ts_ql:.2f}, leído {actual_ql:.2f})",
                        expected_ql=current_ts_ql,
                        actual_ql=actual_ql,
                    )
                )
            else:
                issues.append(
                    MeasureIssue(
                        part_index=p_idx,
                        part_name=part_name,
                        measure_number=m_num,
                        kind="duration_long",
                        detail=f"Sobran {diff:.2f} negras (esperado {current_ts_ql:.2f}, leído {actual_ql:.2f})",
                        expected_ql=current_ts_ql,
                        actual_ql=actual_ql,
                    )
                )

            # Comprobar saltos melódicos extremos (típico error de clave/octava en OMR)
            for el in m.recurse().notes:
                if isinstance(el, note.Note):
                    total_notes += 1
                    midi = int(el.pitch.midi)
                    if prev_midi is not None and abs(midi - prev_midi) > max_leap_semitones:
                        issues.append(
                            MeasureIssue(
                                part_index=p_idx,
                                part_name=part_name,
                                measure_number=m_num,
                                kind="large_leap",
                                detail=f"Salto de {abs(midi - prev_midi)} semitonos ({el.nameWithOctave})",
                            )
                        )
                    prev_midi = midi
                else:
                    total_notes += len(getattr(el, "pitches", []))

    pct = round((valid_measures / total_measures) * 100.0, 1) if total_measures > 0 else 0.0

    if annotated_out is not None:
        annotated_out.parent.mkdir(parents=True, exist_ok=True)
        score.write("musicxml", fp=str(annotated_out))

    return AuditReport(
        source_xml=str(xml_path),
        parts_count=len(parts),
        total_measures=total_measures,
        rhythmically_valid_measures=valid_measures,
        rhythm_accuracy_pct=pct,
        total_notes=total_notes,
        issues=issues,
    )
