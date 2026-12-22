"""Tests para la memoria de aprendizaje de correcciones del usuario (`correction_memory.py`)."""

from __future__ import annotations

from pathlib import Path

from music21 import converter, key, meter, note, stream

from osap_omr.correction_memory import apply_learned_corrections, get_learning_stats, record_user_correction


def _make_score(path: Path, pitches: list[str], *, sharps: int = 3) -> Path:
    sc = stream.Score()
    p = stream.Part(id="P1")
    p.partName = "Soprano"
    m = stream.Measure(number=1)
    m.insert(0, key.KeySignature(sharps))
    m.insert(0, meter.TimeSignature("4/4"))
    for p_str in pitches:
        m.append(note.Note(p_str, quarterLength=1.0))
    p.append(m)
    sc.append(p)
    sc.write("musicxml", fp=str(path))
    return path


def test_learns_accidental_bias_and_applies_to_future_scores(tmp_path: Path) -> None:
    learn_dir = tmp_path / "learning"
    # El usuario corrige dos veces F4 -> F#4 en armadura de 3 sostenidos
    for m_num in (1, 2):
        res = record_user_correction(
            part_name="Soprano",
            measure_number=m_num,
            clef_sign="G",
            key_sharps=3,
            time_sig="4/4",
            before_events=[{"kind": "note", "pitch": "F4", "duration_ql": 1.0, "lyric": ""}],
            after_events=[{"kind": "note", "pitch": "F#4", "duration_ql": 1.0, "lyric": ""}],
            learning_dir=learn_dir,
        )
        assert res["recorded"] is True

    stats = get_learning_stats(learn_dir)
    assert stats["total_corrections"] == 2
    assert stats["active_accidental_rules"] == 1

    # En una nueva partitura en 3 sostenidos con F4, aplica automáticamente F#4
    xml = _make_score(tmp_path / "future.musicxml", ["A4", "F4", "E4", "A4"], sharps=3)
    applied = apply_learned_corrections(xml, learning_dir=learn_dir)
    assert applied >= 1

    fixed = converter.parse(str(xml), forceSource=True)
    pitches = [n.pitch.nameWithOctave for n in fixed.recurse().notes if isinstance(n, note.Note)]
    assert pitches[1] == "F#4"
