"""Pruebas de preservación de sinalefas en alineación de letra coral."""

from __future__ import annotations

from music21 import note, stream

from osap_omr.lyrics import LyricToken, attach_lyrics_to_measures


def test_synalepha_merges_vowel_pairs_instead_of_truncating() -> None:
    # Compás 1 de Cançó a la Verge: 4 corcheas con "Vos-tre‿al-ta‿o-lo-" (6 sílabas OCR)
    m = stream.Measure(number=1)
    for p in ("E5", "E5", "D5", "D5"):
        m.append(note.Note(p, quarterLength=0.5))

    tokens = [
        LyricToken(text="Vos", x_rel=0.10, syllabic="begin", verse=1),
        LyricToken(text="tre", x_rel=0.30, syllabic="end", verse=1),
        LyricToken(text="al", x_rel=0.38, syllabic="begin", verse=1),
        LyricToken(text="ta", x_rel=0.58, syllabic="end", verse=1),
        LyricToken(text="o", x_rel=0.65, syllabic="begin", verse=1),
        LyricToken(text="lo", x_rel=0.85, syllabic="middle", verse=1),
    ]

    attached = attach_lyrics_to_measures([m], tokens)
    assert attached == 4
    texts = [n.lyrics[0].text for n in m.notes]
    assert texts == ["Vos", "tre\u203fal", "ta\u203fo", "lo"]
