"""Lectura y edición puntual compás a compás sobre MusicXML con previsualización Verovio."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from music21 import chord, clef, converter, duration, key, meter, note, pitch, stream

from osap_omr.correction_memory import record_user_correction
from osap_omr.visual_verify import _img_to_b64_png, _render_single_measure_verovio


def _find_measure_context(
    score: stream.Score, part_index: int, measure_number: int
) -> tuple[stream.Part, stream.Measure, clef.Clef | None, key.KeySignature | None, meter.TimeSignature | None]:
    parts = list(score.parts)
    if part_index < 1 or part_index > len(parts):
        raise ValueError(f"Parte {part_index} fuera de rango (1..{len(parts)}).")
    part = parts[part_index - 1]
    cur_clef: clef.Clef | None = None
    cur_ks: key.KeySignature | None = None
    cur_ts: meter.TimeSignature | None = None
    for m in part.getElementsByClass(stream.Measure):
        for c in m.getElementsByClass(clef.Clef):
            cur_clef = c
        for ks in m.getElementsByClass(key.KeySignature):
            cur_ks = ks
        for ts in m.getElementsByClass(meter.TimeSignature):
            cur_ts = ts
        if int(m.number) == int(measure_number):
            return part, m, cur_clef, cur_ks, cur_ts
    raise ValueError(f"Compás {measure_number} no encontrado en la parte {part_index}.")


def read_measure_events(xml_path: Path, part_index: int, measure_number: int) -> dict[str, Any]:
    """Devuelve las notas/silencios y contexto métrico de un compás concreto para el corrector visual."""
    score = converter.parse(str(xml_path), forceSource=True)
    part, m, _cur_clef, cur_ks, cur_ts = _find_measure_context(score, part_index, measure_number)

    # Si el compás tiene voces, leer la primera voz (las demás se conservan si no hay edición multi-voz)
    voices = list(m.voices)
    container: stream.Stream = voices[0] if voices else m

    events: list[dict[str, Any]] = []
    for el in container.notesAndRests:
        ql = round(float(el.duration.quarterLength), 4)
        lyr = el.lyrics[0].text if getattr(el, "lyrics", None) else ""
        if isinstance(el, note.Rest):
            events.append({"kind": "rest", "pitch": "", "duration_ql": ql, "lyric": ""})
        elif isinstance(el, note.Note):
            events.append(
                {
                    "kind": "note",
                    "pitch": el.pitch.nameWithOctave,
                    "duration_ql": ql,
                    "lyric": str(lyr or ""),
                }
            )
        elif isinstance(el, chord.Chord):
            pitches = [p.nameWithOctave for p in el.pitches]
            events.append(
                {
                    "kind": "chord",
                    "pitch": " ".join(pitches),
                    "duration_ql": ql,
                    "lyric": str(lyr or ""),
                }
            )

    expected_ql = round(float(cur_ts.barDuration.quarterLength), 4) if cur_ts is not None else 4.0
    actual_ql = round(float(container.highestTime), 4)
    return {
        "part_index": part_index,
        "part_name": str(part.partName or f"Parte {part_index}"),
        "measure_number": int(measure_number),
        "time_signature": cur_ts.ratioString if cur_ts is not None else "4/4",
        "key_sharps": int(cur_ks.sharps) if cur_ks is not None else 0,
        "expected_ql": expected_ql,
        "actual_ql": actual_ql,
        "has_multiple_voices": len(voices) > 1,
        "events": events,
    }


_VEROVIO_TK: Any = None


def _get_verovio_toolkit() -> Any:
    global _VEROVIO_TK
    if _VEROVIO_TK is None:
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
                "breaks": "none",
            }
        )
        _VEROVIO_TK = tk
    return _VEROVIO_TK


def update_measure_events(
    src_xml: Path,
    dst_xml: Path,
    part_index: int,
    measure_number: int,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reemplaza las notas/silencios de un compás, guarda en `dst_xml` y devuelve el nuevo PNG Verovio."""
    score = converter.parse(str(src_xml), forceSource=True)
    part, m, cur_clef, cur_ks, cur_ts = _find_measure_context(score, part_index, measure_number)

    voices = list(m.voices)
    container: stream.Stream = voices[0] if voices else m

    # Capturar estado previo del compás para aprendizaje continuo de correcciones
    before_events: list[dict[str, Any]] = []
    for old_el in container.notesAndRests:
        old_ql = round(float(old_el.duration.quarterLength), 3)
        if old_ql <= 0:
            continue
        old_lyr = str(old_el.lyrics[0].text or "") if getattr(old_el, "lyrics", None) else ""
        if isinstance(old_el, note.Rest):
            before_events.append({"kind": "rest", "pitch": "", "duration_ql": old_ql, "lyric": ""})
        elif isinstance(old_el, note.Note):
            before_events.append(
                {"kind": "note", "pitch": old_el.pitch.nameWithOctave, "duration_ql": old_ql, "lyric": old_lyr}
            )
        elif isinstance(old_el, chord.Chord) and old_el.pitches:
            before_events.append(
                {
                    "kind": "chord",
                    "pitch": " ".join(p.nameWithOctave for p in old_el.pitches),
                    "duration_ql": old_ql,
                    "lyric": old_lyr,
                }
            )

    # Eliminar notas/silencios existentes conservando claves, armaduras, compases y barras
    for el in list(container.notesAndRests):
        container.remove(el)

    offset = 0.0
    for ev in events:
        kind = str(ev.get("kind") or "note").strip().lower()
        ql = float(ev.get("duration_ql") or 1.0)
        if ql <= 0 or ql > 16.0:
            raise ValueError(f"Duración inválida: {ql}")
        dur_obj = duration.Duration(ql)
        lyric_txt = str(ev.get("lyric") or "").strip()

        if kind == "rest":
            el_new: note.GeneralNote = note.Rest(duration=dur_obj)
        elif kind == "chord":
            raw_p = str(ev.get("pitch") or "").split()
            if not raw_p:
                raise ValueError("Acorde sin notas.")
            el_new = chord.Chord([pitch.Pitch(p) for p in raw_p], duration=dur_obj)
            if lyric_txt:
                el_new.lyrics.append(note.Lyric(text=lyric_txt))
        else:
            raw_p = str(ev.get("pitch") or "C4").strip()
            el_new = note.Note(pitch.Pitch(raw_p), duration=dur_obj)
            if lyric_txt:
                el_new.lyrics.append(note.Lyric(text=lyric_txt))

        container.insert(offset, el_new)
        offset += ql

    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(dst_xml))

    # Registrar la corrección del usuario en la memoria de aprendizaje OMR
    learned_info = record_user_correction(
        part_name=str(part.partName or f"Parte {part_index}"),
        measure_number=int(measure_number),
        clef_sign=str(getattr(cur_clef, "sign", "G") or "G") if cur_clef is not None else "G",
        key_sharps=int(cur_ks.sharps) if cur_ks is not None else 0,
        time_sig=cur_ts.ratioString if cur_ts is not None else "4/4",
        before_events=before_events,
        after_events=events,
    )

    # Re-renderizar solo el compás editado con Verovio (<0.2s)
    tk = _get_verovio_toolkit()
    has_explicit_meter = m.timeSignature is not None
    ren_img = _render_single_measure_verovio(
        tk,
        deepcopy(m),
        cur_clef or clef.TrebleClef(),
        cur_ks or key.KeySignature(0),
        cur_ts or meter.TimeSignature("4/4"),
        strip_lyrics=False,
        hide_clef_key=True,
        hide_meter=not has_explicit_meter,
        hide_dynamics=False,
    )
    expected_ql = round(float(cur_ts.barDuration.quarterLength), 4) if cur_ts is not None else 4.0
    actual_ql = round(offset, 4)
    return {
        "part_index": part_index,
        "part_name": str(part.partName or f"Parte {part_index}"),
        "measure_number": int(measure_number),
        "expected_ql": expected_ql,
        "actual_ql": actual_ql,
        "rhythm_ok": abs(actual_ql - expected_ql) <= 0.02,
        "rendered_b64": _img_to_b64_png(ren_img),
        "learning": learned_info,
    }
