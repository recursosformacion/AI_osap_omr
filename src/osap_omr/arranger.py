"""Adaptador y arreglista automático multi-formación a partir de MusicXML.

Soporta 10 formaciones musicales (coro, cámara, orquesta y teclado) más transposición
opcional en semitonos (`-12..+12`):

- `satb`: Coro mixto SATB (a cappella)
- `satb_accomp`: Coro mixto SATB + acompañamiento de teclado
- `ssa`: Coro de voces iguales / femeninas (SSA)
- `ttbb`: Coro de voces graves / masculinas (TTBB)
- `string_quartet`: Cuarteto de cuerda (Vln I, Vln II, Vla, Vc)
- `string_orchestra`: Orquesta de cuerdas (Vln I, Vln II, Vla, Vc, Cb)
- `woodwind_quintet`: Quinteto de viento madera (Fl, Ob, Cl, Hn, Fg)
- `brass_quintet`: Quinteto de metales (Tpt I, Tpt II, Hn, Tbn, Tba)
- `chamber_orchestra`: Orquesta de cámara / reducida (5 vientos + 5 cuerdas)
- `piano_reduction`: Reducción a Piano solo (Mano derecha + Mano izquierda)

Estrategia armónica automática:
1. Si la partitura original ya tiene 4+ voces armónicas (p. ej. un SATB o cuarteto),
   extrae fielmente sus 4 pilares `(S, A, T, B)` respetando la armonía del compositor.
2. Si tiene melodía + teclado/órgano con acordes (p. ej. *Cançó a la Verge*), extrae
   los acordes del acompañamiento con conducción coral evitando 5ªs/8ªs paralelas.
3. Si es una melodía monofónica sin acompañamiento, analiza la tonalidad y calcula
   una armonización diatónica a 4 voces (I, IV, V, vi, ii).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music21 import (
    chord,
    clef,
    converter,
    instrument,
    interval,
    key,
    metadata,
    meter,
    note,
    pitch,
    stream,
)

from osap_omr.arrange_satb import (
    _choose_satb_voicing,
    _diatonic_triads,
    _midi_to_note,
    _pick_harmonized_chord,
    _pitches_at_offset,
    pick_chord_for_span,
)
from osap_omr.assembler import _postprocess_musicxml_layout


CHORAL_STYLES: dict[str, dict[str, str]] = {
    "classic": {
        "id": "classic",
        "label": "Coral clásico (homofónico con cadencias)",
        "description": "Todas las voces cantan el texto juntas con ritmo armónico por compás, cadencias de frase (V7→I) y conducción coral sin 5ªs/8ªs paralelas.",
    },
    "melody_pad": {
        "id": "melody_pad",
        "label": "Melodía + colchón coral (mm / oooh)",
        "description": "Soprano lleva la melodía con letra mientras Contralto, Tenor y Bajo sostienen acordes largos suaves por compás.",
    },
    "progressive": {
        "id": "progressive",
        "label": "Dinámico por secciones (creciendo en textura)",
        "description": "Empieza a 2 voces suaves (S+C), añade colchón masculino en la 2ª sección y abre a Tutti de 4 voces en estribillo y final.",
    },
    "modal_open": {
        "id": "modal_open",
        "label": "Folk / Modal abierto (pedales y cuartas)",
        "description": "Armonía más diáfana para repertorio tradicional o sacro antiguo, con pedales en el Bajo y menor saturación tonal.",
    },
}


def list_styles() -> list[dict[str, str]]:
    return list(CHORAL_STYLES.values())


@dataclass(frozen=True)
class ArrangementPreset:
    id: str
    label: str
    category: str  # "coro" | "camara" | "orquesta" | "teclado"
    description: str
    parts_preview: tuple[str, ...]
    keep_lyrics: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "category": self.category,
            "description": self.description,
            "parts_preview": list(self.parts_preview),
            "keep_lyrics": self.keep_lyrics,
        }


PRESETS: dict[str, ArrangementPreset] = {
    "satb": ArrangementPreset(
        id="satb",
        label="Coro mixto SATB (a cappella)",
        category="coro",
        description="Soprano, Contralto, Tenor (clave de Sol 8vb) y Bajo con conducción coral y letra.",
        parts_preview=("Soprano", "Contralto", "Tenor", "Bajo"),
        keep_lyrics=True,
    ),
    "satb_accomp": ArrangementPreset(
        id="satb_accomp",
        label="Coro mixto SATB + acompañamiento",
        category="coro",
        description="Arreglo SATB conservando el acompañamiento original de piano/órgano (o generando uno armónico).",
        parts_preview=("Soprano", "Contralto", "Tenor", "Bajo", "Piano (MD)", "Piano (MI)"),
        keep_lyrics=True,
    ),
    "ssa": ArrangementPreset(
        id="ssa",
        label="Coro voces blancas / femeninas (SSA)",
        category="coro",
        description="Adaptación a 3 voces iguales (Soprano I, Soprano II, Contralto) en clave de Sol.",
        parts_preview=("Soprano I", "Soprano II", "Contralto"),
        keep_lyrics=True,
    ),
    "ttbb": ArrangementPreset(
        id="ttbb",
        label="Coro voces graves / masculinas (TTBB)",
        category="coro",
        description="Adaptación a 4 voces graves (Tenor I, Tenor II, Barítono, Bajo) en tesitura masculina.",
        parts_preview=("Tenor I", "Tenor II", "Barítono", "Bajo"),
        keep_lyrics=True,
    ),
    "string_quartet": ArrangementPreset(
        id="string_quartet",
        label="Cuarteto de cuerda",
        category="camara",
        description="Violín I, Violín II, Viola (clave de Do en 3ª) y Violonchelo con distribución idiomática.",
        parts_preview=("Violín I", "Violín II", "Viola", "Violonchelo"),
    ),
    "string_orchestra": ArrangementPreset(
        id="string_orchestra",
        label="Orquesta de cuerdas (5 partes)",
        category="orquesta",
        description="Violín I, Violín II, Viola, Violonchelo y Contrabajo (doblando el bajo a la octava grave).",
        parts_preview=("Violín I", "Violín II", "Viola", "Violonchelo", "Contrabajo"),
    ),
    "woodwind_quintet": ArrangementPreset(
        id="woodwind_quintet",
        label="Quinteto de viento madera",
        category="camara",
        description="Flauta, Oboe, Clarinete, Trompa y Fagot en sonido real listos para ensayo.",
        parts_preview=("Flauta", "Oboe", "Clarinete", "Trompa", "Fagot"),
    ),
    "brass_quintet": ArrangementPreset(
        id="brass_quintet",
        label="Quinteto de metales",
        category="camara",
        description="Trompeta I, Trompeta II, Trompa, Trombón y Tuba con sonoridad equilibrada.",
        parts_preview=("Trompeta I", "Trompeta II", "Trompa", "Trombón", "Tuba"),
    ),
    "chamber_orchestra": ArrangementPreset(
        id="chamber_orchestra",
        label="Orquesta de cámara / reducida",
        category="orquesta",
        description="Maderas (Fl, Ob, Cl, Fg), Trompa y Cuerdas completas (Vln I/II, Vla, Vc, Cb) con orquestación equilibrada.",
        parts_preview=(
            "Flauta",
            "Oboe",
            "Clarinete",
            "Fagot",
            "Trompa",
            "Violín I",
            "Violín II",
            "Viola",
            "Violonchelo",
            "Contrabajo",
        ),
    ),
    "piano_reduction": ArrangementPreset(
        id="piano_reduction",
        label="Reducción a Piano solo",
        category="teclado",
        description="Condensa la obra en dos pentagramas (Mano derecha + Mano izquierda) para ensayo o lectura a vista.",
        parts_preview=("Piano (MD)", "Piano (MI)"),
    ),
}


def list_presets() -> list[dict[str, Any]]:
    """Devuelve el catálogo de formaciones disponibles listo para serializar en JSON."""
    return [p.to_dict() for p in PRESETS.values()]


@dataclass
class ArrangementSummary:
    out_xml: Path
    preset: str
    preset_label: str
    mode: str  # "direct_4voice" | "extracted" | "harmonized"
    detected_key: str
    transpose_semitones: int
    measures_count: int
    parts_count: int
    parallel_fifths_avoided: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "preset_label": self.preset_label,
            "mode": self.mode,
            "detected_key": self.detected_key,
            "transpose_semitones": self.transpose_semitones,
            "measures_count": self.measures_count,
            "parts_count": self.parts_count,
            "parallel_fifths_avoided": self.parallel_fifths_avoided,
        }


@dataclass
class _BeatEvent:
    """Un instante rítmico en los 4 pilares armónicos `(s, a, t, b)`."""

    offset: float
    ql: float
    is_rest: bool
    s: int | None = None
    a: int | None = None
    t: int | None = None
    b: int | None = None
    lyrics: list[Any] | None = None


@dataclass
class _MeasureTimeline:
    number: int
    ts_ratio: str | None
    key_sharps: int | None
    events: list[_BeatEvent]


def _clamp_to_range(midi_val: int, lo: int, hi: int) -> int:
    """Ajusta una nota por octavas para que caiga cómodamente dentro de `[lo, hi]`."""
    val = midi_val
    while val < lo:
        val += 12
    while val > hi:
        val -= 12
    return max(lo, min(hi, val))


def _first_pitch_midi(m: stream.Measure | None, target_offset: float) -> int | None:
    pitches = _pitches_at_offset(m, target_offset)
    return pitches[-1] if pitches else None


def _lowest_pitch_midi(m: stream.Measure | None, target_offset: float) -> int | None:
    pitches = _pitches_at_offset(m, target_offset)
    return pitches[0] if pitches else None


def _extract_four_voice_timeline(
    src: stream.Score,
    *,
    style: str = "classic",
) -> tuple[list[_MeasureTimeline], key.Key, str, int, list[stream.Part], int | None]:
    """Extrae una línea temporal uniforme de 4 pilares armónicos `(S, A, T, B)` desde cualquier Score.

    Soporta 5 estrategias automáticas según la partitura origen:
    - `direct_4voice`: ya hay 4+ voces independientes.
    - `expanded_3v`: 3 voces a cappella (ej. SSA/SAB) → conserva las 3 intactas y sintetiza el Bajo.
    - `expanded_2v`: 2 voces a cappella (dueto SA) → conserva las 2 intactas y sintetiza Tenor y Bajo.
    - `extracted`: melodía + teclado/órgano con acordes → extrae la armonía real del acompañamiento.
    - `harmonized`: melodía monofónica → ritmo armónico por compás/medio compás + cadencias reales.
    """
    parts = list(src.parts) if hasattr(src, "parts") else [src]
    if not parts:
        raise ValueError("El MusicXML de entrada no contiene partes.")

    score_key = src.analyze("key")
    triads = _diatonic_triads(score_key)
    eff_style = style if style in CHORAL_STYLES else "classic"

    melody_part = parts[0]
    second_voice_part: stream.Part | None = None
    accomp_parts: list[stream.Part] = []

    def _part_has_chords(pt: stream.Part) -> bool:
        return len(list(pt.recurse().getElementsByClass(chord.Chord))) >= 4

    p3_has_chords = len(parts) >= 4 and (_part_has_chords(parts[2]) or _part_has_chords(parts[3]))
    direct_4voice = len(parts) >= 4 and not p3_has_chords
    expanded_3v = len(parts) == 3 and not _part_has_chords(parts[1]) and not _part_has_chords(parts[2])
    expanded_2v = len(parts) == 2 and not _part_has_chords(parts[1])

    if not direct_4voice and not expanded_3v and not expanded_2v:
        if len(parts) == 4:
            second_voice_part = parts[1]
            accomp_parts = [parts[2], parts[3]]
        elif len(parts) == 3:
            accomp_parts = [parts[1], parts[2]]
        elif len(parts) == 2:
            accomp_parts = [parts[1]]
        elif len(parts) >= 5:
            second_voice_part = parts[1]
            accomp_parts = parts[-2:]

    has_chords = any(len(list(ap.recurse().getElementsByClass(chord.Chord))) >= 3 for ap in accomp_parts)
    if direct_4voice:
        mode = "direct_4voice"
    elif expanded_3v:
        mode = "expanded_3v"
    elif expanded_2v:
        mode = "expanded_2v"
    elif accomp_parts and has_chords:
        mode = "extracted"
    else:
        mode = "harmonized"

    mel_measures = list(melody_part.getElementsByClass(stream.Measure))
    total_bars = max(1, len(mel_measures))
    p2_measures = list(parts[1].getElementsByClass(stream.Measure)) if len(parts) >= 2 else []
    p3_measures = list(parts[2].getElementsByClass(stream.Measure)) if len(parts) >= 3 else []
    p4_measures = list(parts[3].getElementsByClass(stream.Measure)) if len(parts) >= 4 else []
    v2_measures = list(second_voice_part.getElementsByClass(stream.Measure)) if second_voice_part else []
    acc_measures = [list(ap.getElementsByClass(stream.Measure)) for ap in accomp_parts]

    timelines: list[_MeasureTimeline] = []
    prev_four: tuple[int, int, int, int] | None = None
    prev_deg_idx: int | None = None
    parallels_avoided = 0

    for idx, mm in enumerate(mel_measures):
        m_num = int(mm.number) if mm.number is not None else idx + 1
        ts_ratio = mm.timeSignature.ratioString if mm.timeSignature is not None else None
        ks_val = int(mm.keySignature.sharps) if mm.keySignature is not None else None
        bar_ql = float(mm.barDuration.quarterLength) if getattr(mm, "barDuration", None) else 4.0
        is_final = idx == total_bars - 1
        is_penultimate = idx == total_bars - 2

        # Rol cadencial de frase (cada 4 compases semicadencia V, cada 8 / final auténtica V7 -> I)
        bar_1 = idx + 1
        bar_cadence_role: str | None = None
        if is_final:
            bar_cadence_role = "tonic"
        elif is_penultimate or (bar_1 % 4 == 0 and bar_1 % 8 != 0):
            bar_cadence_role = "dominant"
        elif bar_1 % 8 == 0:
            bar_cadence_role = "tonic"
        elif bar_1 % 4 == 3:
            bar_cadence_role = "predominant"

        # Recolectar notas del compás para calcular ritmo armónico (1 acorde por compás en 2/4 o 3/4,
        # o 2 tramos en 4/4 si hay movimiento armónico en la segunda mitad)
        v_src = mm.voices[0] if mm.voices else mm
        raw_els = list(v_src.notesAndRests)
        use_half_bar = bar_ql >= 3.9 and eff_style in ("classic", "progressive")
        half_split = bar_ql / 2.0

        span_chords: dict[int, tuple[set[int], int]] = {}
        if mode in ("harmonized", "expanded_2v", "expanded_3v"):
            n_spans = 2 if use_half_bar else 1
            for sp_i in range(n_spans):
                sp_lo = 0.0 if sp_i == 0 else half_split
                sp_hi = half_split if (n_spans == 2 and sp_i == 0) else bar_ql + 0.5
                sp_notes: list[tuple[float, float, int]] = []
                extra_pcs: set[int] = set()
                for el in raw_els:
                    if isinstance(el, note.Rest):
                        continue
                    off = float(el.offset)
                    if sp_lo - 0.01 <= off < sp_hi:
                        ql = float(el.duration.quarterLength)
                        sm = int(el.pitches[-1].midi) if isinstance(el, chord.Chord) else int(el.pitch.midi)
                        sp_notes.append((off, ql, sm))
                        if mode in ("expanded_2v", "expanded_3v") and idx < len(p2_measures):
                            for p2m in _pitches_at_offset(p2_measures[idx], off):
                                extra_pcs.add(p2m % 12)
                        if mode == "expanded_3v" and idx < len(p3_measures):
                            for p3m in _pitches_at_offset(p3_measures[idx], off):
                                extra_pcs.add(p3m % 12)

                sp_cadence = bar_cadence_role
                if n_spans == 2 and sp_i == 0 and bar_cadence_role == "dominant":
                    sp_cadence = "predominant"
                elif n_spans == 2 and sp_i == 1 and is_final:
                    sp_cadence = "tonic"

                if sp_notes:
                    c_pcs, r_pc, prev_deg_idx = pick_chord_for_span(
                        sp_notes,
                        triads,
                        prev_deg_idx=prev_deg_idx,
                        cadence_role=sp_cadence,
                        style=eff_style,
                        extra_pcs=extra_pcs or None,
                    )
                    span_chords[sp_i] = (c_pcs, r_pc)
                else:
                    span_chords[sp_i] = (triads[0][1], triads[0][2])

        events: list[_BeatEvent] = []
        for el in raw_els:
            ql = float(el.duration.quarterLength)
            if ql <= 0.0:
                continue
            off = float(el.offset)

            if isinstance(el, note.Rest):
                events.append(_BeatEvent(offset=off, ql=ql, is_rest=True))
                continue

            s_midi = int(el.pitches[-1].midi) if isinstance(el, chord.Chord) else int(el.pitch.midi)
            lyrics_copy = [deepcopy(lyr) for lyr in el.lyrics] if el.lyrics else None
            avoided = False

            if direct_4voice:
                a_m = _first_pitch_midi(p2_measures[idx] if idx < len(p2_measures) else None, off)
                t_m = _first_pitch_midi(p3_measures[idx] if idx < len(p3_measures) else None, off)
                b_m = _lowest_pitch_midi(p4_measures[idx] if idx < len(p4_measures) else None, off)
                if a_m is not None and t_m is not None and b_m is not None:
                    events.append(
                        _BeatEvent(
                            offset=off, ql=ql, is_rest=False, s=s_midi, a=a_m, t=t_m, b=b_m, lyrics=lyrics_copy
                        )
                    )
                    prev_four = (s_midi, a_m, t_m, b_m)
                    continue
                chord_pcs = {p % 12 for p in (s_midi, a_m, t_m, b_m) if p is not None}
                if len(chord_pcs) < 3:
                    chord_pcs, _root = _pick_harmonized_chord(s_midi, triads, is_final, None)
                a_v, t_v, b_v, avoided = _choose_satb_voicing(
                    s_midi,
                    chord_pcs,
                    b_m % 12 if b_m is not None else None,
                    fixed_alto=a_m,
                    prev_four=prev_four,
                )
            elif expanded_3v:
                # Conservar intactas P1 (Soprano), P2 (Contralto) y P3 (Tenor) y sintetizar solo el Bajo
                a_m = _first_pitch_midi(p2_measures[idx] if idx < len(p2_measures) else None, off)
                t_m = _lowest_pitch_midi(p3_measures[idx] if idx < len(p3_measures) else None, off)
                sp_i = 1 if (use_half_bar and off >= half_split) else 0
                c_pcs, r_pc = span_chords.get(sp_i, (triads[0][1], triads[0][2]))
                chord_pcs = set(c_pcs) | {p % 12 for p in (s_midi, a_m, t_m) if p is not None}
                a_v, t_v, b_v, avoided = _choose_satb_voicing(
                    s_midi,
                    chord_pcs,
                    r_pc,
                    fixed_alto=a_m if (a_m is not None and 52 <= a_m <= s_midi) else None,
                    prev_four=prev_four,
                )
                if t_m is not None and 48 <= t_m <= a_v:
                    t_v = t_m
                    if b_v >= t_v:
                        b_v = max(41, b_v - 12)
            elif expanded_2v:
                # Conservar intactas P1 (Soprano) y P2 (Contralto) y sintetizar Tenor + Bajo
                a_m = _first_pitch_midi(p2_measures[idx] if idx < len(p2_measures) else None, off)
                sp_i = 1 if (use_half_bar and off >= half_split) else 0
                c_pcs, r_pc = span_chords.get(sp_i, (triads[0][1], triads[0][2]))
                chord_pcs = set(c_pcs) | {p % 12 for p in (s_midi, a_m) if p is not None}
                a_v, t_v, b_v, avoided = _choose_satb_voicing(
                    s_midi,
                    chord_pcs,
                    r_pc,
                    fixed_alto=a_m if (a_m is not None and 52 <= a_m <= s_midi) else None,
                    prev_four=prev_four,
                )
            else:
                fixed_alto: int | None = None
                if v2_measures and idx < len(v2_measures):
                    v2_pitches = _pitches_at_offset(v2_measures[idx], off)
                    if v2_pitches:
                        cand = v2_pitches[-1]
                        if 50 <= cand <= s_midi + 2:
                            fixed_alto = min(cand, s_midi)

                chord_pcs = set()
                bass_pc: int | None = None
                if mode == "extracted":
                    all_acc_pitches: list[int] = []
                    for ap_ms in acc_measures:
                        if idx < len(ap_ms):
                            all_acc_pitches.extend(_pitches_at_offset(ap_ms[idx], off))
                    if all_acc_pitches:
                        all_acc_pitches.sort()
                        bass_pc = all_acc_pitches[0] % 12
                        chord_pcs = {p % 12 for p in all_acc_pitches}
                if not chord_pcs:
                    sp_i = 1 if (use_half_bar and off >= half_split) else 0
                    chord_pcs, bass_pc = span_chords.get(sp_i, (triads[0][1], triads[0][2]))

                a_v, t_v, b_v, avoided = _choose_satb_voicing(
                    s_midi,
                    chord_pcs,
                    bass_pc,
                    fixed_alto=fixed_alto,
                    prev_four=prev_four,
                )

            if avoided:
                parallels_avoided += 1
            prev_four = (s_midi, a_v, t_v, b_v)
            events.append(
                _BeatEvent(offset=off, ql=ql, is_rest=False, s=s_midi, a=a_v, t=t_v, b=b_v, lyrics=lyrics_copy)
            )

        timelines.append(_MeasureTimeline(number=m_num, ts_ratio=ts_ratio, key_sharps=ks_val, events=events))

    # Si existe una 2ª voz que entra más tarde (ej. Cançó a la Verge: Voz 2 entra en compás 11),
    # devolver ese compás de entrada para que el estilo 'progressive' abra a 4 voces exactamente ahí.
    v2_entry_idx: int | None = None
    if v2_measures:
        first_v2 = next(
            (i for i, vm in enumerate(v2_measures) if len(list(vm.recurse().notes)) > 0),
            None,
        )
        if first_v2 is not None and first_v2 >= 3:
            v2_entry_idx = first_v2

    return timelines, score_key, mode, parallels_avoided, accomp_parts, v2_entry_idx


@dataclass(frozen=True)
class _PartSpec:
    part_id: str
    name: str
    abbrev: str
    clef_cls: type[clef.Clef]
    inst_cls: type[instrument.Instrument]
    voice_slot: str  # "s" | "a" | "t" | "b" | "b_oct" | "s_oct" | "horn_pad" | "piano_rh" | "piano_lh"
    midi_range: tuple[int, int]
    with_lyrics: bool = False


def _specs_for_preset(preset_id: str) -> list[_PartSpec]:
    if preset_id in ("satb", "satb_accomp"):
        return [
            _PartSpec("P1", "Soprano", "S", clef.TrebleClef, instrument.Soprano, "s", (60, 81), True),
            _PartSpec("P2", "Contralto", "C", clef.TrebleClef, instrument.Alto, "a", (55, 74), True),
            _PartSpec("P3", "Tenor", "T", clef.Treble8vbClef, instrument.Tenor, "t", (48, 67), True),
            _PartSpec("P4", "Bajo", "B", clef.BassClef, instrument.Bass, "b", (41, 62), True),
        ]
    if preset_id == "ssa":
        return [
            _PartSpec("P1", "Soprano I", "S I", clef.TrebleClef, instrument.Soprano, "s", (62, 81), True),
            _PartSpec("P2", "Soprano II", "S II", clef.TrebleClef, instrument.Soprano, "a", (58, 76), True),
            _PartSpec("P3", "Contralto", "C", clef.TrebleClef, instrument.Alto, "t", (55, 72), True),
        ]
    if preset_id == "ttbb":
        return [
            _PartSpec("P1", "Tenor I", "T I", clef.Treble8vbClef, instrument.Tenor, "s", (52, 69), True),
            _PartSpec("P2", "Tenor II", "T II", clef.Treble8vbClef, instrument.Tenor, "a", (48, 65), True),
            _PartSpec("P3", "Barítono", "Bar", clef.BassClef, instrument.Baritone, "t", (45, 62), True),
            _PartSpec("P4", "Bajo", "B", clef.BassClef, instrument.Bass, "b", (40, 57), True),
        ]
    if preset_id == "string_quartet":
        return [
            _PartSpec("P1", "Violín I", "Vln I", clef.TrebleClef, instrument.Violin, "s", (60, 88)),
            _PartSpec("P2", "Violín II", "Vln II", clef.TrebleClef, instrument.Violin, "a", (55, 79)),
            _PartSpec("P3", "Viola", "Vla", clef.AltoClef, instrument.Viola, "t", (48, 72)),
            _PartSpec("P4", "Violonchelo", "Vc", clef.BassClef, instrument.Violoncello, "b", (36, 64)),
        ]
    if preset_id == "string_orchestra":
        return [
            _PartSpec("P1", "Violín I", "Vln I", clef.TrebleClef, instrument.Violin, "s", (60, 88)),
            _PartSpec("P2", "Violín II", "Vln II", clef.TrebleClef, instrument.Violin, "a", (55, 79)),
            _PartSpec("P3", "Viola", "Vla", clef.AltoClef, instrument.Viola, "t", (48, 72)),
            _PartSpec("P4", "Violonchelo", "Vc", clef.BassClef, instrument.Violoncello, "b", (36, 64)),
            _PartSpec("P5", "Contrabajo", "Cb", clef.BassClef, instrument.Contrabass, "b_oct", (28, 52)),
        ]
    if preset_id == "woodwind_quintet":
        return [
            _PartSpec("P1", "Flauta", "Fl", clef.TrebleClef, instrument.Flute, "s_oct", (64, 91)),
            _PartSpec("P2", "Oboe", "Ob", clef.TrebleClef, instrument.Oboe, "s", (60, 84)),
            _PartSpec("P3", "Clarinete", "Cl", clef.TrebleClef, instrument.Clarinet, "a", (52, 79)),
            _PartSpec("P4", "Trompa", "Hn", clef.TrebleClef, instrument.Horn, "t", (48, 69)),
            _PartSpec("P5", "Fagot", "Fg", clef.BassClef, instrument.Bassoon, "b", (36, 62)),
        ]
    if preset_id == "brass_quintet":
        return [
            _PartSpec("P1", "Trompeta I", "Tpt I", clef.TrebleClef, instrument.Trumpet, "s", (58, 82)),
            _PartSpec("P2", "Trompeta II", "Tpt II", clef.TrebleClef, instrument.Trumpet, "a", (55, 76)),
            _PartSpec("P3", "Trompa", "Hn", clef.TrebleClef, instrument.Horn, "t", (48, 69)),
            _PartSpec("P4", "Trombón", "Tbn", clef.BassClef, instrument.Trombone, "b", (40, 64)),
            _PartSpec("P5", "Tuba", "Tba", clef.BassClef, instrument.Tuba, "b_oct", (29, 53)),
        ]
    if preset_id == "chamber_orchestra":
        return [
            _PartSpec("P1", "Flauta", "Fl", clef.TrebleClef, instrument.Flute, "s_oct", (67, 91)),
            _PartSpec("P2", "Oboe", "Ob", clef.TrebleClef, instrument.Oboe, "s", (60, 84)),
            _PartSpec("P3", "Clarinete", "Cl", clef.TrebleClef, instrument.Clarinet, "a", (53, 79)),
            _PartSpec("P4", "Fagot", "Fg", clef.BassClef, instrument.Bassoon, "b", (36, 62)),
            _PartSpec("P5", "Trompa", "Hn", clef.TrebleClef, instrument.Horn, "horn_pad", (48, 69)),
            _PartSpec("P6", "Violín I", "Vln I", clef.TrebleClef, instrument.Violin, "s", (60, 88)),
            _PartSpec("P7", "Violín II", "Vln II", clef.TrebleClef, instrument.Violin, "a", (55, 79)),
            _PartSpec("P8", "Viola", "Vla", clef.AltoClef, instrument.Viola, "t", (48, 72)),
            _PartSpec("P9", "Violonchelo", "Vc", clef.BassClef, instrument.Violoncello, "b", (36, 64)),
            _PartSpec("P10", "Contrabajo", "Cb", clef.BassClef, instrument.Contrabass, "b_oct", (28, 52)),
        ]
    if preset_id == "piano_reduction":
        return [
            _PartSpec("P1", "Piano (MD)", "Pno.", clef.TrebleClef, instrument.Piano, "piano_rh", (55, 88)),
            _PartSpec("P2", "Piano (MI)", "Pno.", clef.BassClef, instrument.Piano, "piano_lh", (33, 62)),
        ]
    raise ValueError(f"Formación no soportada: {preset_id}")


def _build_part_from_timeline(
    spec: _PartSpec,
    timelines: list[_MeasureTimeline],
    score_key: key.Key,
    *,
    style: str = "classic",
    v2_entry_idx: int | None = None,
) -> stream.Part:
    part = stream.Part(id=spec.part_id)
    part.partName = spec.name
    part.partAbbreviation = spec.abbrev
    inst = spec.inst_cls()
    inst.partName = spec.name
    inst.partAbbreviation = spec.abbrev
    part.insert(0, inst)

    total_bars = max(1, len(timelines))
    is_accompanying_voice = spec.with_lyrics and spec.voice_slot in ("a", "t", "b")
    is_low_voice = spec.with_lyrics and spec.voice_slot in ("t", "b")

    for idx, tl in enumerate(timelines):
        m = stream.Measure(number=tl.number)
        if idx == 0:
            m.insert(0, spec.clef_cls())
            ks = key.KeySignature(tl.key_sharps if tl.key_sharps is not None else score_key.sharps)
            m.insert(0, ks)
            m.insert(0, meter.TimeSignature(tl.ts_ratio or "4/4"))
        else:
            if tl.ts_ratio:
                m.insert(0, meter.TimeSignature(tl.ts_ratio))
            if tl.key_sharps is not None:
                m.insert(0, key.KeySignature(tl.key_sharps))

        total_ql = sum(ev.ql for ev in tl.events) or 4.0

        # Si la partitura original tiene una 2ª voz que entra más tarde (ej. compás 11 en Cançó a la Verge),
        # respetar el silencio de C, T y B hasta esa entrada en TODOS los estilos corales y abrir a 4 voces ahí.
        if v2_entry_idx is not None and idx < v2_entry_idx and is_accompanying_voice:
            m.insert(0.0, note.Rest(quarterLength=total_ql))
            part.append(m)
            continue

        # Estilo 'progressive' (cuando no hay entrada diferida de Voz 2):
        # 25 % dúo S+C -> 25 % colchón T+B -> 50 % Tutti a 4 voces.
        if style == "progressive" and v2_entry_idx is None and total_bars >= 8 and is_low_voice:
            ratio = idx / total_bars
            if ratio < 0.25:
                m.insert(0.0, note.Rest(quarterLength=total_ql))
                part.append(m)
                continue
            if ratio < 0.50:
                first_s = next((ev for ev in tl.events if not ev.is_rest), None)
                if first_s is None:
                    m.insert(0.0, note.Rest(quarterLength=total_ql))
                else:
                    raw_m = (first_s.t or 55) if spec.voice_slot == "t" else (first_s.b or 48)
                    n_pad = _midi_to_note(_clamp_to_range(raw_m, *spec.midi_range), total_ql, score_key)
                    if idx == int(total_bars * 0.25) or idx % 4 == 0:
                        n_pad.addLyric("mm")
                    m.insert(0.0, n_pad)
                part.append(m)
                continue

        # Estilo 'melody_pad': C, T y B sostienen acordes largos suaves ('mm') por compás mientras S canta la letra
        if style == "melody_pad" and is_accompanying_voice:
            first_s = next((ev for ev in tl.events if not ev.is_rest), None)
            if first_s is None:
                m.insert(0.0, note.Rest(quarterLength=total_ql))
            else:
                slot_val = (
                    (first_s.a or 62)
                    if spec.voice_slot == "a"
                    else ((first_s.t or 55) if spec.voice_slot == "t" else (first_s.b or 48))
                )
                n_pad = _midi_to_note(_clamp_to_range(slot_val, *spec.midi_range), total_ql, score_key)
                if idx == 0 or idx % 4 == 0:
                    n_pad.addLyric("mm")
                m.insert(0.0, n_pad)
            part.append(m)
            continue

        # Estilo 'modal_open': el Bajo sostiene pedales abiertos por compás
        if style == "modal_open" and spec.with_lyrics and spec.voice_slot == "b":
            first_s = next((ev for ev in tl.events if not ev.is_rest), None)
            if first_s is None:
                m.insert(0.0, note.Rest(quarterLength=total_ql))
            else:
                n_ped = _midi_to_note(_clamp_to_range(first_s.b or 48, *spec.midi_range), total_ql, score_key)
                if first_s.lyrics:
                    n_ped.lyrics.append(deepcopy(first_s.lyrics[0]))
                m.insert(0.0, n_ped)
            part.append(m)
            continue

        if spec.voice_slot == "horn_pad":
            # La trompa sostiene un pedal armónico suave por compás usando la primera nota de Tenor/Alto
            first_sounding = next((ev for ev in tl.events if not ev.is_rest and ev.t is not None), None)
            total_ql = sum(ev.ql for ev in tl.events) or 4.0
            if first_sounding is None:
                m.insert(0.0, note.Rest(quarterLength=total_ql))
            else:
                midi_v = _clamp_to_range(first_sounding.t or 60, *spec.midi_range)
                m.insert(0.0, _midi_to_note(midi_v, total_ql, score_key))
            part.append(m)
            continue

        for ev in tl.events:
            if ev.is_rest:
                m.insert(ev.offset, note.Rest(quarterLength=ev.ql))
                continue

            if spec.voice_slot == "piano_rh":
                rh_midis = sorted(
                    {
                        _clamp_to_range(ev.s or 67, *spec.midi_range),
                        _clamp_to_range(ev.a or 62, *spec.midi_range),
                    }
                )
                # Evitar intervalos > octava en mano derecha
                if len(rh_midis) == 2 and rh_midis[1] - rh_midis[0] > 12:
                    rh_midis = [rh_midis[1]]
                if len(rh_midis) == 1:
                    m.insert(ev.offset, _midi_to_note(rh_midis[0], ev.ql, score_key))
                else:
                    ch = chord.Chord([pitch.Pitch(midi=v) for v in rh_midis])
                    ch.duration.quarterLength = ev.ql
                    m.insert(ev.offset, ch)
                continue

            if spec.voice_slot == "piano_lh":
                lh_midis = sorted(
                    {
                        _clamp_to_range(ev.b or 48, *spec.midi_range),
                        _clamp_to_range(ev.t or 55, *spec.midi_range),
                    }
                )
                if len(lh_midis) == 2 and lh_midis[1] - lh_midis[0] > 12:
                    lh_midis = [lh_midis[0]]
                if len(lh_midis) == 1:
                    m.insert(ev.offset, _midi_to_note(lh_midis[0], ev.ql, score_key))
                else:
                    ch = chord.Chord([pitch.Pitch(midi=v) for v in lh_midis])
                    ch.duration.quarterLength = ev.ql
                    m.insert(ev.offset, ch)
                continue

            raw_midi: int
            if spec.voice_slot == "s":
                raw_midi = ev.s or 67
            elif spec.voice_slot == "s_oct":
                raw_midi = (ev.s or 67) + 12
            elif spec.voice_slot == "a":
                raw_midi = ev.a or 62
            elif spec.voice_slot == "t":
                raw_midi = ev.t or 55
            elif spec.voice_slot == "b":
                raw_midi = ev.b or 48
            elif spec.voice_slot == "b_oct":
                raw_midi = (ev.b or 48) - 12
            else:
                raw_midi = ev.s or 67

            clamped = _clamp_to_range(raw_midi, *spec.midi_range)
            n = _midi_to_note(clamped, ev.ql, score_key)
            if spec.with_lyrics and ev.lyrics:
                for lyr in ev.lyrics:
                    n.lyrics.append(deepcopy(lyr))
            m.insert(ev.offset, n)

        part.append(m)

    return part


def arrange_score(
    in_xml: Path,
    out_xml: Path,
    *,
    preset: str = "satb",
    transpose_semitones: int = 0,
    style: str = "classic",
) -> ArrangementSummary:
    """Adapta un MusicXML a cualquiera de los presets definidos en `PRESETS`."""
    if preset not in PRESETS:
        raise ValueError(f"Formación desconocida '{preset}'. Válidas: {', '.join(PRESETS)}")
    if not -12 <= transpose_semitones <= 12:
        raise ValueError("La transposición debe estar entre -12 y +12 semitonos.")

    eff_style = style if style in CHORAL_STYLES else "classic"
    preset_meta = PRESETS[preset]
    src = converter.parse(str(in_xml))
    if transpose_semitones != 0:
        src = src.transpose(interval.Interval(transpose_semitones))

    timelines, score_key, mode, parallels_avoided, accomp_parts, v2_entry_idx = _extract_four_voice_timeline(
        src, style=eff_style
    )

    out_score = stream.Score()
    out_score.metadata = metadata.Metadata()
    base_title = (src.metadata.title if src.metadata and src.metadata.title else in_xml.stem) or "Partitura"
    trans_suffix = f" ({transpose_semitones:+d} st)" if transpose_semitones != 0 else ""
    out_score.metadata.title = f"{base_title} — {preset_meta.label}{trans_suffix}"
    if src.metadata and src.metadata.composer:
        out_score.metadata.composer = src.metadata.composer

    specs = _specs_for_preset(preset)
    for sp in specs:
        out_score.insert(
            0, _build_part_from_timeline(sp, timelines, score_key, style=eff_style, v2_entry_idx=v2_entry_idx)
        )

    # Para SATB + acompañamiento, conservar el acompañamiento original o generar piano armónico
    if preset == "satb_accomp":
        if accomp_parts:
            for j, ap in enumerate(accomp_parts, start=len(specs) + 1):
                ap_copy = deepcopy(ap)
                ap_copy.id = f"P{j}"
                out_score.insert(0, ap_copy)
        else:
            for sp in _specs_for_preset("piano_reduction"):
                sp_shifted = _PartSpec(
                    part_id=f"P{len(out_score.parts) + 1}",
                    name=sp.name,
                    abbrev=sp.abbrev,
                    clef_cls=sp.clef_cls,
                    inst_cls=sp.inst_cls,
                    voice_slot=sp.voice_slot,
                    midi_range=sp.midi_range,
                )
                out_score.insert(0, _build_part_from_timeline(sp_shifted, timelines, score_key))

    out_title = f"{base_title} — {preset_meta.label}{trans_suffix}"
    out_subtitle = f"Adaptación automática ({mode}) · {score_key}"
    src_comp = src.metadata.composer if src.metadata and src.metadata.composer else None
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_score.write("musicxml", fp=str(out_xml))
    _postprocess_musicxml_layout(
        out_xml,
        title=out_title,
        subtitle=out_subtitle,
        composer=src_comp,
        max_staves=len(list(out_score.parts)),
        hidden_measures_by_part_idx={},
        shown_measures_by_part_idx={},
    )

    return ArrangementSummary(
        out_xml=out_xml,
        preset=preset,
        preset_label=preset_meta.label,
        mode=mode,
        detected_key=str(score_key),
        transpose_semitones=transpose_semitones,
        measures_count=len(timelines),
        parts_count=len(list(out_score.parts)),
        parallel_fifths_avoided=parallels_avoided,
    )
