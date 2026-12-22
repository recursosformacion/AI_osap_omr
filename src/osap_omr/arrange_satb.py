"""Generador automático de arreglos corales SATB a partir de un MusicXML.

Soporta dos modos automáticos:
1. **Extracción desde acompañamiento (`extracted`):** cuando la partitura incluye teclado/órgano
   con acordes (p. ej. *Cançó a la Verge* de Pau Casals), extrae la armonía real de cada tiempo,
   respeta `Voz 2` como Contralto cuando canta, y construye Soprano, Contralto, Tenor y Bajo
   con conducción de voces coral clásica (sin cruces, evitando quintas/octavas paralelas).
2. **Armonización calculada (`harmonized`):** cuando solo existe una melodía monofónica sin
   acompañamiento acordal, analiza la tonalidad y calcula progresiones diatónicas (I, IV, V, vi, ii)
   con conducción de voces a 4 partes.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music21 import chord, clef, converter, key, metadata, meter, note, pitch, stream

from osap_omr.assembler import _postprocess_musicxml_layout

# Tesituras corales cómodas en MIDI
ALTO_RANGE = (55, 74)   # G3 .. D5
TENOR_RANGE = (48, 67)  # C3 .. G4
BASS_RANGE = (43, 62)   # G2 .. D4


@dataclass
class SatbArrangementSummary:
    out_xml: Path
    mode: str  # "extracted" | "harmonized"
    detected_key: str
    measures_count: int
    parts_count: int
    parallel_fifths_avoided: int


def _pitches_at_offset(m: stream.Measure | None, target_offset: float) -> list[int]:
    """Devuelve las alturas MIDI sonando en `target_offset` dentro de un compás."""
    if m is None:
        return []
    found: list[int] = []
    for el in m.recurse().notes:
        off = float(el.offset)
        dur = max(float(el.duration.quarterLength), 0.125)
        if off - 0.01 <= target_offset < off + dur + 0.01:
            if isinstance(el, note.Note):
                found.append(int(el.pitch.midi))
            elif isinstance(el, chord.Chord):
                found.extend(int(p.midi) for p in el.pitches)
    # Fallback: nota/acorde más cercano en offset si el acompañamiento ataca ligeramente antes/después
    if not found:
        best_dist = 999.0
        best_el: Any = None
        for el in m.recurse().notes:
            d = abs(float(el.offset) - target_offset)
            if d < best_dist:
                best_dist = d
                best_el = el
        if best_el is not None:
            if isinstance(best_el, note.Note):
                found.append(int(best_el.pitch.midi))
            elif isinstance(best_el, chord.Chord):
                found.extend(int(p.midi) for p in best_el.pitches)
    return sorted(found)


def _diatonic_triads(score_key: key.Key) -> list[tuple[int, set[int], int]]:
    """Devuelve lista de `(prioridad, {pcs}, fundamental_pc)` para los grados diatónicos principales."""
    scale_pitches = [p.pitchClass for p in score_key.getPitches()[:7]]
    # Grados: I(0), V(4), IV(3), vi(5), ii(1), iii(2)
    order = [(0, 10), (4, 9), (3, 8), (5, 6), (1, 5), (2, 3)]
    triads: list[tuple[int, set[int], int]] = []
    for deg, weight in order:
        root = scale_pitches[deg]
        third = scale_pitches[(deg + 2) % 7]
        fifth = scale_pitches[(deg + 4) % 7]
        triads.append((weight, {root, third, fifth}, root))
    return triads


# Transiciones armónicas funcionales (índice en `triads`: 0=I, 1=V, 2=IV, 3=vi, 4=ii, 5=iii)
_FUNC_TRANSITIONS: dict[tuple[int, int], float] = {
    (0, 2): 3.0,  # I -> IV
    (0, 1): 2.8,  # I -> V
    (0, 3): 2.5,  # I -> vi
    (0, 4): 2.0,  # I -> ii
    (2, 1): 4.0,  # IV -> V
    (2, 0): 2.5,  # IV -> I (plagal)
    (2, 4): 2.0,  # IV -> ii
    (4, 1): 4.2,  # ii -> V
    (3, 4): 3.2,  # vi -> ii
    (3, 2): 3.0,  # vi -> IV
    (3, 1): 2.0,  # vi -> V
    (1, 0): 4.5,  # V -> I (cadencia auténtica)
    (1, 3): 2.4,  # V -> vi (cadencia rota)
    (5, 3): 2.5,  # iii -> vi
    (5, 2): 2.2,  # iii -> IV
}


def pick_chord_for_span(
    span_notes: list[tuple[float, float, int]],
    triads: list[tuple[int, set[int], int]],
    *,
    prev_deg_idx: int | None,
    cadence_role: str | None = None,  # "tonic" | "dominant" | "predominant" | None
    style: str = "classic",
    extra_pcs: set[int] | None = None,
) -> tuple[set[int], int, int]:
    """Elige el acorde más musical para un tramo (compás o medio compás) ignorando notas de paso.

    `span_notes`: lista de `(offset_in_measure, ql, midi_pitch)`.
    Devuelve `(chord_pcs, bass_pc, deg_idx)`.
    """
    if not triads:
        return ({0, 4, 7}, 0, 0)

    # Ponderar cada nota del tramo: tiempos fuertes y duraciones largas mandan sobre notas de paso
    pc_weights: dict[int, float] = {}
    for off, ql, midi_v in span_notes:
        pc = midi_v % 12
        beat_weight = 2.4 if (abs(off) < 0.05 or abs(off - 2.0) < 0.05) else (1.4 if ql >= 1.0 else 0.65)
        pc_weights[pc] = pc_weights.get(pc, 0.0) + max(0.35, ql) * beat_weight

    if extra_pcs:
        for epc in extra_pcs:
            pc_weights[epc] = pc_weights.get(epc, 0.0) + 2.8

    best_idx = 0
    best_score = -1e9
    for idx, (base_w, pcs, _root) in enumerate(triads):
        # Cobertura ponderada de las notas estructurales del tramo
        hit = sum(w for pc, w in pc_weights.items() if pc in pcs)
        miss = sum(w for pc, w in pc_weights.items() if pc not in pcs)
        sc = hit * 3.0 - miss * 1.4 + base_w * 0.35

        # Progresión funcional desde el acorde anterior
        if prev_deg_idx is not None:
            if idx == prev_deg_idx:
                sc += 0.6 if style == "modal_open" else -0.4
            else:
                sc += _FUNC_TRANSITIONS.get((prev_deg_idx, idx), 0.0)

        # Cadencias de frase reales
        if cadence_role == "tonic" and idx == 0:
            sc += 9.0
        elif cadence_role == "dominant" and idx == 1:
            sc += 7.5
        elif cadence_role == "predominant" and idx in (2, 4):
            sc += 3.5

        # En estilo modal/folk, favorecer I, IV, vi y pedal de tónica sobre dominantes cerradas
        if style == "modal_open":
            if idx in (0, 2, 3):
                sc += 1.8
            elif idx == 1:
                sc -= 1.5

        if sc > best_score:
            best_score = sc
            best_idx = idx

    _, chosen_pcs, root_pc = triads[best_idx]
    pcs_out = set(chosen_pcs)
    # Añadir la 7ª menor en cadencia dominante (V7) en estilo clásico/progresivo
    if best_idx == 1 and cadence_role == "dominant" and style != "modal_open":
        pcs_out.add((root_pc + 10) % 12)
    return pcs_out, root_pc, best_idx


def _pick_harmonized_chord(
    soprano_midi: int,
    triads: list[tuple[int, set[int], int]],
    is_final_bar: bool,
    prev_root: int | None,
) -> tuple[set[int], int]:
    """Elige el acorde diatónico más musical que contiene la nota de Soprano."""
    s_pc = soprano_midi % 12
    candidates = [t for t in triads if s_pc in t[1]]
    if not candidates:
        # Nota cromática de paso: acorde mayor/menor sobre la propia nota o tónica
        return triads[0][1], triads[0][2]
    if is_final_bar and s_pc in triads[0][1]:
        return triads[0][1], triads[0][2]

    def _score_triad(t: tuple[int, set[int], int]) -> float:
        weight, _pcs, root = t
        sc = float(weight)
        if prev_root is not None and root == prev_root:
            sc += 0.5  # estabilidad suave dentro del compás
        return sc

    best = max(candidates, key=_score_triad)
    return best[1], best[2]


def _has_parallel_fifth_or_octave(prev_four: tuple[int, int, int, int], curr_four: tuple[int, int, int, int]) -> bool:
    for i in range(4):
        for j in range(i + 1, 4):
            if prev_four[i] == curr_four[i] and prev_four[j] == curr_four[j]:
                continue
            prev_int = abs(prev_four[i] - prev_four[j]) % 12
            curr_int = abs(curr_four[i] - curr_four[j]) % 12
            if curr_int in (0, 7) and prev_int == curr_int:
                # Movimiento paralelo en la misma dirección
                dir_i = curr_four[i] - prev_four[i]
                dir_j = curr_four[j] - prev_four[j]
                if (dir_i > 0 and dir_j > 0) or (dir_i < 0 and dir_j < 0):
                    return True
    return False


def _choose_satb_voicing(
    s_midi: int,
    chord_pcs: set[int],
    bass_pc: int | None,
    *,
    fixed_alto: int | None = None,
    prev_four: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, bool]:
    """Elige `(alto_midi, tenor_midi, bass_midi, avoided_parallel)` con conducción coral óptima."""
    if not chord_pcs:
        chord_pcs = {s_midi % 12, (s_midi - 4) % 12, (s_midi - 7) % 12}

    # Generar candidatos dentro de cada tesitura
    if fixed_alto is not None:
        alto_cands = [fixed_alto]
    else:
        alto_cands = [
            m for m in range(ALTO_RANGE[0], min(ALTO_RANGE[1], s_midi) + 1) if (m % 12) in chord_pcs
        ]
        if not alto_cands:
            alto_cands = [max(ALTO_RANGE[0], min(s_midi - 3, ALTO_RANGE[1]))]

    tenor_cands = [
        m for m in range(TENOR_RANGE[0], min(TENOR_RANGE[1], s_midi - 2) + 1) if (m % 12) in chord_pcs
    ]
    if not tenor_cands:
        tenor_cands = [max(TENOR_RANGE[0], min(s_midi - 7, TENOR_RANGE[1]))]

    bass_cands = [m for m in range(BASS_RANGE[0], BASS_RANGE[1] + 1) if (m % 12) in chord_pcs]
    if not bass_cands:
        bass_cands = [max(BASS_RANGE[0], min(s_midi - 12, BASS_RANGE[1]))]

    best_cost = float("inf")
    best_voicing = (alto_cands[-1], tenor_cands[-1], bass_cands[0])
    saw_parallel = False

    for a in alto_cands:
        if s_midi - a > 12:
            continue
        for t in tenor_cands:
            if t > a or (a - t) > 12:
                continue
            for b in bass_cands:
                if b >= t:
                    continue
                curr = (s_midi, a, t, b)
                cost = 0.0

                # 1. Fidelidad al bajo original
                if bass_pc is not None and (b % 12) != bass_pc:
                    cost += 14.0

                # 2. Riqueza armónica: premiar cubrir el máximo de pitch classes distintas del acorde
                present = {s_midi % 12, a % 12, t % 12, b % 12}
                missing = len(chord_pcs - present)
                cost += missing * 8.0

                # 3. Conducción suave desde el acorde anterior
                if prev_four is not None:
                    cost += (abs(a - prev_four[1]) + abs(t - prev_four[2]) + abs(b - prev_four[3])) * 0.9
                    if _has_parallel_fifth_or_octave(prev_four, curr):
                        cost += 25.0
                        saw_parallel = True
                else:
                    # En el primer acorde, preferir centro cómodo de tesitura
                    cost += abs(a - 65) * 0.15 + abs(t - 58) * 0.15 + abs(b - 50) * 0.15

                if cost < best_cost:
                    best_cost = cost
                    best_voicing = (a, t, b)

    return best_voicing[0], best_voicing[1], best_voicing[2], saw_parallel


def _midi_to_note(midi_val: int, ql: float, score_key: key.Key) -> note.Note:
    p = pitch.Pitch(midi=midi_val)
    # Ajustar enarmonía según la armadura (bemoles vs sostenidos)
    if p.accidental is not None and (
        (score_key.sharps < 0 and p.accidental.alter > 0)
        or (score_key.sharps >= 0 and p.accidental.alter < 0)
    ):
        p = p.getEnharmonic()
    n = note.Note(p)
    n.duration.quarterLength = ql
    return n


def arrange_score_satb(
    in_xml: Path,
    out_xml: Path,
    *,
    keep_accompaniment: bool = False,
) -> SatbArrangementSummary:
    """Genera un arreglo coral SATB a partir de un MusicXML (extrayendo armonía o armonizando)."""
    src = converter.parse(str(in_xml))
    parts = list(src.parts) if hasattr(src, "parts") else [src]
    if not parts:
        raise ValueError("El MusicXML de entrada no contiene partes.")

    score_key = src.analyze("key")
    triads = _diatonic_triads(score_key)

    # Identificar melodía principal, posible 2ª voz y acompañamiento (teclado/órgano)
    melody_part = parts[0]
    second_voice_part: stream.Part | None = None
    accomp_parts: list[stream.Part] = []

    if len(parts) == 4:
        # Convención Voz 1, Voz 2, Teclado (MD), Teclado (MI)
        second_voice_part = parts[1]
        accomp_parts = [parts[2], parts[3]]
    elif len(parts) == 3:
        accomp_parts = [parts[1], parts[2]]
    elif len(parts) == 2:
        accomp_parts = [parts[1]]
    elif len(parts) >= 5:
        second_voice_part = parts[1]
        accomp_parts = parts[-2:]

    # Comprobar si el acompañamiento contiene acordes reales
    has_chords = any(len(list(ap.recurse().getElementsByClass(chord.Chord))) >= 3 for ap in accomp_parts)
    mode = "extracted" if (accomp_parts and has_chords) else "harmonized"

    mel_measures = list(melody_part.getElementsByClass(stream.Measure))
    v2_measures = (
        {int(m.number): m for m in second_voice_part.getElementsByClass(stream.Measure)}
        if second_voice_part is not None
        else {}
    )
    accomp_measures = [
        {int(m.number): m for m in ap.getElementsByClass(stream.Measure)} for ap in accomp_parts
    ]

    satb_defs = [
        ("Soprano", "S", clef.TrebleClef()),
        ("Contralto", "C", clef.TrebleClef()),
        ("Tenor", "T", clef.Treble8vbClef()),
        ("Bajo", "B", clef.BassClef()),
    ]
    out_parts: list[stream.Part] = []
    for idx, (pname, pabbrev, _c) in enumerate(satb_defs, start=1):
        p = stream.Part(id=f"P{idx}")
        p.partName = pname
        p.partAbbreviation = pabbrev
        out_parts.append(p)

    prev_four: tuple[int, int, int, int] | None = None
    prev_root: int | None = None
    parallels_avoided = 0

    for m_idx, m_mel in enumerate(mel_measures):
        m_num = int(m_mel.number)
        is_final = m_idx == len(mel_measures) - 1
        m_v2 = v2_measures.get(m_num)

        built = [stream.Measure(number=m_num) for _ in range(4)]
        if m_idx == 0:
            for vi, (_, _, c_obj) in enumerate(satb_defs):
                built[vi].insert(0, deepcopy(c_obj))
                for ks in m_mel.getElementsByClass(key.KeySignature):
                    built[vi].insert(0, deepcopy(ks))
                for ts in m_mel.getElementsByClass(meter.TimeSignature):
                    built[vi].insert(0, deepcopy(ts))
        else:
            for vi in range(4):
                for ks in m_mel.getElementsByClass(key.KeySignature):
                    built[vi].insert(0, deepcopy(ks))
                for ts in m_mel.getElementsByClass(meter.TimeSignature):
                    built[vi].insert(0, deepcopy(ts))

        for el in m_mel.notesAndRests:
            off = float(el.offset)
            ql = float(el.duration.quarterLength)

            if isinstance(el, note.Rest):
                for vi in range(4):
                    built[vi].insert(off, note.Rest(quarterLength=ql))
                continue

            # Nota de Soprano (si es acorde en melodía, tomar la nota más aguda)
            if isinstance(el, chord.Chord):
                s_midi = max(int(p.midi) for p in el.pitches)
                s_note = _midi_to_note(s_midi, ql, score_key)
            else:
                s_midi = int(el.pitch.midi)
                s_note = deepcopy(el)

            # Si Voz 2 canta en este compás y offset, usarla como Contralto real
            fixed_alto: int | None = None
            v2_pitches = _pitches_at_offset(m_v2, off)
            if v2_pitches:
                cand_a = min(v2_pitches, key=lambda x: abs(x - (s_midi - 4)))
                if ALTO_RANGE[0] <= cand_a <= min(ALTO_RANGE[1], s_midi):
                    fixed_alto = cand_a

            if mode == "extracted":
                acc_midis: list[int] = []
                bass_midis: list[int] = []
                for ap_idx, ap_map in enumerate(accomp_measures):
                    pts = _pitches_at_offset(ap_map.get(m_num), off)
                    acc_midis.extend(pts)
                    if ap_idx == len(accomp_measures) - 1:
                        bass_midis.extend(pts)
                chord_pcs = {m % 12 for m in acc_midis} | {s_midi % 12}
                bass_pc = (min(bass_midis) % 12) if bass_midis else ((min(acc_midis) % 12) if acc_midis else None)
            else:
                chord_pcs, bass_pc = _pick_harmonized_chord(s_midi, triads, is_final, prev_root)
                prev_root = bass_pc

            a_midi, t_midi, b_midi, saw_par = _choose_satb_voicing(
                s_midi,
                chord_pcs,
                bass_pc,
                fixed_alto=fixed_alto,
                prev_four=prev_four,
            )
            if saw_par:
                parallels_avoided += 1
            prev_four = (s_midi, a_midi, t_midi, b_midi)

            a_note = _midi_to_note(a_midi, ql, score_key)
            t_note = _midi_to_note(t_midi, ql, score_key)
            b_note = _midi_to_note(b_midi, ql, score_key)

            # Propagar letras de la melodía a las 4 voces SATB
            if el.lyrics:
                for target_n in (a_note, t_note, b_note):
                    target_n.lyrics = [deepcopy(lyr) for lyr in el.lyrics]

            built[0].insert(off, s_note)
            built[1].insert(off, a_note)
            built[2].insert(off, t_note)
            built[3].insert(off, b_note)

        for vi in range(4):
            out_parts[vi].append(built[vi])

    out_score = stream.Score()
    src_title = (src.metadata.title if src.metadata and src.metadata.title else None) or in_xml.stem
    src_comp = src.metadata.composer if src.metadata and src.metadata.composer else None
    out_title = f"{src_title} (Arreglo SATB)"
    out_subtitle = "Arreglo coral SATB" + (" con acompañamiento" if keep_accompaniment else " a cappella")

    md = metadata.Metadata()
    md.title = out_title
    md.movementName = out_subtitle
    if src_comp:
        md.composer = src_comp
    out_score.metadata = md

    for p in out_parts:
        out_score.append(p)

    if keep_accompaniment and accomp_parts:
        for idx, ap in enumerate(accomp_parts, start=5):
            ap_copy = deepcopy(ap)
            ap_copy.id = f"P{idx}"
            ap_copy.partAbbreviation = "Org."
            out_score.append(ap_copy)

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_score.write("musicxml", fp=str(out_xml))
    _postprocess_musicxml_layout(
        out_xml,
        title=out_title,
        subtitle=out_subtitle,
        composer=src_comp,
        max_staves=len(out_score.parts),
        hidden_measures_by_part_idx={},
        shown_measures_by_part_idx={},
    )

    return SatbArrangementSummary(
        out_xml=out_xml,
        mode=mode,
        detected_key=str(score_key),
        measures_count=len(mel_measures),
        parts_count=len(out_score.parts),
        parallel_fifths_avoided=parallels_avoided,
    )
