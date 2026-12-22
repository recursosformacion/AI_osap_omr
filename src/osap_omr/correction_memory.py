"""Memoria persistente de aprendizaje a partir de correcciones del usuario en el Comparador Visual.

Cada vez que un usuario corrige un compás en el corrector rápido (`measure_editor.py`), este módulo:
1. Guarda el par `(antes, después)` con su contexto musical (cuerda, clave, armadura, compás)
   en `output/learning/corrections_log.jsonl` (historial auditable).
2. Destila reglas deterministas y seguras en `output/learning/learned_rules.json`:
   - `accidental_biases`: alteraciones olvidadas recurrentes en una armadura concreta (umbral >= 2).
   - `octave_biases`: errores recurrentes de octava (±12) por cuerda y clave (umbral >= 2).
   - `exact_measure_fixes`: correcciones exactas de un patrón de compás idéntico (motivos repetidos).
3. En futuras conversiones OMR, `apply_learned_corrections(xml_path)` aplica automáticamente esas
   reglas aprendidas sin inventar notas ni degradar la partitura.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from music21 import converter, duration, note, pitch, stream

_LOCK = threading.Lock()
_MIN_PATTERN_SUPPORT = 2


def default_learning_dir() -> Path:
    env = os.getenv("OSAP_OMR_LEARNING_DIR", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "output" / "learning"


def _voice_role(part_name: str) -> str:
    low = (part_name or "").lower()
    for key_r in ("soprano", "mezzo", "contralto", "alto", "tenor", "bajo", "bass", "piano", "voz"):
        if key_r in low:
            return "contralto" if key_r == "alto" else ("bajo" if key_r == "bass" else key_r)
    return "other"


def _events_signature(events: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for ev in events:
        k = str(ev.get("kind") or "note")
        p = str(ev.get("pitch") or "") if k != "rest" else "R"
        q = round(float(ev.get("duration_ql") or 1.0), 3)
        parts.append(f"{k}:{p}:{q}")
    return "|".join(parts)


def _load_rules(learning_dir: Path) -> dict[str, Any]:
    rules_path = learning_dir / "learned_rules.json"
    if rules_path.is_file():
        try:
            data = json.loads(rules_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "total_corrections": 0,
        "accidental_counts": {},  # "sharps|before_pitch|after_pitch" -> int
        "octave_counts": {},  # "role|clef|before_midi|shift" -> int
        "exact_measure_fixes": {},  # "role|meter|sharps|before_sig" -> after_events
    }


def _save_rules(learning_dir: Path, rules: dict[str, Any]) -> None:
    learning_dir.mkdir(parents=True, exist_ok=True)
    (learning_dir / "learned_rules.json").write_text(
        json.dumps(rules, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def record_user_correction(
    *,
    part_name: str,
    measure_number: int,
    clef_sign: str,
    key_sharps: int,
    time_sig: str,
    before_events: list[dict[str, Any]],
    after_events: list[dict[str, Any]],
    learning_dir: Path | None = None,
) -> dict[str, Any]:
    """Registra una corrección real del usuario y actualiza las reglas aprendidas."""
    base = learning_dir or default_learning_dir()
    role = _voice_role(part_name)
    before_sig = _events_signature(before_events)
    after_sig = _events_signature(after_events)
    if before_sig == after_sig:
        return {"recorded": False, "patterns": []}

    patterns: list[str] = []
    entry = {
        "ts": round(time.time(), 2),
        "part_name": part_name,
        "voice_role": role,
        "measure_number": int(measure_number),
        "clef": clef_sign,
        "key_sharps": int(key_sharps),
        "time_sig": time_sig,
        "before_events": before_events,
        "after_events": after_events,
    }

    with _LOCK:
        base.mkdir(parents=True, exist_ok=True)
        with (base / "corrections_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        rules = _load_rules(base)
        rules["total_corrections"] = int(rules.get("total_corrections", 0)) + 1

        # 1. Guardar corrección exacta del motivo/compás (solo si hay al menos 1 nota/silencio)
        if before_events and after_events:
            exact_key = f"{role}|{time_sig}|{key_sharps}|{before_sig}"
            rules.setdefault("exact_measure_fixes", {})[exact_key] = after_events
            patterns.append("exact_measure")

        # 2. Analizar diferencias nota a nota cuando coincide el número de eventos (alteraciones y octavas)
        if len(before_events) == len(after_events):
            acc_counts: dict[str, int] = rules.setdefault("accidental_counts", {})
            oct_counts: dict[str, int] = rules.setdefault("octave_counts", {})
            for b_ev, a_ev in zip(before_events, after_events, strict=True):
                if b_ev.get("kind") != "note" or a_ev.get("kind") != "note":
                    continue
                bp_s = str(b_ev.get("pitch") or "").strip()
                ap_s = str(a_ev.get("pitch") or "").strip()
                if not bp_s or not ap_s or bp_s == ap_s:
                    continue
                try:
                    bp = pitch.Pitch(bp_s)
                    ap = pitch.Pitch(ap_s)
                except (ValueError, TypeError, pitch.PitchException):
                    bp = None
                    ap = None
                if bp is None or ap is None:
                    continue

                diff_st = int(ap.midi) - int(bp.midi)
                # Misma nota y octava, solo cambió la alteración (±1 semitono)
                if bp.step == ap.step and bp.octave == ap.octave and abs(diff_st) == 1:
                    k_acc = f"{key_sharps}|{bp.nameWithOctave}|{ap.nameWithOctave}"
                    acc_counts[k_acc] = int(acc_counts.get(k_acc, 0)) + 1
                    patterns.append(f"accidental:{bp.nameWithOctave}->{ap.nameWithOctave}")
                # Misma nota, salto exacto de octava (±12 semitonos)
                elif bp.step == ap.step and diff_st in (-12, 12):
                    k_oct = f"{role}|{clef_sign}|{int(bp.midi)}|{diff_st}"
                    oct_counts[k_oct] = int(oct_counts.get(k_oct, 0)) + 1
                    patterns.append(f"octave:{bp.nameWithOctave}->{ap.nameWithOctave}")

        _save_rules(base, rules)
        return {
            "recorded": True,
            "total_corrections": rules["total_corrections"],
            "patterns": patterns,
        }


def _extract_measure_events_compact(m: stream.Measure) -> list[dict[str, Any]]:
    voices = list(m.voices)
    container: stream.Stream = voices[0] if voices else m
    out: list[dict[str, Any]] = []
    for el in container.notesAndRests:
        ql = round(float(el.duration.quarterLength), 3)
        if ql <= 0:
            continue
        lyr = str(el.lyrics[0].text or "") if getattr(el, "lyrics", None) else ""
        if isinstance(el, note.Rest):
            out.append({"kind": "rest", "pitch": "", "duration_ql": ql, "lyric": ""})
        elif isinstance(el, note.Note):
            out.append({"kind": "note", "pitch": el.pitch.nameWithOctave, "duration_ql": ql, "lyric": lyr})
        elif hasattr(el, "pitches") and el.pitches:
            out.append(
                {
                    "kind": "chord",
                    "pitch": " ".join(p.nameWithOctave for p in el.pitches),
                    "duration_ql": ql,
                    "lyric": lyr,
                }
            )
    return out


def apply_learned_corrections(xml_path: Path, learning_dir: Path | None = None) -> int:
    """Aplica reglas aprendidas de alta confianza a un MusicXML recién convertido. Devuelve nº de ajustes."""
    base = learning_dir or default_learning_dir()
    with _LOCK:
        rules = _load_rules(base)

    if int(rules.get("total_corrections", 0)) == 0:
        return 0

    # Compilar mapas de alta confianza (>= _MIN_PATTERN_SUPPORT)
    acc_map: dict[tuple[int, str], str] = {}
    for k, cnt in rules.get("accidental_counts", {}).items():
        if int(cnt) >= _MIN_PATTERN_SUPPORT:
            parts = k.split("|")
            if len(parts) == 3:
                acc_map[(int(parts[0]), parts[1])] = parts[2]

    oct_map: dict[tuple[str, str, int], int] = {}
    for k, cnt in rules.get("octave_counts", {}).items():
        if int(cnt) >= _MIN_PATTERN_SUPPORT:
            parts = k.split("|")
            if len(parts) == 4:
                oct_map[(parts[0], parts[1], int(parts[2]))] = int(parts[3])

    exact_map: dict[str, list[dict[str, Any]]] = rules.get("exact_measure_fixes", {})
    if not acc_map and not oct_map and not exact_map:
        return 0

    score = converter.parse(str(xml_path), forceSource=True)
    applied = 0

    for part in score.parts:
        role = _voice_role(str(part.partName or ""))
        cur_clef_sign = "G"
        cur_sharps = 0
        cur_ts = "4/4"

        for m in part.getElementsByClass("Measure"):
            if m.clef is not None:
                cur_clef_sign = str(getattr(m.clef, "sign", "G") or "G")
            if m.keySignature is not None:
                cur_sharps = int(m.keySignature.sharps)
            if m.timeSignature is not None:
                cur_ts = m.timeSignature.ratioString

            # 1. Coincidencia exacta de compás previamente corregido por el usuario
            evs = _extract_measure_events_compact(m)
            sig = _events_signature(evs)
            exact_key = f"{role}|{cur_ts}|{cur_sharps}|{sig}"
            if exact_key in exact_map:
                target_evs = exact_map[exact_key]
                voices = list(m.voices)
                container: stream.Stream = voices[0] if voices else m
                for el in list(container.notesAndRests):
                    container.remove(el)
                off = 0.0
                for tev in target_evs:
                    ql = float(tev.get("duration_ql") or 1.0)
                    dur_o = duration.Duration(ql)
                    kind = str(tev.get("kind") or "note")
                    if kind == "rest":
                        new_el: note.GeneralNote = note.Rest(duration=dur_o)
                    else:
                        new_el = note.Note(pitch.Pitch(str(tev.get("pitch") or "C4")), duration=dur_o)
                        lyr_t = str(tev.get("lyric") or "").strip()
                        if lyr_t:
                            new_el.lyrics.append(note.Lyric(text=lyr_t))
                    container.insert(off, new_el)
                    off += ql
                applied += 1
                continue

            # 2. Reglas aprendidas de alteraciones y octavas (umbral >= 2 confirmaciones)
            for n_el in m.recurse().notes:
                if not isinstance(n_el, note.Note):
                    continue
                key_acc = (cur_sharps, n_el.pitch.nameWithOctave)
                if key_acc in acc_map:
                    n_el.pitch = pitch.Pitch(acc_map[key_acc])
                    applied += 1
                    continue
                key_oct = (role, cur_clef_sign, int(n_el.pitch.midi))
                if key_oct in oct_map:
                    n_el.pitch.midi = int(n_el.pitch.midi) + oct_map[key_oct]
                    applied += 1

    if applied > 0:
        score.write("musicxml", fp=str(xml_path))
    return applied


def get_learning_stats(learning_dir: Path | None = None) -> dict[str, Any]:
    """Devuelve estadísticas del aprendizaje acumulado a partir de correcciones del usuario."""
    base = learning_dir or default_learning_dir()
    with _LOCK:
        rules = _load_rules(base)
    active_acc = sum(1 for v in rules.get("accidental_counts", {}).values() if int(v) >= _MIN_PATTERN_SUPPORT)
    active_oct = sum(1 for v in rules.get("octave_counts", {}).values() if int(v) >= _MIN_PATTERN_SUPPORT)
    return {
        "total_corrections": int(rules.get("total_corrections", 0)),
        "exact_measure_rules": len(rules.get("exact_measure_fixes", {})),
        "active_accidental_rules": active_acc,
        "active_octave_rules": active_oct,
    }
