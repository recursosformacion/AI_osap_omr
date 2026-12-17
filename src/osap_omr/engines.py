"""Capa 2: adaptadores enchufables de motores OMR (`homr` neuronal y `audiveris`)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


class OmrEngineError(RuntimeError):
    """Error al ejecutar un motor OMR."""


def run_homr(image_path: Path, out_dir: Path) -> Path:
    """Ejecuta `homr` (Vision Transformer ONNX) sobre una imagen PNG y devuelve el MusicXML."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # homr escribe <stem>.musicxml junto a la imagen de entrada; copiamos o ejecutamos en out_dir
    work_img = (out_dir / image_path.name).resolve()
    expected = work_img.with_suffix(".musicxml")
    if expected.is_file():
        return expected
    if work_img != image_path.resolve():
        shutil.copy2(image_path, work_img)

    homr_exe = Path(sys.executable).parent / ("homr.exe" if sys.platform == "win32" else "homr")
    cmd = [str(homr_exe), str(work_img)] if homr_exe.exists() else [sys.executable, "-m", "homr", str(work_img)]
    proc = subprocess.run(
        cmd,
        cwd=out_dir.resolve(),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise OmrEngineError(f"homr falló (rc={proc.returncode}): {msg[-600:]}")
    expected = work_img.with_suffix(".musicxml")
    if expected.is_file():
        return expected
    # Fallback: buscar cualquier .musicxml/.xml generado recientemente en out_dir
    candidates = sorted(out_dir.glob(f"{work_img.stem}*.musicxml")) + sorted(
        out_dir.glob(f"{work_img.stem}*.xml")
    )
    if candidates:
        return candidates[0]
    raise OmrEngineError(f"homr terminó sin error pero no generó MusicXML en {out_dir}")


def run_audiveris(image_path: Path, out_dir: Path) -> Path:
    """Ejecuta Audiveris CLI si está disponible en PATH."""
    exe = shutil.which("audiveris") or shutil.which("Audiveris")
    if not exe:
        raise OmrEngineError("Audiveris no está instalado en PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [exe, "-batch", "-export", "-output", str(out_dir), str(image_path)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise OmrEngineError(f"Audiveris falló (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")
    candidates = sorted(out_dir.glob(f"{image_path.stem}*.mxl")) + sorted(
        out_dir.glob(f"{image_path.stem}*.musicxml")
    )
    if candidates:
        return candidates[0]
    raise OmrEngineError(f"Audiveris no produjo .mxl/.musicxml en {out_dir}")


def run_engine(engine: str, image_path: Path, out_dir: Path) -> Path:
    name = engine.strip().lower()
    if name == "homr":
        return run_homr(image_path, out_dir)
    if name == "audiveris":
        return run_audiveris(image_path, out_dir)
    raise OmrEngineError(f"Motor OMR desconocido: {engine!r} (usa 'homr' o 'audiveris')")
