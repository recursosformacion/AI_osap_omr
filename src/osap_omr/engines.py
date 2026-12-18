"""Capa 2: adaptadores enchufables de motores OMR (`homr` in-process en memoria y `audiveris`)."""

from __future__ import annotations

import inspect
import shutil
import subprocess
from pathlib import Path
from typing import Any


class OmrEngineError(RuntimeError):
    """Error al ejecutar un motor OMR."""


_HOMR_READY: tuple[Any, Any, Any] | None = None


def _get_homr_runner() -> tuple[Any, Any, Any]:
    """Inicializa `homr` una sola vez en memoria (sin subprocesos ni OCR de título redundante)."""
    global _HOMR_READY
    if _HOMR_READY is None:
        import onnxruntime as ort
        from homr.main import ProcessingConfig, download_weights, process_image
        from homr.music_xml_generator import XmlGeneratorArguments
        from homr.onnx_providers import cuda_available, rocm_available

        ort.set_default_logger_severity(3)
        use_gpu = bool(cuda_available() or rocm_available())
        download_weights(use_gpu, use_gpu, False)

        # Compatible con distintas versiones de `homr` (max_staff_count vs selected_staff, detect_title vs title_detection)
        cfg_params = set(inspect.signature(ProcessingConfig.__init__).parameters.keys())
        all_cfg_opts: dict[str, Any] = {
            "enable_debug": False,
            "enable_cache": False,
            "write_staff_positions": False,
            "read_staff_positions": False,
            "max_staff_count": -1,
            "selected_staff": -1,
            "transformer_use_gpu": use_gpu,
            "segnet_use_gpu": use_gpu,
            "coreml_encoder": False,
            "detect_title": False,
            "title_detection": False,
        }
        cfg = ProcessingConfig(**{k: v for k, v in all_cfg_opts.items() if k in cfg_params})

        x_params = set(inspect.signature(XmlGeneratorArguments.__init__).parameters.keys())
        all_x_opts: dict[str, Any] = {
            "large_page": False,
            "metronome": None,
            "tempo": None,
        }
        xargs = XmlGeneratorArguments(**{k: v for k, v in all_x_opts.items() if k in x_params})
        _HOMR_READY = (process_image, cfg, xargs)
    return _HOMR_READY


def run_homr(image_path: Path, out_dir: Path) -> Path:
    """Ejecuta `homr` in-process (modelos ONNX persistentes en memoria) sobre una imagen PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_img = (out_dir / image_path.name).resolve()
    expected = work_img.with_suffix(".musicxml")
    if expected.is_file():
        return expected
    if work_img != image_path.resolve():
        shutil.copy2(image_path, work_img)

    process_image, cfg, xargs = _get_homr_runner()
    try:
        process_image(str(work_img), cfg, xargs)
    except Exception as exc:
        raise OmrEngineError(f"homr falló: {exc}") from exc

    if expected.is_file():
        return expected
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
