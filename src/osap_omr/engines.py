"""Capa 2: adaptadores enchufables de motores OMR (`homr` in-process en memoria y `audiveris`)."""

from __future__ import annotations

import inspect
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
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


def default_omr_workers() -> int:
    """Número óptimo de procesos OMR paralelos (100% lossless FP32)."""
    env = os.getenv("OSAP_OMR_WORKERS", "").strip()
    if env.isdigit():
        return max(1, min(8, int(env)))
    cores = os.cpu_count() or 2
    # 2 hilos por worker evita contención de ONNX Runtime en CPU (4 cores -> 2, 8 cores -> 3)
    if cores >= 8:
        return 3
    if cores >= 4:
        return 2
    return 1


def _worker_init(threads_per_worker: int) -> None:
    n_threads = max(1, threads_per_worker)
    t = str(n_threads)
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["ORT_INTRA_OP_NUM_THREADS"] = t
    # `onnxruntime` ignora ORT_INTRA_OP_NUM_THREADS: fijar SessionOptions explícitamente
    # evita que cada proceso lance N_cores hilos y sature la CPU (100% lossless FP32).
    try:
        import onnxruntime as ort

        orig_init = ort.InferenceSession.__init__

        def _patched_init(
            self: Any,
            path_or_bytes: Any,
            sess_options: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if sess_options is None:
                sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = n_threads
            sess_options.inter_op_num_threads = 1
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            return orig_init(self, path_or_bytes, sess_options, *args, **kwargs)

        ort.InferenceSession.__init__ = _patched_init  # type: ignore[method-assign]
    except Exception:  # noqa: BLE001, S110
        pass


def _worker_run_one(args: tuple[str, str, str]) -> tuple[str, str | None, str | None]:
    engine, img_s, out_s = args
    try:
        xml_path = run_engine(engine, Path(img_s), Path(out_s))
        return img_s, str(xml_path), None
    except OmrEngineError as exc:
        return img_s, None, str(exc)


def run_engine_batch(
    engine: str,
    image_paths: list[Path],
    out_dir: Path,
    *,
    workers: int | None = None,
    on_item_done: Any = None,
    is_cancelled: Any = None,
) -> list[tuple[Path, Path | None, str | None]]:
    """Ejecuta OMR sobre una lista de recortes en paralelo (100% lossless FP32) preservando el orden."""
    if not image_paths:
        return []
    n_workers = max(1, workers if workers is not None else default_omr_workers())
    if n_workers == 1 or len(image_paths) <= 1:
        results: list[tuple[Path, Path | None, str | None]] = []
        for idx, p in enumerate(image_paths):
            if is_cancelled and is_cancelled():
                break
            try:
                item = (p, run_engine(engine, p, out_dir), None)
            except OmrEngineError as exc:
                item = (p, None, str(exc))
            results.append(item)
            if on_item_done:
                on_item_done(idx, item)
        return results

    # Asegurar pesos descargados una sola vez en el proceso padre antes de lanzar workers
    if engine.strip().lower() == "homr":
        _get_homr_runner()

    cores = os.cpu_count() or 4
    threads_per_worker = max(1, cores // n_workers)
    tasks = [(engine, str(p), str(out_dir)) for p in image_paths]
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered: list[tuple[Path, Path | None, str | None] | None] = [None] * len(tasks)
    with ProcessPoolExecutor(
        max_workers=min(n_workers, len(tasks)),
        initializer=_worker_init,
        initargs=(threads_per_worker,),
    ) as pool:
        future_to_idx = {pool.submit(_worker_run_one, task): i for i, task in enumerate(tasks)}
        from concurrent.futures import as_completed

        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            img_s, xml_s, err = fut.result()
            item = (Path(img_s), Path(xml_s) if xml_s else None, err)
            ordered[idx] = item
            if on_item_done:
                on_item_done(idx, item)
            if is_cancelled and is_cancelled():
                for pending in future_to_idx:
                    pending.cancel()
                break
    return [x for x in ordered if x is not None]
