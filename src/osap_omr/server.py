"""Microservicio HTTP interno de `osap-omr` para integración con `osap-api`.

Expone una cola asíncrona en segundo plano (1 worker secuencial para no saturar CPU):
- `GET  /v1/health`
- `POST /v1/jobs`              (sube un PDF y encola conversión)
- `GET  /v1/jobs/{job_id}`     (estado, progreso y resumen de auditoría)
- `GET  /v1/jobs/{job_id}/musicxml`
- `GET  /v1/jobs/{job_id}/visual-diff`
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import queue
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

from osap_omr.assembler import StaffOmrResult, assemble_score
from osap_omr.confidence_map import build_confidence_map
from osap_omr.correction_memory import apply_learned_corrections, get_learning_stats
from osap_omr.deep_study import (
    assess_deep_study,
    render_musicxml_to_pdf,
    repair_vocal_octave_outliers,
    run_deep_study_on_job,
)
from osap_omr.engines import run_engine_batch
from osap_omr.layout import crop_staff_images, detect_staves, group_staves_into_systems
from osap_omr.measure_editor import read_measure_events, update_measure_events
from osap_omr.metadata_ocr import ScoreMetadata, extract_score_metadata
from osap_omr.postprocess import audit_musicxml
from osap_omr.preprocess import prepare_pdf_pages
from osap_omr.repeat_repair import (
    apply_propagated_correction,
    find_propagatable_measures,
    repair_repeated_passages_from_pdf,
)
from osap_omr.score_review import review_musicxml
from osap_omr.score_viewer import build_synced_score_svg
from osap_omr.unroll_repeats import unroll_musicxml
from osap_omr.video_synth import synthesize_all_voices_video_pack, synthesize_rehearsal_video
from osap_omr.visual_verify import repair_suspicious_measures_via_optical_diff, run_visual_verification
from osap_omr.vocal_synth import (
    is_fluidsynth_available,
    list_synth_parts,
    synthesize_measure_clip,
    synthesize_score_audio,
)


@dataclass
class JobState:
    job_id: str
    filename: str
    status: str = "queued"  # queued | running | ready | failed | cancelled
    pages_spec: str | None = None
    bars_per_system: int = 0
    extract_lyrics: bool = True
    visual_verify: bool = True
    force_reconvert: bool = False
    cancel_requested: bool = False
    pages_total: int = 0
    pages_done: int = 0
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    musicxml_path: str | None = None
    visual_diff_path: str | None = None
    audit_report_path: str | None = None
    edited: bool = False
    summary: dict[str, Any] | None = None
    error: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "status": self.status,
            "pages_total": self.pages_total,
            "pages_done": self.pages_done,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "has_musicxml": bool(self.musicxml_path and Path(self.musicxml_path).is_file()),
            "has_visual_diff": bool(self.visual_diff_path and Path(self.visual_diff_path).is_file()),
            "edited": self.edited,
            "summary": self.summary,
            "error": self.error,
        }


_CACHE_VERSION = "v10"


def _is_supported_image_bytes(data: bytes) -> bool:
    """Detecta cabeceras mágicas de JPEG, PNG, WebP o TIFF."""
    if len(data) < 12:
        return False
    if data[:3] == b"\xff\xd8\xff":
        return True
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    return data[:4] in (b"II*\x00", b"MM\x00*")


def normalize_score_input_to_pdf(data: bytes, filename: str) -> tuple[bytes, str]:
    """Valida un PDF o convierte una imagen (JPG/PNG/WebP/TIFF) a un PDF de 1 página en memoria."""
    if not data:
        raise ValueError("El archivo recibido está vacío.")
    safe_name = Path(filename or "score.pdf").name
    if data[:5].startswith(b"%PDF-"):
        if not safe_name.lower().endswith(".pdf"):
            safe_name += ".pdf"
        return data, safe_name
    if not _is_supported_image_bytes(data):
        raise ValueError("El archivo debe ser un PDF o una imagen JPG/PNG/WebP/TIFF válida.")
    try:
        with Image.open(io.BytesIO(data)) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            elif img.mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img
            buf = io.BytesIO()
            rgb.save(buf, format="PDF", resolution=300.0)
            pdf_bytes = buf.getvalue()
    except Exception as exc:
        raise ValueError(f"No se pudo decodificar la imagen recibida: {exc}") from exc
    stem = Path(safe_name).stem or "score"
    return pdf_bytes, f"{stem}.pdf"


def _compute_cache_key(
    pdf_bytes: bytes,
    *,
    pages_spec: str | None,
    bars_per_system: int,
    extract_lyrics: bool,
    visual_verify: bool,
) -> str:
    h = hashlib.sha256()
    h.update(_CACHE_VERSION.encode())
    h.update(f"|{pages_spec or ''}|{bars_per_system}|{int(extract_lyrics)}|{int(visual_verify)}|".encode())
    h.update(pdf_bytes)
    return h.hexdigest()[:32]


class OmrJobManager:
    """Gestor de cola secuencial en memoria + disco para jobs de conversión OMR."""

    def __init__(self, work_root: Path) -> None:
        self.work_root = work_root.resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker = threading.Thread(target=self._run_loop, name="osap-omr-worker", daemon=True)
        self._worker.start()

    def submit(
        self,
        pdf_bytes: bytes,
        filename: str,
        *,
        pages_spec: str | None = None,
        bars_per_system: int = 0,
        extract_lyrics: bool = True,
        visual_verify: bool = True,
        force_reconvert: bool = False,
    ) -> JobState:
        job_id = uuid.uuid4().hex[:16]
        job_dir = self.work_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename or "score.pdf").name
        if not safe_name.lower().endswith(".pdf"):
            safe_name += ".pdf"
        (job_dir / safe_name).write_bytes(pdf_bytes)

        state = JobState(
            job_id=job_id,
            filename=safe_name,
            pages_spec=pages_spec,
            bars_per_system=bars_per_system,
            extract_lyrics=extract_lyrics,
            visual_verify=visual_verify,
            force_reconvert=force_reconvert,
        )
        with self._lock:
            self._jobs[job_id] = state
        self._queue.put(job_id)
        return state

    def import_musicxml(self, data: bytes, filename: str) -> JobState:
        """Crea un job ya en estado `ready` a partir de un `.musicxml`, `.xml` o `.mxl` subido por el usuario."""
        raw_name = Path(filename or "partitura.musicxml").name
        xml_bytes = data
        if raw_name.lower().endswith(".mxl") or data[:2] == b"PK":
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    names = [n for n in zf.namelist() if not n.startswith("META-INF/") and n.lower().endswith((".musicxml", ".xml"))]
                    if not names:
                        raise ValueError("El archivo .mxl no contiene ningún MusicXML válido.")
                    xml_bytes = zf.read(names[0])
            except zipfile.BadZipFile as exc:
                raise ValueError("El archivo .mxl está dañado o no es un ZIP válido.") from exc

        if b"<score-partwise" not in xml_bytes and b"<score-timewise" not in xml_bytes:
            raise ValueError("El archivo no es un MusicXML válido.")

        job_id = uuid.uuid4().hex[:16]
        job_dir = self.work_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(raw_name).stem or "partitura"
        dst_xml = job_dir / f"{stem}_imported.musicxml"
        dst_xml.write_bytes(xml_bytes)

        audit = audit_musicxml(dst_xml)
        measures_per_part = audit.total_measures // max(1, audit.parts_count)
        summary: dict[str, Any] = {
            "source_kind": "musicxml_import",
            "parts_count": audit.parts_count,
            "measures_per_part": measures_per_part,
            "rhythm_accuracy_pct": audit.rhythm_accuracy_pct,
            "total_notes": audit.total_notes,
        }
        now = time.time()
        state = JobState(
            job_id=job_id,
            filename=raw_name,
            status="ready",
            created_at=now,
            finished_at=now,
            pages_total=0,
            pages_done=0,
            musicxml_path=str(dst_xml),
            summary=summary,
        )
        with self._lock:
            self._jobs[job_id] = state
        return state

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is not None:
                return st
        # Recuperación automática desde disco tras reinicios de osap-omr
        job_dir = self.work_root / job_id
        if not job_dir.is_dir():
            return None
        xml_candidates = (
            list(job_dir.glob("*_edited.musicxml"))
            + list(job_dir.glob("*_imported.musicxml"))
            + list(job_dir.glob("*_assembled.musicxml"))
        )
        if not xml_candidates:
            return None
        xml_path = max(xml_candidates, key=lambda p: p.stat().st_mtime)
        diff_candidates = list(job_dir.glob("*visual_diff.html"))
        diff_path = str(diff_candidates[0]) if diff_candidates else None
        pdf_candidates = list(job_dir.glob("*.pdf"))
        orig_name = (
            pdf_candidates[0].name
            if pdf_candidates and not pdf_candidates[0].name.endswith(("_rendered.pdf", "_unrolled.pdf"))
            else xml_path.name.replace("_imported.musicxml", ".musicxml")
            .replace("_edited.musicxml", ".musicxml")
            .replace("_assembled.musicxml", ".pdf")
        )
        st = JobState(
            job_id=job_id,
            filename=orig_name,
            status="ready",
            musicxml_path=str(xml_path),
            visual_diff_path=diff_path,
            edited=xml_path.name.endswith("_edited.musicxml"),
        )
        with self._lock:
            self._jobs[job_id] = st
        return st

    def cancel(self, job_id: str) -> JobState | None:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                return None
            if st.status in ("queued", "running"):
                st.cancel_requested = True
                st.status = "cancelled"
                st.error = "Conversión cancelada por el usuario."
                st.finished_at = time.time()
            return st

    def pending_count(self) -> int:
        return self._queue.qsize()

    def save_edited_musicxml(self, job_id: str, xml_bytes: bytes) -> JobState | None:
        """Guarda una versión editada (p. ej. desde MuseEncore) como MusicXML activo del job."""
        if b"<score-partwise" not in xml_bytes and b"<score-timewise" not in xml_bytes:
            raise ValueError("El contenido no parece un MusicXML válido.")
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                return None
            job_dir = self.work_root / job_id
            stem = Path(st.filename).stem
            edited_path = job_dir / f"{stem}_edited.musicxml"
            edited_path.write_bytes(xml_bytes)
            # Invalidar PDF, despliegues y audios previos para que se regeneren con la versión editada
            (job_dir / f"{stem}_rendered.pdf").unlink(missing_ok=True)
            (job_dir / f"{stem}_unrolled.musicxml").unlink(missing_ok=True)
            (job_dir / f"{stem}_unrolled.pdf").unlink(missing_ok=True)
            shutil.rmtree(job_dir / "audio", ignore_errors=True)
            st.musicxml_path = str(edited_path)
            st.edited = True
            return st

    def start_deep_study(self, job_id: str) -> JobState | None:
        """Lanza Fase 2 (Estudio profundo dirigido) en segundo plano sobre un job ya terminado."""
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                return None
            if st.status != "ready":
                raise RuntimeError(f"El job debe estar listo para el estudio profundo (estado={st.status}).")
            st.status = "running"
            st.error = None
            st.finished_at = None

        def _bg() -> None:
            try:
                job_dir = self.work_root / job_id
                pdf_path = job_dir / st.filename
                prev_xml = Path(st.musicxml_path) if st.musicxml_path else job_dir / f"{pdf_path.stem}_assembled.musicxml"
                prev_report = audit_musicxml(prev_xml)
                prev_vis = (st.summary or {}).get("visual_verification") if st.summary else None
                raw_meta = (st.summary or {}).get("metadata") if st.summary else None
                meta = ScoreMetadata(**raw_meta) if isinstance(raw_meta, dict) and raw_meta else None

                new_xml, diff_html, new_report, vis_dict, plan = run_deep_study_on_job(
                    job_dir,
                    pdf_path,
                    score_metadata=meta,
                    extract_lyrics=st.extract_lyrics,
                    bars_per_system=st.bars_per_system,
                    prev_report=prev_report,
                    prev_visual=prev_vis,
                )
                (job_dir / f"{pdf_path.stem}_rendered.pdf").unlink(missing_ok=True)
                updated_summary = dict(st.summary or {})
                updated_summary.update(
                    {
                        "rhythm_accuracy_pct": new_report.rhythm_accuracy_pct,
                        "total_notes": new_report.total_notes,
                        "issues_count": len(new_report.issues),
                        "visual_verification": vis_dict,
                        "deep_study": plan.to_dict(),
                    }
                )
                report_path = job_dir / "audit_report.json"
                report_path.write_text(json.dumps(updated_summary, indent=2, ensure_ascii=False), encoding="utf-8")
                with self._lock:
                    st.status = "ready"
                    st.musicxml_path = str(new_xml)
                    st.visual_diff_path = str(diff_html) if diff_html else st.visual_diff_path
                    st.audit_report_path = str(report_path)
                    st.summary = updated_summary
                    st.finished_at = time.time()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    st.status = "ready"
                    st.error = f"Estudio profundo no pudo completarse: {exc}"
                    st.finished_at = time.time()

        threading.Thread(target=_bg, name=f"osap-omr-deep-{job_id}", daemon=True).start()
        return st

    def _run_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self._process_job(job_id)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st.status = "failed"
                        st.error = str(exc)
                        st.finished_at = time.time()
            finally:
                self._queue.task_done()

    def _process_job(self, job_id: str) -> None:
        state = self.get(job_id)
        if state is None:
            return
        with self._lock:
            if state.cancel_requested:
                state.status = "cancelled"
                return
            state.status = "running"

        job_dir = self.work_root / job_id
        pdf_path = job_dir / state.filename
        pages_dir = job_dir / "pages"
        staves_dir = job_dir / "staves"
        omr_dir = job_dir / "omr"

        # Caché lossless por SHA-256 de (PDF + parámetros): evita reconvertir la misma partitura
        cache_key = _compute_cache_key(
            pdf_path.read_bytes(),
            pages_spec=state.pages_spec,
            bars_per_system=state.bars_per_system,
            extract_lyrics=state.extract_lyrics,
            visual_verify=state.visual_verify,
        )
        cache_dir = self.work_root / "_cache" / cache_key
        cached_xml = cache_dir / "assembled.musicxml"
        cached_report = cache_dir / "audit_report.json"
        cached_diff = cache_dir / "visual_diff.html"
        if not state.force_reconvert and cached_xml.is_file() and cached_report.is_file():
            assembled_xml = job_dir / f"{pdf_path.stem}_assembled.musicxml"
            shutil.copy2(cached_xml, assembled_xml)
            report_path = job_dir / "audit_report.json"
            shutil.copy2(cached_report, report_path)
            diff_html: Path | None = None
            if cached_diff.is_file():
                diff_html = job_dir / "visual_diff.html"
                shutil.copy2(cached_diff, diff_html)
            summary = json.loads(report_path.read_text(encoding="utf-8"))
            with self._lock:
                if state.cancel_requested:
                    state.status = "cancelled"
                    return
                state.pages_total = max(1, state.pages_total)
                state.pages_done = state.pages_total
                state.status = "ready"
                state.musicxml_path = str(assembled_xml)
                state.visual_diff_path = str(diff_html) if diff_html else None
                state.audit_report_path = str(report_path)
                state.summary = summary
                state.finished_at = time.time()
            return

        prepared = prepare_pdf_pages(pdf_path, pages_dir, pages_spec=state.pages_spec, dpi=300)
        with self._lock:
            state.pages_total = len(prepared)

        staff_results: list[StaffOmrResult] = []
        score_meta: ScoreMetadata | None = None
        all_crops: list[tuple[int, Any]] = []
        crops_per_page: dict[int, int] = {}

        for p in prepared:
            if state.cancel_requested:
                return
            arr = np.asarray(Image.open(p.image_path).convert("L"))
            staves = detect_staves(arr)
            systems = group_staves_into_systems(arr, staves)
            if systems:
                if score_meta is None and staves:
                    score_meta = extract_score_metadata(
                        p.image_path,
                        staves[0].y_top,
                        pdf_path=pdf_path,
                        page_number=p.page_number,
                        dpi=300,
                    )
                crops = crop_staff_images(p.image_path, systems, staves_dir, p.page_number)
                crops_per_page[p.page_number] = len(crops)
                for crop in crops:
                    all_crops.append((p.page_number, crop))
            else:
                with self._lock:
                    state.pages_done += 1

        if state.cancel_requested:
            return
        if not all_crops:
            raise RuntimeError("No se detectaron pentagramas reconocibles en el PDF.")

        done_per_page: dict[int, int] = {}

        def _on_item_done(idx: int, _item: Any) -> None:
            pnum = all_crops[idx][0]
            done_per_page[pnum] = done_per_page.get(pnum, 0) + 1
            if done_per_page[pnum] == crops_per_page.get(pnum, 0):
                with self._lock:
                    state.pages_done = min(state.pages_total, state.pages_done + 1)

        batch_out = run_engine_batch(
            "homr",
            [c.crop_path for _pn, c in all_crops],
            omr_dir,
            on_item_done=_on_item_done,
            is_cancelled=lambda: state.cancel_requested,
        )
        for (pnum, crop), (_img_p, xml_path, _err) in zip(all_crops, batch_out, strict=False):
            if state.cancel_requested:
                return
            if xml_path is not None:
                staff_results.append(
                    StaffOmrResult(
                        page_number=pnum,
                        system_index=crop.system_index,
                        staff_index=crop.staff_index,
                        xml_path=xml_path,
                        crop=crop,
                    )
                )

        if state.cancel_requested:
            return
        if not staff_results:
            raise RuntimeError("No se detectaron pentagramas reconocibles en el PDF.")

        assembled_xml = job_dir / f"{pdf_path.stem}_assembled.musicxml"
        asm = assemble_score(
            staff_results,
            assembled_xml,
            title=pdf_path.stem.replace("_", " ").title(),
            score_metadata=score_meta,
            extract_lyrics=state.extract_lyrics,
            bars_per_system=state.bars_per_system,
            pdf_path=pdf_path,
            pdf_dpi=300,
        )
        try:
            repair_vocal_octave_outliers(assembled_xml)
        except Exception as exc:  # noqa: BLE001
            logger.warning("repair_vocal_octave_outliers omitido por error: %s", exc)
        try:
            apply_learned_corrections(assembled_xml)
        except Exception as exc:  # noqa: BLE001
            logger.warning("apply_learned_corrections omitido por error: %s", exc)

        opt_repair_dict: dict[str, Any] | None = None
        repeat_repair_dict: dict[str, Any] | None = None
        if state.visual_verify and asm.measure_refs:
            try:
                opt_rep = repair_suspicious_measures_via_optical_diff(
                    assembled_xml, asm.measure_refs, max_repairs=16
                )
                opt_repair_dict = opt_rep.to_dict()
            except Exception as exc:  # noqa: BLE001
                logger.warning("repair_suspicious_measures_via_optical_diff omitido por error: %s", exc)
            try:
                rep_rep = repair_repeated_passages_from_pdf(
                    assembled_xml, asm.measure_refs, max_repairs=20
                )
                repeat_repair_dict = rep_rep.to_dict()
            except Exception as exc:  # noqa: BLE001
                logger.warning("repair_repeated_passages_from_pdf omitido por error: %s", exc)

        report = audit_musicxml(assembled_xml)

        vis_dict: dict[str, Any] | None = None
        diff_html = None
        if state.visual_verify and asm.measure_refs:
            diff_html = job_dir / "visual_diff.html"
            extra_warns = asm.musical_rules.homophonic_rest_warnings if asm.musical_rules else None
            try:
                vis = run_visual_verification(
                    assembled_xml, asm.measure_refs, report, diff_html, extra_warnings=extra_warns
                )
                vis_dict = vis.to_dict()
            except Exception as exc:  # noqa: BLE001
                logger.warning("run_visual_verification omitido por error: %s", exc)
                diff_html = None

        deep_plan = assess_deep_study(report, vis_dict, total_staves=len(staff_results))
        summary = {
            "metadata": asdict(score_meta) if score_meta else {},
            "parts_count": asm.parts_count,
            "measures_per_part": asm.measures_per_part,
            "detected_key_sharps": asm.detected_key_sharps,
            "detected_time_signatures": asm.detected_time_signatures,
            "detected_clefs": asm.detected_clefs,
            "lyrics_attached": asm.lyrics_attached,
            "lyrics_audit": asm.lyrics_audit,
            "rhythm_accuracy_pct": report.rhythm_accuracy_pct,
            "total_notes": report.total_notes,
            "issues_count": len(report.issues),
            "optical_auto_repairs": opt_repair_dict,
            "repeat_repairs": repeat_repair_dict,
            "visual_verification": vis_dict,
            "deep_study": deep_plan.to_dict(),
        }
        report_path = job_dir / "audit_report.json"
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # Guardar resultado lossless en caché SHA-256 (best-effort)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(assembled_xml, cached_xml)
            shutil.copy2(report_path, cached_report)
            if diff_html is not None and diff_html.is_file():
                shutil.copy2(diff_html, cached_diff)
        except Exception:  # noqa: BLE001, S110
            pass

        with self._lock:
            if state.cancel_requested:
                state.status = "cancelled"
                return
            state.status = "ready"
            state.musicxml_path = str(assembled_xml)
            state.visual_diff_path = str(diff_html) if diff_html else None
            state.audit_report_path = str(report_path)
            state.summary = summary
            state.finished_at = time.time()


def create_app(work_root: Path | None = None) -> FastAPI:
    """Crea la aplicación FastAPI del microservicio `osap-omr`."""
    root = work_root or Path("output/server_jobs")
    manager = OmrJobManager(root)
    app = FastAPI(title="osap-omr", version="0.1.0")

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "queue_pending": manager.pending_count(), "learning": get_learning_stats()}

    @app.get("/v1/learning/stats")
    def learning_stats() -> dict[str, Any]:
        return get_learning_stats()

    @app.post("/v1/jobs", status_code=202)
    async def create_job(
        file: Annotated[UploadFile, File(...)],
        pages: Annotated[str | None, Form()] = None,
        bars_per_system: Annotated[int, Form()] = 0,
        extract_lyrics: Annotated[bool, Form()] = True,
        visual_verify: Annotated[bool, Form()] = True,
        force_reconvert: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        data = await file.read()
        try:
            pdf_bytes, norm_name = normalize_score_input_to_pdf(data, file.filename or "score.pdf")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        pages_clean = (pages or "").strip() or None
        state = manager.submit(
            pdf_bytes,
            norm_name,
            pages_spec=pages_clean,
            bars_per_system=bars_per_system,
            extract_lyrics=extract_lyrics,
            visual_verify=visual_verify,
            force_reconvert=force_reconvert,
        )
        return state.to_public_dict()

    @app.post("/v1/jobs/import-musicxml", status_code=200)
    async def import_musicxml_job(
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="Fichero MusicXML vacío")
        try:
            state = manager.import_musicxml(data, file.filename or "partitura.musicxml")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"No se pudo cargar el MusicXML: {exc}") from exc
        return state.to_public_dict()

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Job no encontrado")
        return state.to_public_dict()

    @app.post("/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        state = manager.cancel(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Job no encontrado")
        return state.to_public_dict()

    @app.get("/v1/jobs/{job_id}/musicxml")
    def get_musicxml(job_id: str) -> FileResponse:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        return FileResponse(
            state.musicxml_path,
            media_type="application/xml; charset=utf-8",
            filename=Path(state.musicxml_path).name,
        )

    @app.put("/v1/jobs/{job_id}/musicxml")
    async def put_musicxml(
        job_id: str,
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="Fichero MusicXML vacío")
        try:
            state = manager.save_edited_musicxml(job_id, data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if state is None:
            raise HTTPException(status_code=404, detail="Job no encontrado")
        return state.to_public_dict()

    @app.post("/v1/jobs/{job_id}/deep-study", status_code=202)
    def deep_study_job(job_id: str) -> dict[str, Any]:
        try:
            state = manager.start_deep_study(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if state is None:
            raise HTTPException(status_code=404, detail="Job no encontrado")
        return state.to_public_dict()

    @app.get("/v1/jobs/{job_id}/rendered-pdf")
    def get_rendered_pdf(job_id: str) -> FileResponse:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible para exportar PDF")
        xml_path = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        out_pdf = manager.work_root / job_id / f"{stem}_rendered.pdf"
        if not out_pdf.is_file() or out_pdf.stat().st_mtime < xml_path.stat().st_mtime:
            try:
                render_musicxml_to_pdf(xml_path, out_pdf)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"No se pudo generar el PDF: {exc}") from exc
        return FileResponse(
            str(out_pdf),
            media_type="application/pdf",
            filename=f"{stem}.pdf",
        )

    @app.get("/v1/jobs/{job_id}/measure")
    def get_measure(
        job_id: str,
        part_index: Annotated[int, Query(ge=1)],
        measure_number: Annotated[int, Query(ge=0)],
    ) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        try:
            return read_measure_events(Path(state.musicxml_path), part_index, measure_number)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/v1/jobs/{job_id}/measure")
    def patch_measure(
        job_id: str,
        payload: Annotated[dict[str, Any], Body(...)],
    ) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        try:
            part_index = int(payload["part_index"])
            measure_number = int(payload["measure_number"])
            events = payload["events"]
            if not isinstance(events, list):
                raise TypeError("events debe ser una lista")
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Parámetros inválidos: {exc}") from exc

        job_dir = manager.work_root / job_id
        stem = Path(state.filename).stem
        dst_xml = job_dir / f"{stem}_edited.musicxml"
        src_xml_before = Path(state.musicxml_path)
        before_events: list[dict[str, Any]] = []
        try:
            before_data = read_measure_events(src_xml_before, part_index, measure_number)
            before_events = list(before_data.get("events") or [])
        except Exception:  # noqa: BLE001
            before_events = []

        try:
            res = update_measure_events(src_xml_before, dst_xml, part_index, measure_number, events)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"No se pudo actualizar el compás: {exc}") from exc

        propagatable = find_propagatable_measures(dst_xml, part_index, measure_number, before_events)
        if isinstance(res, dict):
            res["propagatable_measures"] = propagatable

        with manager._lock:
            (job_dir / f"{stem}_rendered.pdf").unlink(missing_ok=True)
            (job_dir / f"{stem}_unrolled.musicxml").unlink(missing_ok=True)
            (job_dir / f"{stem}_unrolled.pdf").unlink(missing_ok=True)
            shutil.rmtree(job_dir / "audio", ignore_errors=True)
            state.musicxml_path = str(dst_xml)
            state.edited = True
        return res

    @app.post("/v1/jobs/{job_id}/measure/propagate")
    def propagate_measure_fix(
        job_id: str,
        payload: Annotated[dict[str, Any], Body(...)],
    ) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        try:
            part_index = int(payload["part_index"])
            measure_number = int(payload["measure_number"])
            raw_targets = payload.get("targets") or []
            targets = [(int(t["part_index"]), int(t["measure"])) for t in raw_targets]
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Parámetros inválidos: {exc}") from exc

        xml_path = Path(state.musicxml_path)
        applied = apply_propagated_correction(xml_path, part_index, measure_number, targets)
        if applied > 0:
            job_dir = manager.work_root / job_id
            stem = Path(state.filename).stem
            with manager._lock:
                (job_dir / f"{stem}_rendered.pdf").unlink(missing_ok=True)
                (job_dir / f"{stem}_unrolled.musicxml").unlink(missing_ok=True)
                (job_dir / f"{stem}_unrolled.pdf").unlink(missing_ok=True)
                shutil.rmtree(job_dir / "audio", ignore_errors=True)
                state.edited = True
        return {"applied": applied}

    @app.get("/v1/jobs/{job_id}/unrolled-musicxml")
    def get_unrolled_musicxml(job_id: str) -> FileResponse:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        out_xml = manager.work_root / job_id / f"{stem}_unrolled.musicxml"
        try:
            summary = unroll_musicxml(src_xml, out_xml)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"No se pudieron desplegar las repeticiones: {exc}") from exc
        return FileResponse(
            str(out_xml),
            media_type="application/xml; charset=utf-8",
            filename=f"{stem}_entera.musicxml",
            headers={
                "X-Unroll-Original-Measures": str(summary.original_measures),
                "X-Unroll-Expanded-Measures": str(summary.expanded_measures),
                "X-Unroll-Changed": "1" if summary.changed else "0",
            },
        )

    @app.get("/v1/jobs/{job_id}/unrolled-pdf")
    def get_unrolled_pdf(job_id: str) -> FileResponse:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        unrolled_xml = manager.work_root / job_id / f"{stem}_unrolled.musicxml"
        out_pdf = manager.work_root / job_id / f"{stem}_unrolled.pdf"
        if not unrolled_xml.is_file() or unrolled_xml.stat().st_mtime < src_xml.stat().st_mtime:
            try:
                unroll_musicxml(src_xml, unrolled_xml)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"No se pudieron desplegar repeticiones: {exc}") from exc
        if not out_pdf.is_file() or out_pdf.stat().st_mtime < unrolled_xml.stat().st_mtime:
            try:
                render_musicxml_to_pdf(unrolled_xml, out_pdf)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"No se pudo generar el PDF entero: {exc}") from exc
        return FileResponse(
            str(out_pdf),
            media_type="application/pdf",
            filename=f"{stem}_entera.pdf",
        )

    @app.get("/v1/jobs/{job_id}/audio/parts")
    def get_audio_parts(job_id: str) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        parts = list_synth_parts(Path(state.musicxml_path))
        fs_ok = is_fluidsynth_available()
        return {
            "parts": [asdict(p) for p in parts],
            "fluidsynth_available": fs_ok,
            "default_engine": "fluidsynth" if fs_ok else "formant",
        }

    @app.get("/v1/jobs/{job_id}/audio")
    def get_job_audio(
        job_id: str,
        mode: Annotated[str, Query()] = "tutti",
        part_index: Annotated[int | None, Query(ge=1)] = None,
        unrolled: Annotated[bool, Query()] = False,
        audio_format: Annotated[str, Query(alias="format")] = "mp3",
        bpm: Annotated[float | None, Query(ge=30.0, le=220.0)] = None,
        engine: Annotated[str, Query()] = "auto",
    ) -> FileResponse:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        job_dir = manager.work_root / job_id

        if unrolled:
            unrolled_xml = job_dir / f"{stem}_unrolled.musicxml"
            if not unrolled_xml.is_file() or unrolled_xml.stat().st_mtime < src_xml.stat().st_mtime:
                unroll_musicxml(src_xml, unrolled_xml)
            src_xml = unrolled_xml

        fmt = "wav" if audio_format.strip().lower() == "wav" else "mp3"
        eff_eng = (
            "formant"
            if engine.strip().lower() == "formant"
            else ("fluidsynth" if is_fluidsynth_available() else "formant")
        )
        tag = f"v2_{eff_eng}_{mode}_p{part_index or 0}_{'u' if unrolled else 'o'}_b{int(bpm) if bpm else 0}"
        target = job_dir / "audio" / f"{stem}_{tag}.{fmt}"
        if not target.is_file() or target.stat().st_mtime < src_xml.stat().st_mtime:
            try:
                actual = synthesize_score_audio(
                    src_xml,
                    target,
                    mode=mode,
                    part_index=part_index,
                    audio_format=fmt,
                    bpm_override=bpm,
                    engine=eff_eng,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Error sintetizando audio: {exc}") from exc
        else:
            actual = target

        media = "audio/mpeg" if actual.suffix.lower() == ".mp3" else "audio/wav"
        return FileResponse(str(actual), media_type=media, filename=actual.name, headers={"X-Vocal-Engine": eff_eng})

    @app.get("/v1/jobs/{job_id}/score-svg")
    def get_job_score_svg(
        job_id: str,
        unrolled: Annotated[bool, Query()] = False,
        bpm: Annotated[float | None, Query(ge=30.0, le=220.0)] = None,
        layout: Annotated[str, Query()] = "ribbon",
    ) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        job_dir = manager.work_root / job_id
        if unrolled:
            unrolled_xml = job_dir / f"{stem}_unrolled.musicxml"
            if not unrolled_xml.is_file() or unrolled_xml.stat().st_mtime < src_xml.stat().st_mtime:
                unroll_musicxml(src_xml, unrolled_xml)
            src_xml = unrolled_xml
        try:
            return build_synced_score_svg(src_xml, bpm_override=bpm, layout=layout)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"No se pudo renderizar la partitura SVG: {exc}") from exc

    @app.get("/v1/jobs/{job_id}/review")
    def get_job_review(
        job_id: str,
        classical_counterpoint: Annotated[bool, Query()] = False,
    ) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        try:
            return review_musicxml(Path(state.musicxml_path), classical_counterpoint=classical_counterpoint)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"No se pudo revisar la partitura: {exc}") from exc

    @app.get("/v1/jobs/{job_id}/confidence-map")
    def get_job_confidence_map(
        job_id: str,
        classical_counterpoint: Annotated[bool, Query()] = False,
    ) -> dict[str, Any]:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        vis_data: dict[str, Any] | None = None
        opt_rep_data: dict[str, Any] | None = None
        rep_rep_data: dict[str, Any] | None = None
        summary_src = state.summary if isinstance(state.summary, dict) else None
        if summary_src is None:
            rep_path = manager.work_root / job_id / "audit_report.json"
            if rep_path.is_file():
                try:
                    summary_src = json.loads(rep_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    summary_src = None
        if isinstance(summary_src, dict):
            vis_data = summary_src.get("visual_verification") if isinstance(summary_src.get("visual_verification"), dict) else None
            opt_rep_data = summary_src.get("optical_auto_repairs") if isinstance(summary_src.get("optical_auto_repairs"), dict) else None
            rep_rep_data = summary_src.get("repeat_repairs") if isinstance(summary_src.get("repeat_repairs"), dict) else None
            lyr_audit_data = summary_src.get("lyrics_audit") if isinstance(summary_src.get("lyrics_audit"), dict) else None
        try:
            return build_confidence_map(
                Path(state.musicxml_path),
                visual_verification=vis_data,
                optical_auto_repairs=opt_rep_data,
                repeat_repairs=rep_rep_data,
                lyrics_audit=lyr_audit_data,
                classical_counterpoint=classical_counterpoint,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"No se pudo generar el mapa de confianza: {exc}") from exc

    @app.get("/v1/jobs/{job_id}/measure-audio")
    def get_job_measure_audio(
        job_id: str,
        measure: Annotated[int, Query(ge=1)],
        part_index: Annotated[int | None, Query(ge=1)] = None,
        mode: Annotated[str, Query()] = "focus",
        context: Annotated[int, Query(ge=0, le=3)] = 1,
        bpm: Annotated[float | None, Query(ge=30.0, le=220.0)] = None,
    ) -> FileResponse:
        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        job_dir = manager.work_root / job_id
        tag = f"clip_m{measure}_p{part_index or 0}_{mode}_c{context}_b{int(bpm) if bpm else 0}"
        target = job_dir / "audio" / f"{tag}.mp3"
        if not target.is_file() or target.stat().st_mtime < src_xml.stat().st_mtime:
            try:
                actual = synthesize_measure_clip(
                    src_xml,
                    target,
                    measure_number=measure,
                    part_index=part_index,
                    mode=mode,
                    context_bars=context,
                    audio_format="mp3",
                    bpm_override=bpm,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Error sintetizando clip de compás: {exc}") from exc
        else:
            actual = target
        media = "audio/mpeg" if actual.suffix.lower() == ".mp3" else "audio/wav"
        return FileResponse(str(actual), media_type=media, filename=actual.name)

    @app.get("/v1/jobs/{job_id}/video")
    def get_job_video(
        job_id: str,
        mode: Annotated[str, Query()] = "focus",
        part_index: Annotated[int | None, Query(ge=1)] = None,
        unrolled: Annotated[bool, Query()] = False,
        bpm: Annotated[float | None, Query(ge=30.0, le=220.0)] = None,
        author_name: Annotated[str | None, Query()] = None,
    ) -> FileResponse:
        import hashlib

        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        job_dir = manager.work_root / job_id
        if unrolled:
            unrolled_xml = job_dir / f"{stem}_unrolled.musicxml"
            if not unrolled_xml.is_file() or unrolled_xml.stat().st_mtime < src_xml.stat().st_mtime:
                unroll_musicxml(src_xml, unrolled_xml)
            src_xml = unrolled_xml
        clean_author = (author_name or "").strip()[:80]
        a_tag = hashlib.md5(clean_author.encode("utf-8")).hexdigest()[:6] if clean_author else "anon"
        tag = f"v7_{mode}_p{part_index or 0}_{'u' if unrolled else 'o'}_b{int(bpm) if bpm else 0}_{a_tag}"
        target = job_dir / "video" / f"{stem}_{tag}.mp4"
        if not target.is_file() or target.stat().st_mtime < src_xml.stat().st_mtime:
            try:
                synthesize_rehearsal_video(
                    src_xml,
                    target,
                    mode=mode,
                    part_index=part_index,
                    bpm_override=bpm,
                    title=stem,
                    author_name=clean_author or None,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Error generando vídeo MP4: {exc}") from exc
        return FileResponse(str(target), media_type="video/mp4", filename=target.name)

    @app.get("/v1/jobs/{job_id}/videos-pack")
    def get_job_videos_pack(
        job_id: str,
        unrolled: Annotated[bool, Query()] = False,
        bpm: Annotated[float | None, Query(ge=30.0, le=220.0)] = None,
        include_tutti: Annotated[bool, Query()] = True,
        author_name: Annotated[str | None, Query()] = None,
    ) -> FileResponse:
        import hashlib

        state = manager.get(job_id)
        if state is None or not state.musicxml_path or not Path(state.musicxml_path).is_file():
            raise HTTPException(status_code=404, detail="MusicXML no disponible")
        src_xml = Path(state.musicxml_path)
        stem = Path(state.filename).stem
        job_dir = manager.work_root / job_id
        if unrolled:
            unrolled_xml = job_dir / f"{stem}_unrolled.musicxml"
            if not unrolled_xml.is_file() or unrolled_xml.stat().st_mtime < src_xml.stat().st_mtime:
                unroll_musicxml(src_xml, unrolled_xml)
            src_xml = unrolled_xml
        clean_author = (author_name or "").strip()[:80]
        a_tag = hashlib.md5(clean_author.encode("utf-8")).hexdigest()[:6] if clean_author else "anon"
        tag = f"v7_pack_{'u' if unrolled else 'o'}_b{int(bpm) if bpm else 0}_t{1 if include_tutti else 0}_{a_tag}"
        target = job_dir / "video" / f"{stem}_{tag}.zip"
        if not target.is_file() or target.stat().st_mtime < src_xml.stat().st_mtime:
            try:
                synthesize_all_voices_video_pack(
                    src_xml,
                    target,
                    bpm_override=bpm,
                    title=stem,
                    include_tutti=include_tutti,
                    author_name=clean_author or None,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Error generando pack de vídeos: {exc}") from exc
        return FileResponse(str(target), media_type="application/zip", filename=f"{stem}_videos_voces.zip")

    @app.post("/v1/unroll")
    async def unroll_endpoint(file: Annotated[UploadFile, File(...)]) -> FileResponse:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="MusicXML vacío")
        work_dir = manager.work_root / f"unroll_{uuid.uuid4().hex[:12]}"
        work_dir.mkdir(parents=True, exist_ok=True)
        src_name = Path(file.filename or "score.musicxml").name
        src_path = work_dir / src_name
        src_path.write_bytes(data)
        out_path = work_dir / f"{src_path.stem}_entera.musicxml"
        try:
            summary = unroll_musicxml(src_path, out_path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"No se pudo desplegar la partitura: {exc}") from exc
        return FileResponse(
            str(out_path),
            media_type="application/xml; charset=utf-8",
            filename=out_path.name,
            headers={
                "X-Unroll-Original-Measures": str(summary.original_measures),
                "X-Unroll-Expanded-Measures": str(summary.expanded_measures),
                "X-Unroll-Changed": "1" if summary.changed else "0",
            },
        )

    @app.get("/v1/jobs/{job_id}/pdf")
    def get_pdf(job_id: str) -> FileResponse:
        state = manager.get(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Job no encontrado")
        pdf_path = manager.work_root / job_id / state.filename
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="PDF original no disponible")
        return FileResponse(
            str(pdf_path),
            media_type="application/pdf",
            filename=state.filename,
        )

    @app.get("/v1/jobs/{job_id}/visual-diff")
    def get_visual_diff(job_id: str) -> HTMLResponse:
        state = manager.get(job_id)
        if state is None or not state.visual_diff_path or not Path(state.visual_diff_path).is_file():
            raise HTTPException(status_code=404, detail="Comparación óptica no disponible")
        return HTMLResponse(Path(state.visual_diff_path).read_text(encoding="utf-8"))

    @app.get("/v1/arrange/presets")
    def get_arrange_presets() -> dict[str, Any]:
        from osap_omr.arranger import list_presets, list_styles

        return {"presets": list_presets(), "styles": list_styles()}

    @app.post("/v1/arrange")
    async def arrange_endpoint(
        file: Annotated[UploadFile, File(...)],
        preset: Annotated[str, Form()] = "satb",
        transpose_semitones: Annotated[int, Form()] = 0,
        style: Annotated[str, Form()] = "classic",
    ) -> FileResponse:
        from osap_omr.arranger import PRESETS, arrange_score

        if preset not in PRESETS:
            raise HTTPException(status_code=422, detail=f"Formación no soportada: {preset}")
        if not -12 <= transpose_semitones <= 12:
            raise HTTPException(status_code=422, detail="La transposición debe estar entre -12 y +12 semitonos.")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="MusicXML vacío")
        arr_dir = manager.work_root / f"arr_{uuid.uuid4().hex[:12]}"
        arr_dir.mkdir(parents=True, exist_ok=True)
        src_name = Path(file.filename or "score.musicxml").name
        src_path = arr_dir / src_name
        src_path.write_bytes(data)
        out_path = arr_dir / f"{src_path.stem}_{preset}.musicxml"
        try:
            summary = arrange_score(
                src_path,
                out_path,
                preset=preset,
                transpose_semitones=transpose_semitones,
                style=style,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"No se pudo adaptar la partitura: {exc}") from exc
        return FileResponse(
            str(out_path),
            media_type="application/vnd.recordare.musicxml+xml",
            filename=out_path.name,
            headers={
                "X-Arrange-Preset": summary.preset,
                "X-Arrange-Mode": summary.mode,
                "X-Arrange-Key": summary.detected_key,
                "X-Arrange-Parts": str(summary.parts_count),
                "X-Arrange-Measures": str(summary.measures_count),
                "X-Arrange-Parallels-Avoided": str(summary.parallel_fifths_avoided),
            },
        )

    @app.post("/v1/arrange/satb")
    async def arrange_satb_endpoint(
        file: Annotated[UploadFile, File(...)],
        keep_accompaniment: Annotated[bool, Form()] = False,
    ) -> FileResponse:
        from osap_omr.arrange_satb import arrange_score_satb

        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="MusicXML vacío")
        arr_dir = manager.work_root / f"satb_{uuid.uuid4().hex[:12]}"
        arr_dir.mkdir(parents=True, exist_ok=True)
        src_name = Path(file.filename or "score.musicxml").name
        src_path = arr_dir / src_name
        src_path.write_bytes(data)
        out_path = arr_dir / f"{src_path.stem}_SATB.musicxml"
        arrange_score_satb(src_path, out_path, keep_accompaniment=keep_accompaniment)
        return FileResponse(
            str(out_path),
            media_type="application/vnd.recordare.musicxml+xml",
            filename=out_path.name,
        )

    @app.get("/v1/arrange/creative/options")
    def get_creative_arrange_options() -> dict[str, Any]:
        from osap_omr.creative_arranger import list_creative_options

        return list_creative_options()

    @app.post("/v1/arrange/creative/diagnose")
    async def creative_diagnose_endpoint(
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        from osap_omr.creative_arranger import diagnose_score

        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="MusicXML vacío")
        work_dir = manager.work_root / f"diag_{uuid.uuid4().hex[:12]}"
        work_dir.mkdir(parents=True, exist_ok=True)
        src_name = Path(file.filename or "score.musicxml").name
        src_path = work_dir / src_name
        src_path.write_bytes(data)
        try:
            return diagnose_score(src_path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"No se pudo diagnosticar la partitura: {exc}") from exc

    @app.post("/v1/arrange/creative/proposals")
    async def creative_proposals_endpoint(
        file: Annotated[UploadFile, File(...)],
        template_id: Annotated[str, Form()] = "4v_satb",
        movement_level: Annotated[str, Form()] = "dinamico",
        transpose_semitones: Annotated[int, Form()] = 0,
        variants: Annotated[str, Form()] = "bloque_limpio,antifonal,rotatoria_colchon,contramelodia_imitacion,ostinato_ritmico",
    ) -> dict[str, Any]:
        import base64

        from osap_omr.creative_arranger import generate_creative_proposals

        if not -12 <= transpose_semitones <= 12:
            raise HTTPException(status_code=422, detail="La transposición debe estar entre -12 y +12 semitonos.")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="MusicXML vacío")

        work_dir = manager.work_root / f"creative_{uuid.uuid4().hex[:12]}"
        work_dir.mkdir(parents=True, exist_ok=True)
        src_name = Path(file.filename or "score.musicxml").name
        src_path = work_dir / src_name
        src_path.write_bytes(data)
        variant_list = [v.strip() for v in variants.split(",") if v.strip()]

        try:
            result = generate_creative_proposals(
                src_path,
                work_dir / "out",
                template_id=template_id,
                movement_level=movement_level,
                transpose_semitones=transpose_semitones,
                variant_ids=variant_list,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"No se pudieron generar las propuestas: {exc}") from exc

        for prop in result["proposals"]:
            xml_path = Path(prop.pop("out_xml"))
            prop["filename"] = xml_path.name
            prop["musicxml_b64"] = base64.b64encode(xml_path.read_bytes()).decode("ascii")
        return result

    return app
