"""FastAPI application for Video Clipper — REST API, media streaming, and Studio Web UI."""

from __future__ import annotations

import importlib.util
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_ffmpeg_exe, settings
from app.models import (
    CreateJobRequest,
    CropMode,
    RenderClipRequest,
    UpdateClipRequest,
)
from app.services.pipeline import create_upload_job, create_url_job, trigger_clip_render
from app.services.reframer import _has_cv2
from app.storage import store

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Video Clipper Studio",
    description="Extract the funniest and highest-retention clips from YouTube & TikTok videos and reframe them to 9:16 for TikTok.",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_").lower()
    return slug[:60] or "tiktok_clip"


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict:
    gemini_configured = bool(
        settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here"
    )
    return {
        "status": "ok",
        "gemini_configured": gemini_configured,
        "gemini_model": settings.gemini_model,
        "ffmpeg_available": get_ffmpeg_exe() is not None,
        "opencv_available": _has_cv2(),
        "yt_dlp_available": importlib.util.find_spec("yt_dlp") is not None,
    }


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    return [job.model_dump() for job in store.list_jobs()]


@app.post("/api/jobs", status_code=202)
def create_job(payload: CreateJobRequest) -> dict:
    job = create_url_job(
        url=payload.url,
        max_clips=payload.max_clips,
        prompt_hint=payload.prompt_hint,
        job_store=store,
    )
    return job.model_dump()


@app.post("/api/jobs/upload", status_code=202)
async def upload_video_job(
    file: UploadFile = File(...),
    max_clips: int = Form(default=5, ge=1, le=12),
    prompt_hint: str = Form(default=""),
) -> dict:
    filename = file.filename or "upload.mp4"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Please upload MP4, MOV, MKV, or WEBM.",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        while chunk := await file.read(1024 * 1024):
            tmp.write(chunk)

    job = create_upload_job(
        temp_file_path=tmp_path,
        original_filename=filename,
        max_clips=max_clips,
        prompt_hint=prompt_hint,
        job_store=store,
    )
    return job.model_dump()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job.model_dump()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    deleted = store.delete(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"deleted": True, "id": job_id}


@app.patch("/api/jobs/{job_id}/clips/{clip_id}")
def update_clip(job_id: str, clip_id: str, payload: UpdateClipRequest) -> dict:
    job, clip = store.get_clip(job_id, clip_id)
    if not job or not clip:
        raise HTTPException(status_code=404, detail="Job or clip not found.")

    if payload.title is not None:
        clip.title = payload.title.strip()
    if payload.start_seconds is not None:
        clip.start_seconds = round(max(0.0, payload.start_seconds), 2)
    if payload.end_seconds is not None:
        max_dur = job.duration_seconds if job.duration_seconds > 0 else payload.end_seconds
        clip.end_seconds = round(min(max_dur, payload.end_seconds), 2)
    if clip.end_seconds <= clip.start_seconds + 0.5:
        raise HTTPException(
            status_code=400,
            detail="end_seconds must be at least 0.5 seconds after start_seconds.",
        )
    if payload.crop_mode is not None:
        clip.crop_mode = payload.crop_mode
    if payload.suggested_caption is not None:
        clip.suggested_caption = payload.suggested_caption.strip()

    store.save(job)
    return clip.model_dump()


@app.post("/api/jobs/{job_id}/clips/{clip_id}/render", status_code=202)
def render_clip(
    job_id: str,
    clip_id: str,
    payload: Optional[RenderClipRequest] = None,
) -> dict:
    req = payload or RenderClipRequest()
    try:
        _, clip = trigger_clip_render(
            job_id=job_id,
            clip_id=clip_id,
            crop_mode=req.crop_mode,
            start_seconds=req.start_seconds,
            end_seconds=req.end_seconds,
            job_store=store,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return clip.model_dump()


@app.get("/api/jobs/{job_id}/source")
def stream_source_video(job_id: str) -> FileResponse:
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    path = store.source_video_path(job)
    if not path:
        raise HTTPException(status_code=404, detail="Source video not available yet.")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/clips/{clip_id}/video")
def stream_or_download_clip(
    job_id: str,
    clip_id: str,
    download: bool = Query(default=False),
) -> FileResponse:
    job, clip = store.get_clip(job_id, clip_id)
    if not job or not clip:
        raise HTTPException(status_code=404, detail="Job or clip not found.")
    path = store.clip_video_path(job_id, clip)
    if not path:
        raise HTTPException(status_code=404, detail="Clip has not been rendered yet.")

    if download:
        filename = f"{_slugify(clip.title)}_9x16.mp4"
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=filename,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    return FileResponse(path, media_type="video/mp4")
