"""Background job orchestrator for download -> highlight analysis -> 9:16 TikTok clip rendering."""

from __future__ import annotations

import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.models import ClipCandidate, ClipStatus, CropMode, Job, JobStatus
from app.services.downloader import download_from_url, ingest_local_file
from app.services.highlights import detect_highlights
from app.services.reframer import render_tiktok_clip
from app.storage import JobStore, store

_executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="clipper-worker")


def create_url_job(
    url: str,
    max_clips: int = 5,
    prompt_hint: str = "",
    job_store: JobStore = store,
) -> Job:
    job = Job(
        id=uuid.uuid4().hex[:12],
        source_url=url,
        title="Fetching video info...",
        max_clips=max_clips,
        prompt_hint=prompt_hint,
        status=JobStatus.QUEUED,
        progress_message="Queued for download",
    )
    job_store.save(job)
    _executor.submit(_run_url_pipeline, job.id, job_store)
    return job


def create_upload_job(
    temp_file_path: Path,
    original_filename: str,
    max_clips: int = 5,
    prompt_hint: str = "",
    job_store: JobStore = store,
) -> Job:
    job_id = uuid.uuid4().hex[:12]
    job_dir = job_store.job_dir(job_id)
    ext = Path(original_filename).suffix.lower() or ".mp4"
    dest_path = job_dir / f"source{ext}"
    shutil.move(str(temp_file_path), str(dest_path))

    job = Job(
        id=job_id,
        source_url=None,
        source_platform="upload",
        title=Path(original_filename).stem or "Uploaded Video",
        source_filename=dest_path.name,
        max_clips=max_clips,
        prompt_hint=prompt_hint,
        status=JobStatus.QUEUED,
        progress_message="Queued for highlight analysis",
    )
    job_store.save(job)
    _executor.submit(_run_local_pipeline, job.id, dest_path, job_store)
    return job


def trigger_clip_render(
    job_id: str,
    clip_id: str,
    crop_mode: Optional[CropMode] = None,
    start_seconds: Optional[float] = None,
    end_seconds: Optional[float] = None,
    job_store: JobStore = store,
) -> tuple[Job, ClipCandidate]:
    job, clip = job_store.get_clip(job_id, clip_id)
    if not job or not clip:
        raise KeyError("Job or clip not found.")

    if start_seconds is not None:
        clip.start_seconds = round(max(0.0, start_seconds), 2)
    if end_seconds is not None:
        clip.end_seconds = round(min(job.duration_seconds or end_seconds, end_seconds), 2)
    if clip.end_seconds <= clip.start_seconds + 0.5:
        raise ValueError("Clip end time must be at least 0.5s after start time.")
    if crop_mode is not None:
        clip.crop_mode = crop_mode

    clip.status = ClipStatus.RENDERING
    clip.error = None
    job_store.save(job)
    _executor.submit(_run_clip_render, job.id, clip.id, job_store)
    return job, clip


def _run_url_pipeline(job_id: str, job_store: JobStore) -> None:
    job = job_store.get(job_id)
    if not job or not job.source_url:
        return

    try:
        job.status = JobStatus.DOWNLOADING
        job.progress_message = "Downloading source video via yt-dlp..."
        job_store.save(job)

        meta = download_from_url(job.source_url, job_store.job_dir(job.id))
        job.title = meta.title
        job.source_platform = meta.platform
        job.duration_seconds = meta.duration_seconds
        job.width = meta.width
        job.height = meta.height
        job.fps = meta.fps
        job.source_filename = meta.video_path.name
        job.thumbnail_url = meta.thumbnail_url
        job.status = JobStatus.ANALYZING
        job.progress_message = "Analyzing video with Gemini for funniest & best moments..."
        job_store.save(job)

        clips, engine = detect_highlights(
            video_path=meta.video_path,
            duration_seconds=meta.duration_seconds,
            max_clips=job.max_clips,
            prompt_hint=job.prompt_hint,
            subtitle_text=meta.subtitle_text,
            work_dir=job_store.job_dir(job.id),
        )
        job.clips = clips
        job.analysis_engine = engine
        job.status = JobStatus.READY
        job.progress_message = f"Found {len(clips)} highlight clip(s)"
        job_store.save(job)
    except Exception as exc:
        job = job_store.get(job_id) or job
        job.status = JobStatus.FAILED
        job.error = str(exc)
        job.progress_message = "Failed"
        job_store.save(job)


def _run_local_pipeline(job_id: str, video_path: Path, job_store: JobStore) -> None:
    job = job_store.get(job_id)
    if not job:
        return

    try:
        meta = ingest_local_file(video_path, title=job.title)
        job.title = meta.title
        job.duration_seconds = meta.duration_seconds
        job.width = meta.width
        job.height = meta.height
        job.fps = meta.fps
        job.status = JobStatus.ANALYZING
        job.progress_message = "Analyzing video for funniest & best moments..."
        job_store.save(job)

        clips, engine = detect_highlights(
            video_path=video_path,
            duration_seconds=meta.duration_seconds,
            max_clips=job.max_clips,
            prompt_hint=job.prompt_hint,
            work_dir=job_store.job_dir(job.id),
        )
        job.clips = clips
        job.analysis_engine = engine
        job.status = JobStatus.READY
        job.progress_message = f"Found {len(clips)} highlight clip(s)"
        job_store.save(job)
    except Exception as exc:
        job = job_store.get(job_id) or job
        job.status = JobStatus.FAILED
        job.error = str(exc)
        job.progress_message = "Failed"
        job_store.save(job)


def _run_clip_render(job_id: str, clip_id: str, job_store: JobStore) -> None:
    job, clip = job_store.get_clip(job_id, clip_id)
    if not job or not clip:
        return

    source_path = job_store.source_video_path(job)
    if not source_path:
        clip.status = ClipStatus.FAILED
        clip.error = "Source video file is missing."
        job_store.save(job)
        return

    out_filename = f"clip_{clip.id}_{clip.crop_mode.value}.mp4"
    out_path = job_store.clips_dir(job.id) / out_filename

    try:
        render_tiktok_clip(
            source_path=source_path,
            output_path=out_path,
            start_seconds=clip.start_seconds,
            end_seconds=clip.end_seconds,
            crop_mode=clip.crop_mode,
        )
        # Re-read latest job state before updating this clip
        latest_job, latest_clip = job_store.get_clip(job_id, clip_id)
        if latest_job and latest_clip:
            latest_clip.output_filename = out_filename
            latest_clip.status = ClipStatus.RENDERED
            latest_clip.error = None
            job_store.save(latest_job)
    except Exception as exc:
        latest_job, latest_clip = job_store.get_clip(job_id, clip_id)
        if latest_job and latest_clip:
            latest_clip.status = ClipStatus.FAILED
            latest_clip.error = str(exc)
            job_store.save(latest_job)
