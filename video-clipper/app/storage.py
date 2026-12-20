"""Filesystem-backed persistence for jobs, source videos, and rendered TikTok clips."""

from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import settings
from app.models import ClipCandidate, Job


class JobStore:
    """Thread-safe JSON + media directory store for clipping jobs."""

    def __init__(self, jobs_root: Optional[Path] = None) -> None:
        self.jobs_root = (jobs_root or settings.jobs_dir).resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def job_dir(self, job_id: str) -> Path:
        path = self.jobs_root / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def clips_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "clips"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, job_id: str) -> Path:
        return self.jobs_root / job_id / "job.json"

    def save(self, job: Job) -> Job:
        with self._lock:
            job.updated_at = datetime.now(timezone.utc).isoformat()
            meta_path = self._meta_path(job.id)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = meta_path.with_suffix(".json.tmp")
            tmp_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(meta_path)
            return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            meta_path = self._meta_path(job_id)
            if not meta_path.is_file():
                return None
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return Job.model_validate(data)

    def list_jobs(self) -> list[Job]:
        with self._lock:
            jobs: list[Job] = []
            if not self.jobs_root.exists():
                return jobs
            for child in self.jobs_root.iterdir():
                meta = child / "job.json"
                if meta.is_file():
                    try:
                        jobs.append(Job.model_validate_json(meta.read_text(encoding="utf-8")))
                    except Exception:
                        continue
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs

    def delete(self, job_id: str) -> bool:
        with self._lock:
            target = self.jobs_root / job_id
            if not target.exists():
                return False
            shutil.rmtree(target, ignore_errors=True)
            return True

    def get_clip(self, job_id: str, clip_id: str) -> tuple[Optional[Job], Optional[ClipCandidate]]:
        job = self.get(job_id)
        if not job:
            return None, None
        for clip in job.clips:
            if clip.id == clip_id:
                return job, clip
        return job, None

    def source_video_path(self, job: Job) -> Optional[Path]:
        if not job.source_filename:
            return None
        candidate = self.job_dir(job.id) / job.source_filename
        return candidate if candidate.is_file() else None

    def clip_video_path(self, job_id: str, clip: ClipCandidate) -> Optional[Path]:
        if not clip.output_filename:
            return None
        candidate = self.clips_dir(job_id) / clip.output_filename
        return candidate if candidate.is_file() else None


store = JobStore()
