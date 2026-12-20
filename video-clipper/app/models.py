"""Pydantic data models for jobs, highlight clips, and rendering requests."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class JobStatus(str, Enum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    ANALYZING = "analyzing"
    READY = "ready"
    FAILED = "failed"


class ClipStatus(str, Enum):
    SUGGESTED = "suggested"
    RENDERING = "rendering"
    RENDERED = "rendered"
    FAILED = "failed"


class CropMode(str, Enum):
    SMART_TRACK = "smart_track"
    CENTER_CROP = "center_crop"
    BLUR_FIT = "blur_fit"


class ClipCandidate(BaseModel):
    id: str
    title: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)
    virality_score: int = Field(default=75, ge=1, le=100)
    category: str = "highlight"
    reason: str = ""
    suggested_caption: str = ""
    crop_mode: CropMode = CropMode.SMART_TRACK
    status: ClipStatus = ClipStatus.SUGGESTED
    output_filename: Optional[str] = None
    error: Optional[str] = None

    @property
    def duration_seconds(self) -> float:
        return round(max(0.0, self.end_seconds - self.start_seconds), 2)


class Job(BaseModel):
    id: str
    source_url: Optional[str] = None
    source_platform: str = "upload"
    title: str = "Untitled Video"
    duration_seconds: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 30.0
    source_filename: Optional[str] = None
    thumbnail_url: Optional[str] = None
    status: JobStatus = JobStatus.QUEUED
    progress_message: str = "Queued"
    error: Optional[str] = None
    max_clips: int = 5
    prompt_hint: str = ""
    analysis_engine: str = "pending"
    clips: list[ClipCandidate] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CreateJobRequest(BaseModel):
    url: str = Field(min_length=4, description="YouTube or TikTok video URL")
    max_clips: int = Field(default=5, ge=1, le=12)
    prompt_hint: str = Field(
        default="",
        max_length=400,
        description="Optional focus, e.g. 'funniest banter' or 'best reactions'",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise ValueError("URL must start with http:// or https://")
        return cleaned


class UpdateClipRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=140)
    start_seconds: Optional[float] = Field(default=None, ge=0.0)
    end_seconds: Optional[float] = Field(default=None, gt=0.0)
    crop_mode: Optional[CropMode] = None
    suggested_caption: Optional[str] = Field(default=None, max_length=600)


class RenderClipRequest(BaseModel):
    crop_mode: Optional[CropMode] = None
    start_seconds: Optional[float] = Field(default=None, ge=0.0)
    end_seconds: Optional[float] = Field(default=None, gt=0.0)
