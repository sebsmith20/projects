"""Application configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding non-empty env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


_load_dotenv(BASE_DIR / ".env")


class Settings(BaseModel):
    """Runtime settings for the video-clipper service."""

    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    )
    data_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
    )
    default_max_clips: int = Field(
        default_factory=lambda: int(os.getenv("DEFAULT_MAX_CLIPS", "5"))
    )
    min_clip_seconds: int = Field(
        default_factory=lambda: int(os.getenv("MIN_CLIP_SECONDS", "15"))
    )
    max_clip_seconds: int = Field(
        default_factory=lambda: int(os.getenv("MAX_CLIP_SECONDS", "60"))
    )
    ytdlp_cookies_from_browser: str = Field(
        default_factory=lambda: os.getenv("YTDLP_COOKIES_FROM_BROWSER", "").strip()
    )
    ytdlp_cookies_file: str = Field(
        default_factory=lambda: os.getenv("YTDLP_COOKIES_FILE", "").strip()
    )
    target_width: int = 1080
    target_height: int = 1920

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()


def get_ffmpeg_exe() -> Optional[str]:
    """Return path to system ffmpeg or bundled imageio-ffmpeg binary if installed."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    return None
