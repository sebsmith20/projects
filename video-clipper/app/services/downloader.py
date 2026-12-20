"""Video ingestion service for YouTube, TikTok, and local video uploads."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from app.config import get_ffmpeg_exe, settings


@dataclass
class VideoMetadata:
    title: str
    platform: str
    duration_seconds: float
    width: int
    height: int
    fps: float
    video_path: Path
    thumbnail_url: Optional[str] = None
    subtitle_text: Optional[str] = None


def detect_platform(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if "youtube.com" in host or "youtu.be" in host:
        return "youtube"
    if "tiktok.com" in host:
        return "tiktok"
    return "web"


def probe_video_file(video_path: Path) -> tuple[float, int, int, float]:
    """Return (duration_seconds, width, height, fps) using ffprobe or PyAV fallback."""
    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout.strip():
            info = json.loads(result.stdout)
            video_stream = next(
                (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
                {},
            )
            duration = float(
                info.get("format", {}).get("duration")
                or video_stream.get("duration")
                or 0.0
            )
            width = int(video_stream.get("width") or 0)
            height = int(video_stream.get("height") or 0)
            fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
            return duration, width, height, fps

    try:
        import av

        with av.open(str(video_path)) as container:
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            duration = float(container.duration / av.time_base) if container.duration else 0.0
            width = int(v_stream.width) if v_stream else 0
            height = int(v_stream.height) if v_stream else 0
            fps = float(v_stream.average_rate) if (v_stream and v_stream.average_rate) else 30.0
            if duration <= 0 and v_stream and v_stream.duration and v_stream.time_base:
                duration = float(v_stream.duration * v_stream.time_base)
            return duration, width, height, fps
    except Exception as exc:
        raise RuntimeError(f"Could not probe video metadata for {video_path.name}: {exc}") from exc


def _parse_fps(rate_str: Optional[str]) -> float:
    if not rate_str or rate_str in ("0/0", "0"):
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            den_f = float(den)
            return round(float(num) / den_f, 3) if den_f else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def download_from_url(url: str, output_dir: Path) -> VideoMetadata:
    """Download a YouTube or TikTok video into output_dir using yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed. Run `pip install -r requirements.txt` to enable URL downloads."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(output_dir / "source.%(ext)s")
    platform = detect_platform(url)

    ffmpeg_exe = get_ffmpeg_exe()
    if ffmpeg_exe:
        fmt = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
    else:
        # Without ffmpeg, pick the best single-file combined stream
        fmt = "best[vcodec!=none][acodec!=none]/best"

    js_runtimes: dict = {}
    for rt in ("deno", "node", "bun", "quickjs"):
        rt_path = shutil.which(rt)
        if rt_path:
            js_runtimes[rt] = {"path": rt_path}

    base_opts: dict = {
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "nocolor": True,
    }
    if js_runtimes:
        base_opts["js_runtimes"] = js_runtimes

    if settings.ytdlp_cookies_file:
        cookie_path = Path(settings.ytdlp_cookies_file).expanduser()
        if not cookie_path.is_file():
            raise RuntimeError(f"YTDLP_COOKIES_FILE not found: {cookie_path}")
        base_opts["cookiefile"] = str(cookie_path)
    elif settings.ytdlp_cookies_from_browser:
        base_opts["cookiesfrombrowser"] = (settings.ytdlp_cookies_from_browser,)

    if ffmpeg_exe:
        base_opts["ffmpeg_location"] = ffmpeg_exe
        base_opts["merge_output_format"] = "mp4"

    ydl_opts = {**base_opts, "format": fmt}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:
        if "Requested format is not available" not in str(exc):
            raise
        # Retry without any format filter so yt-dlp picks the best available stream automatically
        try:
            with yt_dlp.YoutubeDL(base_opts) as ydl:
                info = ydl.extract_info(url, download=True)
        except Exception as retry_exc:
            if "Requested format is not available" in str(retry_exc) and not js_runtimes:
                raise RuntimeError(
                    "YouTube returned no downloadable formats because no JS runtime (deno/node) "
                    "was found on PATH. Install Deno (`winget install DenoLand.Deno`), restart your "
                    "terminal, and run `pip install -U \"yt-dlp[default]\"`."
                ) from retry_exc
            raise

    video_path = _find_downloaded_video(output_dir)
    if not video_path:
        raise RuntimeError("yt-dlp completed but no downloaded video file was found.")

    duration, width, height, fps = probe_video_file(video_path)
    if duration <= 0 and info.get("duration"):
        duration = float(info["duration"])

    # Best-effort subtitle fetch: YouTube often rate-limits captions (HTTP 429),
    # and Gemini analyzes video + audio directly anyway, so never fail the job on subtitles.
    _try_download_subtitles(yt_dlp, url, out_template)
    subtitle_text = _read_subtitles_if_present(output_dir)

    return VideoMetadata(
        title=(info.get("title") or "Downloaded Video").strip(),
        platform=platform,
        duration_seconds=round(duration, 2),
        width=width,
        height=height,
        fps=fps,
        video_path=video_path,
        thumbnail_url=info.get("thumbnail"),
        subtitle_text=subtitle_text,
    )


def ingest_local_file(file_path: Path, title: Optional[str] = None) -> VideoMetadata:
    """Inspect a locally uploaded video file and return its metadata."""
    duration, width, height, fps = probe_video_file(file_path)
    clean_title = (title or file_path.stem).replace("_", " ").strip() or "Uploaded Video"
    return VideoMetadata(
        title=clean_title,
        platform="upload",
        duration_seconds=round(duration, 2),
        width=width,
        height=height,
        fps=fps,
        video_path=file_path,
    )


def _find_downloaded_video(directory: Path) -> Optional[Path]:
    preferred = directory / "source.mp4"
    if preferred.is_file():
        return preferred
    for ext in (".mp4", ".mkv", ".webm", ".mov"):
        matches = sorted(directory.glob(f"source*{ext}"))
        if matches:
            return matches[0]
    return None


def _try_download_subtitles(yt_dlp_mod, url: str, out_template: str) -> None:
    """Best-effort subtitle download; silently ignores HTTP 429 and missing captions."""
    sub_opts = {
        "skip_download": True,
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "nocolor": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en"],
        "subtitlesformat": "vtt",
    }
    try:
        with yt_dlp_mod.YoutubeDL(sub_opts) as ydl:
            ydl.extract_info(url, download=True)
    except Exception:
        pass


def _read_subtitles_if_present(directory: Path) -> Optional[str]:
    vtt_files = sorted(directory.glob("source*.vtt"))
    if not vtt_files:
        return None
    try:
        raw = vtt_files[0].read_text(encoding="utf-8", errors="ignore")
        # Keep subtitle context bounded for prompt efficiency
        return raw[:40000] if raw.strip() else None
    except OSError:
        return None
