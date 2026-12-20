"""Multimodal highlight detection using the Gemini API, with an offline audio/segment fallback."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from app.config import get_ffmpeg_exe, settings
from app.models import ClipCandidate, CropMode

HIGHLIGHT_PROMPT_TEMPLATE = """You are an expert short-form viral video editor for TikTok and Reels.
Analyze this video carefully (both visual reactions/gags and spoken dialogue/comedic timing) and find up to {max_clips} of the funniest, most engaging, or highest-retention self-contained moments.

Rules:
- Total video duration is {duration_seconds:.1f} seconds. Every timestamp MUST be within [0, {duration_seconds:.1f}].
- Each clip should ideally be between {min_seconds} and {max_seconds} seconds long (if the video is shorter than {min_seconds}s, pick the strongest moment within its length).
- Start each clip right on a hook or setup (never mid-word) and end cleanly right after the punchline, reaction, or payoff.
- Avoid overlapping clips. Rank them from best/funniest to least.
{hint_block}
{subtitle_block}

Return ONLY a valid JSON object with this exact shape:
{{
  "clips": [
    {{
      "title": "Short punchy hook title (max 65 chars)",
      "start_seconds": 12.5,
      "end_seconds": 44.0,
      "virality_score": 92,
      "category": "comedy",
      "reason": "1-2 sentences explaining why this moment hits (timing, punchline, visual reaction).",
      "suggested_caption": "Short TikTok caption with 3-5 relevant hashtags"
    }}
  ]
}}
"""


def detect_highlights(
    video_path: Path,
    duration_seconds: float,
    max_clips: int = 5,
    prompt_hint: str = "",
    subtitle_text: Optional[str] = None,
    work_dir: Optional[Path] = None,
) -> tuple[list[ClipCandidate], str]:
    """Detect the funniest/best moments in a video.

    Returns (clips, engine_name) where engine_name is e.g. 'gemini-2.5-flash' or 'heuristic-fallback'.
    """
    if duration_seconds <= 0:
        raise ValueError("Video duration must be positive to detect highlights.")

    if settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here":
        try:
            clips = _detect_with_gemini(
                video_path=video_path,
                duration_seconds=duration_seconds,
                max_clips=max_clips,
                prompt_hint=prompt_hint,
                subtitle_text=subtitle_text,
                work_dir=work_dir or video_path.parent,
            )
            if clips:
                return clips, settings.gemini_model
        except Exception as exc:
            # Surface clear error when Gemini is explicitly configured and fails
            raise RuntimeError(f"Gemini highlight detection failed: {exc}") from exc

    clips = _detect_heuristic_fallback(
        video_path=video_path,
        duration_seconds=duration_seconds,
        max_clips=max_clips,
    )
    return clips, "heuristic-fallback (set GEMINI_API_KEY for AI analysis)"


def _build_prompt(
    duration_seconds: float,
    max_clips: int,
    prompt_hint: str,
    subtitle_text: Optional[str],
) -> str:
    min_s = min(settings.min_clip_seconds, max(3, int(duration_seconds * 0.6)))
    max_s = min(settings.max_clip_seconds, max(min_s + 2, int(duration_seconds)))
    hint_block = (
        f"- Creator preference / focus: {prompt_hint.strip()}"
        if prompt_hint.strip()
        else "- Prioritize laugh-out-loud moments, unexpected twists, relatable rants, and expressive visual reactions."
    )
    subtitle_block = (
        f"\nOptional transcript/subtitles for timing accuracy:\n{subtitle_text[:12000]}"
        if subtitle_text
        else ""
    )
    return HIGHLIGHT_PROMPT_TEMPLATE.format(
        max_clips=max_clips,
        duration_seconds=duration_seconds,
        min_seconds=min_s,
        max_seconds=max_s,
        hint_block=hint_block,
        subtitle_block=subtitle_block,
    )


def _create_analysis_proxy(video_path: Path, work_dir: Path) -> tuple[Path, bool]:
    """Create a lightweight 360p proxy if ffmpeg is available and file > 18 MB for faster Gemini upload."""
    size_mb = video_path.stat().st_size / (1024 * 1024)
    ffmpeg_exe = get_ffmpeg_exe()
    if size_mb <= 18.0 or not ffmpeg_exe:
        return video_path, False

    proxy_path = work_dir / "gemini_proxy.mp4"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        "scale=-2:360,fps=1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "32",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-ac",
        "1",
        str(proxy_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and proxy_path.is_file() and proxy_path.stat().st_size > 0:
        return proxy_path, True
    return video_path, False


def _detect_with_gemini(
    video_path: Path,
    duration_seconds: float,
    max_clips: int,
    prompt_hint: str,
    subtitle_text: Optional[str],
    work_dir: Path,
) -> list[ClipCandidate]:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    is_vertex_express = settings.gemini_api_key.startswith("AQ.")
    client = (
        genai.Client(vertexai=True, api_key=settings.gemini_api_key)
        if is_vertex_express
        else genai.Client(api_key=settings.gemini_api_key)
    )
    upload_path, is_proxy = _create_analysis_proxy(video_path, work_dir)
    uploaded_file = None

    try:
        prompt = _build_prompt(duration_seconds, max_clips, prompt_hint, subtitle_text)

        if is_vertex_express:
            # Vertex AI Express Mode uses inline video bytes (gemini-4-hydrogen supports up to 256 MB)
            video_part = types.Part.from_bytes(
                data=upload_path.read_bytes(),
                mime_type="video/mp4",
            )
            contents = [video_part, prompt]
        else:
            uploaded_file = client.files.upload(file=str(upload_path))
            # Wait until Gemini finishes processing the uploaded video
            deadline = time.time() + 300
            while getattr(uploaded_file.state, "name", str(uploaded_file.state)) == "PROCESSING":
                if time.time() > deadline:
                    raise TimeoutError("Timed out waiting for Gemini to process uploaded video.")
                time.sleep(2)
                uploaded_file = client.files.get(name=uploaded_file.name)

            state_name = getattr(uploaded_file.state, "name", str(uploaded_file.state))
            if state_name == "FAILED":
                raise RuntimeError("Gemini Files API failed to process the video.")
            contents = [uploaded_file, prompt]

        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw_text = (response.text or "").strip()
        return parse_gemini_highlights(raw_text, duration_seconds, max_clips)
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass
        if is_proxy and upload_path.exists():
            try:
                upload_path.unlink()
            except OSError:
                pass


def parse_gemini_highlights(
    raw_text: str,
    duration_seconds: float,
    max_clips: int = 5,
) -> list[ClipCandidate]:
    """Parse Gemini JSON response and clamp/validate all clip timestamps."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    payload: Any = json.loads(cleaned)
    raw_clips = payload.get("clips", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_clips, list):
        return []

    clips: list[ClipCandidate] = []
    for idx, item in enumerate(raw_clips):
        if not isinstance(item, dict):
            continue
        start = _to_float(item.get("start_seconds"), 0.0)
        end = _to_float(item.get("end_seconds"), min(duration_seconds, start + 25.0))

        start = max(0.0, min(start, max(0.0, duration_seconds - 1.0)))
        end = max(start + 1.0, min(end, duration_seconds))
        if end - start < 1.0:
            continue

        score = int(max(1, min(100, round(_to_float(item.get("virality_score"), 80)))))
        title = str(item.get("title") or f"Highlight #{idx + 1}").strip()[:140]
        category = str(item.get("category") or "highlight").strip().lower()[:32]
        reason = str(item.get("reason") or "").strip()[:500]
        caption = str(item.get("suggested_caption") or f"{title} #fyp #viral").strip()[:600]

        clips.append(
            ClipCandidate(
                id=uuid.uuid4().hex[:10],
                title=title,
                start_seconds=round(start, 2),
                end_seconds=round(end, 2),
                virality_score=score,
                category=category,
                reason=reason,
                suggested_caption=caption,
                crop_mode=CropMode.SMART_TRACK,
            )
        )

    clips.sort(key=lambda c: c.virality_score, reverse=True)
    return clips[:max_clips]


def _detect_heuristic_fallback(
    video_path: Path,
    duration_seconds: float,
    max_clips: int,
) -> list[ClipCandidate]:
    """Offline fallback that finds high-energy audio moments via PyAV or evenly spaced segments."""
    clip_len = min(
        float(settings.max_clip_seconds),
        max(float(min(settings.min_clip_seconds, duration_seconds)), min(25.0, duration_seconds)),
    )
    if duration_seconds <= clip_len + 2.0:
        return [
            ClipCandidate(
                id=uuid.uuid4().hex[:10],
                title="Full Highlight Cut",
                start_seconds=0.0,
                end_seconds=round(duration_seconds, 2),
                virality_score=80,
                category="highlight",
                reason="Auto-selected full clip (configure GEMINI_API_KEY for AI humor detection).",
                suggested_caption="Wait for the end 😂 #fyp #clips #viral",
                crop_mode=CropMode.SMART_TRACK,
            )
        ]

    peaks = _audio_energy_peaks(video_path, duration_seconds, max_clips, clip_len)
    if not peaks:
        # Evenly spaced fallback if video has no audio track
        count = max(1, min(max_clips, int(duration_seconds // max(clip_len, 5.0)) or 1))
        step = (duration_seconds - clip_len) / max(1, count - 1) if count > 1 else 0.0
        peaks = [(round(i * step, 2), 82 - i * 4) for i in range(count)]

    clips: list[ClipCandidate] = []
    for idx, (start, score) in enumerate(peaks[:max_clips]):
        end = round(min(duration_seconds, start + clip_len), 2)
        clips.append(
            ClipCandidate(
                id=uuid.uuid4().hex[:10],
                title=f"Peak Moment #{idx + 1}",
                start_seconds=round(start, 2),
                end_seconds=end,
                virality_score=int(max(50, min(95, score))),
                category="energy_peak",
                reason="Detected high audio energy / reaction spike. Add GEMINI_API_KEY in .env for AI humor & punchline scoring.",
                suggested_caption=f"Moment #{idx + 1} caught me off guard 😂 #fyp #viral #clips",
                crop_mode=CropMode.SMART_TRACK,
            )
        )
    return clips


def _audio_energy_peaks(
    video_path: Path,
    duration_seconds: float,
    max_clips: int,
    clip_len: float,
) -> list[tuple[float, int]]:
    """Compute per-second audio RMS energy using PyAV and pick non-overlapping peak windows."""
    try:
        import av
    except ImportError:
        return []

    buckets: dict[int, list[float]] = {}
    try:
        with av.open(str(video_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return []
            stream = audio_streams[0]
            for frame in container.decode(stream):
                if frame.pts is None or stream.time_base is None:
                    continue
                sec = int(float(frame.pts * stream.time_base))
                arr = frame.to_ndarray()
                rms = float((arr.astype("float64") ** 2).mean() ** 0.5)
                buckets.setdefault(sec, []).append(rms)
    except Exception:
        return []

    if not buckets:
        return []

    sec_energy = {sec: sum(vals) / len(vals) for sec, vals in buckets.items()}
    max_energy = max(sec_energy.values()) or 1.0
    sorted_secs = sorted(sec_energy.items(), key=lambda kv: kv[1], reverse=True)

    selected: list[tuple[float, int]] = []
    for peak_sec, energy in sorted_secs:
        start = max(0.0, min(peak_sec - clip_len * 0.35, duration_seconds - clip_len))
        if any(abs(start - existing_start) < clip_len * 0.85 for existing_start, _ in selected):
            continue
        norm_score = int(65 + 30 * (energy / max_energy))
        selected.append((round(start, 2), norm_score))
        if len(selected) >= max_clips:
            break

    return selected


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
