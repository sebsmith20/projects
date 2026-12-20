"""9:16 TikTok video reframer with smart face/speaker tracking, scene-cut snapping, and blur-fit mode."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from app.config import get_ffmpeg_exe, settings
from app.models import CropMode


@dataclass(frozen=True)
class CropWindow:
    crop_w: int
    crop_h: int
    min_cx: float
    max_cx: float
    cy: float


def compute_crop_window(
    src_w: int,
    src_h: int,
    target_aspect: float = 9.0 / 16.0,
) -> CropWindow:
    """Compute the largest even-dimensioned 9:16 crop window inside (src_w, src_h)."""
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Source dimensions must be positive.")

    src_aspect = src_w / src_h
    if src_aspect > target_aspect:
        # Landscape or wider than 9:16 -> full height, pan horizontally
        crop_h = src_h - (src_h % 2)
        crop_w = int(round(crop_h * target_aspect))
        crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    else:
        # Already 9:16 or taller -> full width, crop vertically around center
        crop_w = src_w - (src_w % 2)
        crop_h = int(round(crop_w / target_aspect))
        crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))

    half_w = crop_w / 2.0
    return CropWindow(
        crop_w=crop_w,
        crop_h=crop_h,
        min_cx=half_w,
        max_cx=max(half_w, src_w - half_w),
        cy=src_h / 2.0,
    )


def clamp_crop_box(cx: float, window: CropWindow, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """Return integer (x1, y1, x2, y2) clamped strictly inside the source frame."""
    clamped_cx = max(window.min_cx, min(window.max_cx, cx))
    x1 = int(round(clamped_cx - window.crop_w / 2.0))
    x1 = max(0, min(src_w - window.crop_w, x1))
    y1 = int(round(window.cy - window.crop_h / 2.0))
    y1 = max(0, min(src_h - window.crop_h, y1))
    return x1, y1, x1 + window.crop_w, y1 + window.crop_h


def smooth_center_track(
    raw_centers: Sequence[Optional[float]],
    default_cx: float,
    scene_cuts: Optional[set[int]] = None,
    alpha: float = 0.16,
    deadzone_px: float = 18.0,
) -> list[float]:
    """Smooth horizontal crop centers with deadzone hysteresis and instant scene-cut snapping."""
    if not raw_centers:
        return []

    cuts = scene_cuts or set()
    # Fill missing detections by carrying forward the last known position (or default_cx)
    filled: list[float] = []
    last_known = default_cx
    for idx, val in enumerate(raw_centers):
        if idx in cuts and val is None:
            last_known = default_cx
        elif val is not None:
            last_known = val
        filled.append(last_known)

    smoothed: list[float] = []
    current = filled[0]
    for idx, target in enumerate(filled):
        if idx in cuts:
            current = target
        else:
            delta = target - current
            if abs(delta) > deadzone_px:
                current = current + alpha * delta
        smoothed.append(round(current, 2))
    return smoothed


def render_tiktok_clip(
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    end_seconds: float,
    crop_mode: CropMode = CropMode.SMART_TRACK,
    target_w: int = settings.target_width,
    target_h: int = settings.target_height,
) -> Path:
    """Cut [start_seconds, end_seconds] from source_path and render a 9:16 TikTok-ready MP4."""
    duration = round(end_seconds - start_seconds, 3)
    if duration <= 0.2:
        raise ValueError("Clip duration must be greater than 0.2 seconds.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()

    if ffmpeg_exe and crop_mode in (CropMode.CENTER_CROP, CropMode.BLUR_FIT):
        return _render_static_with_ffmpeg(
            source_path=source_path,
            output_path=output_path,
            start_seconds=start_seconds,
            duration=duration,
            crop_mode=crop_mode,
            target_w=target_w,
            target_h=target_h,
            ffmpeg_exe=ffmpeg_exe,
        )

    if ffmpeg_exe and crop_mode == CropMode.SMART_TRACK and _has_cv2():
        try:
            return _render_smart_track_cv2_ffmpeg(
                source_path=source_path,
                output_path=output_path,
                start_seconds=start_seconds,
                duration=duration,
                target_w=target_w,
                target_h=target_h,
                ffmpeg_exe=ffmpeg_exe,
            )
        except Exception:
            # OpenCV on Windows can struggle with AV1/VP9 seeking; fall back cleanly to PyAV
            pass

    # Universal PyAV + Pillow (with optional OpenCV face detection) fallback — works even without ffmpeg CLI
    return _render_with_pyav(
        source_path=source_path,
        output_path=output_path,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        crop_mode=crop_mode,
        target_w=target_w,
        target_h=target_h,
    )


def _has_cv2() -> bool:
    try:
        import cv2

        if not all(
            hasattr(cv2, attr)
            for attr in ("CascadeClassifier", "VideoCapture", "cvtColor", "resize", "data")
        ):
            return False
        haar_dir = getattr(cv2.data, "haarcascades", None)
        if not haar_dir:
            return False
        return (Path(haar_dir) / "haarcascade_frontalface_default.xml").is_file()
    except Exception:
        return False


def _render_static_with_ffmpeg(
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    duration: float,
    crop_mode: CropMode,
    target_w: int,
    target_h: int,
    ffmpeg_exe: str = "ffmpeg",
) -> Path:
    if crop_mode == CropMode.CENTER_CROP:
        vf = (
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},setsar=1"
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{start_seconds:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    else:
        # Blurred 9:16 background with full foreground video centered
        filter_complex = (
            f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},boxblur=24:4,eq=brightness=-0.06[bg];"
            f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[outv]"
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{start_seconds:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-filter_complex",
            filter_complex,
            "-map",
            "[outv]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed: {res.stderr[-600:]}")
    return output_path


def _detect_face_center_cv2(frame_bgr, frontal_cascade, profile_cascade) -> Optional[float]:
    import cv2

    h, w = frame_bgr.shape[:2]
    scale = min(1.0, 480.0 / max(1, w))
    small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    faces = frontal_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28))
    if len(faces) == 0 and profile_cascade is not None:
        faces = profile_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28))

    if len(faces) == 0:
        return None

    # Score faces by area with a mild preference for central subjects
    small_w = small.shape[1]
    best_score = -1.0
    best_cx = w / 2.0
    for (x, y, fw, fh) in faces:
        area = fw * fh
        cx_norm = (x + fw / 2.0) / max(1, small_w)
        center_bias = 1.0 - 0.25 * abs(cx_norm - 0.5)
        score = area * center_bias
        if score > best_score:
            best_score = score
            best_cx = (x + fw / 2.0) / scale
    return float(best_cx)


def _render_smart_track_cv2_ffmpeg(
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    duration: float,
    target_w: int,
    target_h: int,
    ffmpeg_exe: str = "ffmpeg",
) -> Path:
    """Two-pass OpenCV face tracker + FFmpeg high-quality H.264/AAC encoder."""
    import cv2

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {source_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    window = compute_crop_window(src_w, src_h, target_w / target_h)

    frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
    profile = cv2.CascadeClassifier(profile_path) if Path(profile_path).is_file() else None

    start_frame = max(0, int(round(start_seconds * fps)))
    total_frames = max(1, int(round(duration * fps)))
    detect_stride = max(1, int(round(fps / 5.0)))  # ~5 detections/sec

    # Pass 1: Detect speaker faces & hard scene cuts
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    raw_centers: list[Optional[float]] = []
    scene_cuts: set[int] = set()
    prev_hist = None

    for i in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if i % detect_stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                if corr < 0.65:
                    scene_cuts.add(i)
            prev_hist = hist
            raw_centers.append(_detect_face_center_cv2(frame, frontal, profile))
        else:
            raw_centers.append(None)

    if not raw_centers:
        cap.release()
        raise RuntimeError("No frames could be read from the requested clip range.")

    smoothed = smooth_center_track(
        raw_centers=raw_centers,
        default_cx=src_w / 2.0,
        scene_cuts=scene_cuts,
        alpha=0.14,
        deadzone_px=max(12.0, src_w * 0.012),
    )

    # Pass 2: Stream cropped 1080x1920 frames into FFmpeg and mux original audio slice
    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{target_w}x{target_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        try:
            for cx in smoothed:
                ok, frame = cap.read()
                if not ok:
                    break
                x1, y1, x2, y2 = clamp_crop_box(cx, window, src_w, src_h)
                cropped = frame[y1:y2, x1:x2]
                resized = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
                assert proc.stdin is not None
                proc.stdin.write(resized.tobytes())
        except BrokenPipeError:
            pass
        finally:
            cap.release()
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            ret = proc.wait()
            stderr_file.seek(0)
            stderr_out = stderr_file.read().decode("utf-8", errors="ignore")
            if ret != 0:
                raise RuntimeError(f"FFmpeg smart-track encode failed: {stderr_out[-600:]}")

    return output_path


def _motion_salience_center_pil(img, prev_small) -> tuple[Optional[float], object]:
    """Lightweight subject centroid estimator using Pillow (fallback when OpenCV is absent)."""
    from PIL import ImageChops

    small_w, small_h = 96, 54
    small = img.convert("L").resize((small_w, small_h))
    if prev_small is None:
        return None, small

    diff = ImageChops.difference(small, prev_small)
    pixels = diff.tobytes()
    weighted_x = 0.0
    total_w = 0.0
    for y in range(small_h):
        row_offset = y * small_w
        for x in range(small_w):
            val = pixels[row_offset + x]
            if val > 18:
                weighted_x += x * val
                total_w += val

    if total_w < 1200:
        return None, small
    cx_norm = (weighted_x / total_w) / small_w
    return cx_norm * img.width, small


def _render_with_pyav(
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    end_seconds: float,
    crop_mode: CropMode,
    target_w: int,
    target_h: int,
) -> Path:
    """Pure-Python PyAV + Pillow reframer (also uses OpenCV face detection if installed)."""
    import av
    from PIL import Image, ImageFilter

    use_cv2 = _has_cv2() and crop_mode == CropMode.SMART_TRACK
    frontal = profile = None
    if use_cv2:
        import cv2

        frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
        profile = cv2.CascadeClassifier(profile_path) if Path(profile_path).is_file() else None

    with av.open(str(source_path)) as in_container:
        v_stream = next((s for s in in_container.streams if s.type == "video"), None)
        if v_stream is None:
            raise RuntimeError("Source file has no video stream.")
        a_stream = next((s for s in in_container.streams if s.type == "audio"), None)

        fps = float(v_stream.average_rate) if v_stream.average_rate else 30.0
        src_w, src_h = v_stream.width, v_stream.height
        window = compute_crop_window(src_w, src_h, target_w / target_h)

        # Decode frames inside [start_seconds, end_seconds]
        if start_seconds > 0:
            in_container.seek(int(start_seconds * av.time_base), any_frame=False, backward=True)

        frames_rgb: list[Image.Image] = []
        raw_centers: list[Optional[float]] = []
        prev_small = None
        detect_stride = max(1, int(round(fps / 5.0)))

        for frame in in_container.decode(v_stream):
            if frame.pts is None or v_stream.time_base is None:
                continue
            ts = float(frame.pts * v_stream.time_base)
            if ts < start_seconds:
                continue
            if ts > end_seconds:
                break

            img = frame.to_image()
            idx = len(frames_rgb)
            frames_rgb.append(img)

            if crop_mode == CropMode.SMART_TRACK:
                if idx % detect_stride == 0:
                    if use_cv2:
                        bgr = frame.to_ndarray(format="bgr24")
                        raw_centers.append(_detect_face_center_cv2(bgr, frontal, profile))
                    else:
                        cx, prev_small = _motion_salience_center_pil(img, prev_small)
                        raw_centers.append(cx)
                else:
                    raw_centers.append(None)

        if not frames_rgb:
            raise RuntimeError("No video frames found in the requested time range.")

        smoothed = (
            smooth_center_track(raw_centers, default_cx=src_w / 2.0)
            if crop_mode == CropMode.SMART_TRACK
            else [src_w / 2.0] * len(frames_rgb)
        )

        # Encode output MP4 with H.264 + AAC
        with av.open(str(output_path), mode="w") as out_container:
            out_v = out_container.add_stream("libx264", rate=round(fps))
            out_v.width = target_w
            out_v.height = target_h
            out_v.pix_fmt = "yuv420p"
            out_v.options = {"preset": "fast", "crf": "21"}

            out_a = None
            resampler = None
            if a_stream is not None:
                out_a = out_container.add_stream("aac", rate=a_stream.rate or 44100)
                out_a.layout = "stereo"
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=a_stream.rate or 44100)

            for img, cx in zip(frames_rgb, smoothed):
                if crop_mode == CropMode.BLUR_FIT:
                    # Blurred background + centered full video
                    bg_box = clamp_crop_box(src_w / 2.0, window, src_w, src_h)
                    bg = (
                        img.crop(bg_box)
                        .resize((target_w // 4, target_h // 4), Image.Resampling.BILINEAR)
                        .filter(ImageFilter.GaussianBlur(radius=8))
                        .resize((target_w, target_h), Image.Resampling.BILINEAR)
                    )
                    scale = min(target_w / src_w, target_h / src_h)
                    fg_w = max(2, int(round(src_w * scale)))
                    fg_h = max(2, int(round(src_h * scale)))
                    fg = img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
                    bg.paste(fg, ((target_w - fg_w) // 2, (target_h - fg_h) // 2))
                    out_img = bg
                else:
                    box = clamp_crop_box(cx, window, src_w, src_h)
                    out_img = img.crop(box).resize((target_w, target_h), Image.Resampling.LANCZOS)

                v_frame = av.VideoFrame.from_image(out_img)
                for packet in out_v.encode(v_frame):
                    out_container.mux(packet)

            for packet in out_v.encode():
                out_container.mux(packet)

            if a_stream is not None and out_a is not None and resampler is not None:
                in_container.seek(int(start_seconds * av.time_base), any_frame=False, backward=True)
                for a_frame in in_container.decode(a_stream):
                    if a_frame.pts is None or a_stream.time_base is None:
                        continue
                    ts = float(a_frame.pts * a_stream.time_base)
                    if ts < start_seconds:
                        continue
                    if ts > end_seconds:
                        break
                    for resampled in resampler.resample(a_frame):
                        resampled.pts = None
                        for packet in out_a.encode(resampled):
                            out_container.mux(packet)
                for packet in out_a.encode():
                    out_container.mux(packet)

    return output_path
