"""Unit and integration tests for Video Clipper (highlights, 9:16 reframing, and FastAPI endpoints)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import av
from PIL import Image, ImageDraw

from app.models import CropMode
from app.services.downloader import detect_platform, probe_video_file
from app.services.highlights import detect_highlights, parse_gemini_highlights
from app.services.reframer import (
    clamp_crop_box,
    compute_crop_window,
    render_tiktok_clip,
    smooth_center_track,
)


def _create_synthetic_video(path: Path, width: int = 640, height: int = 360, seconds: int = 3, fps: int = 10) -> Path:
    """Generate a lightweight 16:9 H.264 MP4 with a bright moving square for testing."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        total_frames = seconds * fps
        for i in range(total_frames):
            img = Image.new("RGB", (width, height), (20, 24, 30))
            draw = ImageDraw.Draw(img)
            cx = int(80 + (width - 160) * (i / max(1, total_frames - 1)))
            draw.rectangle([cx - 35, height // 2 - 45, cx + 35, height // 2 + 45], fill=(255, 90, 50))
            frame = av.VideoFrame.from_image(img)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


class TestHighlightParsing(unittest.TestCase):
    def test_parse_gemini_json_and_clamping(self) -> None:
        raw = """```json
        {
          "clips": [
            {
              "title": "Plot twist punchline",
              "start_seconds": 10.0,
              "end_seconds": 35.0,
              "virality_score": 94,
              "category": "comedy",
              "reason": "Great comedic timing.",
              "suggested_caption": "Did not see that coming #fyp"
            },
            {
              "title": "Out of bounds clip",
              "start_seconds": -5.0,
              "end_seconds": 999.0,
              "virality_score": 78,
              "category": "reaction",
              "reason": "Clamped to duration."
            }
          ]
        }
        ```"""
        clips = parse_gemini_highlights(raw, duration_seconds=60.0, max_clips=5)
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0].title, "Plot twist punchline")
        self.assertEqual(clips[0].virality_score, 94)
        self.assertEqual(clips[1].start_seconds, 0.0)
        self.assertEqual(clips[1].end_seconds, 60.0)

    def test_detect_platform(self) -> None:
        self.assertEqual(detect_platform("https://www.youtube.com/watch?v=abc"), "youtube")
        self.assertEqual(detect_platform("https://youtu.be/abc"), "youtube")
        self.assertEqual(detect_platform("https://www.tiktok.com/@user/video/123"), "tiktok")


class TestReframerMathAndRender(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="clipper_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_crop_window_landscape(self) -> None:
        win = compute_crop_window(1920, 1080)
        self.assertEqual(win.crop_h, 1080)
        self.assertEqual(win.crop_w, 608)
        x1, y1, x2, y2 = clamp_crop_box(0.0, win, 1920, 1080)
        self.assertEqual((x1, y1, x2, y2), (0, 0, 608, 1080))
        x1, y1, x2, y2 = clamp_crop_box(9999.0, win, 1920, 1080)
        self.assertEqual((x1, y1, x2, y2), (1920 - 608, 0, 1920, 1080))

    def test_smooth_center_track_snaps_on_scene_cut(self) -> None:
        raw = [500.0, 505.0, 502.0, 1400.0, 1410.0]
        smoothed = smooth_center_track(raw, default_cx=960.0, scene_cuts={3}, alpha=0.2, deadzone_px=15.0)
        # Frames 0..2 stay steady inside deadzone; frame 3 snaps instantly on cut
        self.assertEqual(smoothed[0], 500.0)
        self.assertEqual(smoothed[1], 500.0)
        self.assertEqual(smoothed[3], 1400.0)

    def test_end_to_end_reframe_all_modes(self) -> None:
        src = _create_synthetic_video(self.tmp_dir / "source.mp4", width=640, height=360, seconds=3, fps=10)
        dur, w, h, fps = probe_video_file(src)
        self.assertGreaterEqual(dur, 2.5)
        self.assertEqual((w, h), (640, 360))

        # Offline highlight detection fallback
        clips, engine = detect_highlights(src, duration_seconds=dur, max_clips=3)
        self.assertGreaterEqual(len(clips), 1)
        self.assertIn("heuristic", engine)

        # Render 9:16 clips in all 3 modes at 360x640 (exact 9:16) for fast verification
        for mode in (CropMode.SMART_TRACK, CropMode.CENTER_CROP, CropMode.BLUR_FIT):
            out = self.tmp_dir / f"out_{mode.value}.mp4"
            render_tiktok_clip(
                source_path=src,
                output_path=out,
                start_seconds=0.2,
                end_seconds=2.2,
                crop_mode=mode,
                target_w=360,
                target_h=640,
            )
            self.assertTrue(out.is_file())
            out_dur, out_w, out_h, _ = probe_video_file(out)
            self.assertEqual((out_w, out_h), (360, 640))
            self.assertGreaterEqual(out_dur, 1.5)


class TestFastAPIHealthAndRoutes(unittest.TestCase):
    def test_health_and_index(self) -> None:
        from app.main import health_check, serve_index

        health = health_check()
        self.assertEqual(health["status"], "ok")
        self.assertIn("gemini_configured", health)

        resp = serve_index()
        self.assertTrue(Path(resp.path).is_file())


if __name__ == "__main__":
    unittest.main()
