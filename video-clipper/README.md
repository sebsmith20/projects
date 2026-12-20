# ClipCut Studio (`video-clipper`)

AI-powered video clipping studio that turns longer **YouTube** and **TikTok** videos (or local MP4 uploads) into **9:16 vertical TikTok-ready clips** featuring the funniest and highest-retention moments.

## Features

- **YouTube & TikTok Ingestion**: Paste any YouTube or TikTok URL (`yt-dlp`), or upload a local `.mp4`/`.mov`/`.mkv`/`.webm` file.
- **Gemini Multimodal Highlight Detection**: Uploads a lightweight proxy to `gemini-4-hydrogen` to spot punchlines, comedic timing, hooks, and visual reactions — returning ranked clip candidates with virality scores, timestamps, reasoning, and ready-to-paste TikTok captions.
- **9:16 Smart Face-Tracking Reframer**:
  - `smart_track`: Tracks the active speaker's face (OpenCV Haar cascade) with deadzone hysteresis, exponential smoothing, and instant scene-cut snapping.
  - `center_crop`: Crisp static 9:16 center crop.
  - `blur_fit`: Keeps the full 16:9 frame centered over a blurred 9:16 background (ideal for gaming or screen recordings).
- **Web Studio UI**: Preview clips in an authentic 9:16 viewport, fine-tune start/end timestamps (`-1s / +1s`), switch framing modes, render to `1080×1920` H.264/AAC MP4, copy suggested TikTok captions, and download.

## Quick Start

### 1. System Prerequisites

Install **FFmpeg** (recommended for fastest encoding and proxy generation):

- **macOS**: `brew install ffmpeg`
- **Ubuntu/Debian**: `sudo apt-get install ffmpeg`
- **Windows**: `winget install Gyan.FFmpeg`

### 2. Install Python Dependencies

```bash
cd video-clipper
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Gemini API Key

```bash
cp .env.example .env
```

Edit `.env` and add your Gemini API key (free tier available from [Google AI Studio](https://aistudio.google.com/apikey)):

```env
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-4-hydrogen
```

> Without a `GEMINI_API_KEY`, the app still works in offline mode using an audio-energy peak fallback so you can test the UI and 9:16 reframer right away.

### 4. Run the Studio Web App

```bash
uvicorn app.main:app --reload --port 8000
```

Then open `http://localhost:8000` in your browser.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
