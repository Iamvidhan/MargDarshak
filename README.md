# MargDarshak — Camera-First Visual Assistance Agent

MargDarshak is a real-time visual assistance prototype for visually impaired users. It observes the live environment from a camera feed (no maps, GPS, or floor plans required), reasons over temporal and spatial context, and speaks concise guidance in **English**, **Hindi**, and **Hinglish**.

## Architecture

```text
Camera (OpenCV: webcam / video / phone stream)
   ├── YOLOv8n Object Detection (zones: left / center / right + distance)
   ├── Temporal Memory (multi-frame confirmation + approach detection)
   ├── MiDaS Depth + Spatial Relations (walls, "bottle on table")
   ├── Stairs State Machine (detected → approaching → on stairs → steps left → end)
   └── Agent Decision Layer (critical-only alerts + uncertainty phrasing)
          │
          ├── Voice Output (EN / HI / Hinglish neural TTS + offline SAPI5 fallback)
          └── Conversational Vision (hands-free mic STT + auto language adaptation)
```

## Quick Start

### Option 1: One-Command Docker Start (Recommended)

```bash
docker compose up --build
```

Then open **`http://localhost:8000`** (works directly in Chrome with zero API keys or `.env` file needed).

### Option 2: Local Python Virtual Environment

```powershell
# Run with laptop webcam + mic
.\.venv\Scripts\python.exe main.py

# Test on a recorded video (e.g., stairs demo)
.\.venv\Scripts\python.exe main.py --source path\to\video.mp4

# Test with a phone camera (IP Webcam app on same Wi-Fi)
.\.venv\Scripts\python.exe main.py --source http://192.168.1.5:8080/video
```

### Controls
- **`Space`** — describe what is in front of you right now
- **`l`** — switch language (`en` → `hi` → `hinglish`) *(also auto-adapts when speaking!)*
- **`h`** — toggle debug HUD overlay on/off
- **`s`** — save screenshot to `screenshots/`
- **`p`** — pause / resume
- **`q` / `Esc` / `X`** — quit

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
