"""
MargDarshak — Stage 1: Camera Input Module
===========================================

Supports three input sources:
  1. Webcam        — CameraSource(0)   or CameraSource(1) etc.
  2. Video file    — CameraSource("path/to/video.mp4")
  3. Phone stream  — CameraSource("http://192.168.x.x:8080/video")
                     (use IP Webcam / DroidCam / similar app)

Usage
-----
    python -m src.camera            # webcam (index 0)
    python -m src.camera video.mp4  # video file
    python -m src.camera http://192.168.1.5:8080/video  # phone stream

Controls
--------
    q  — quit
    s  — save a screenshot to screenshots/
    p  — pause / resume
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class CameraConfig:
    """Tuneable camera settings."""
    width: int = 640          # Requested frame width
    height: int = 480         # Requested frame height
    target_fps: int = 30      # Display cap (won't exceed source)
    show_fps: bool = True     # Overlay FPS counter
    screenshot_dir: str = "screenshots"


# ---------------------------------------------------------------------------
# FPS Tracker
# ---------------------------------------------------------------------------
class FPSTracker:
    """Rolling-average FPS counter (smoothed over `window` frames)."""

    def __init__(self, window: int = 30):
        self._window = window
        self._times: list[float] = []

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        # Keep only the last `window` timestamps
        if len(self._times) > self._window:
            self._times = self._times[-self._window:]
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


# ---------------------------------------------------------------------------
# Camera Source
# ---------------------------------------------------------------------------
class CameraSource:
    """
    Wraps cv2.VideoCapture for webcam / video file / network stream.

    Parameters
    ----------
    source : int | str
        • int  → webcam index (0 = default camera)
        • str ending with known video extensions → video file
        • str starting with http/rtsp → network stream
    config : CameraConfig
        Optional configuration.
    """

    _VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"}

    def __init__(self, source: int | str = 0, config: CameraConfig | None = None):
        self.config = config or CameraConfig()
        self._source = source
        self._cap: cv2.VideoCapture | None = None
        self._fps_tracker = FPSTracker()
        self._paused = False
        self._last_frame: np.ndarray | None = None
        self._source_type = self._classify_source(source)

    # ----- helpers --------------------------------------------------------
    @staticmethod
    def _classify_source(source: int | str) -> str:
        if isinstance(source, int):
            return "webcam"
        s = str(source).lower()
        if s.startswith("http") or s.startswith("rtsp"):
            return "stream"
        if Path(source).suffix.lower() in CameraSource._VIDEO_EXTENSIONS:
            return "video"
        # Fallback: treat as webcam index string like "0"
        try:
            int(source)
            return "webcam"
        except ValueError:
            return "stream"

    # ----- lifecycle ------------------------------------------------------
    def open(self) -> bool:
        """Open the video source. Returns True on success."""
        src = self._source
        if self._source_type == "webcam" and isinstance(src, str):
            src = int(src)

        # Use DirectShow backend on Windows for webcams (faster open)
        if self._source_type == "webcam" and sys.platform == "win32":
            self._cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(src)

        if not self._cap.isOpened():
            print(f"[ERROR] Cannot open camera source: {self._source}")
            return False

        # Set resolution for webcam / stream
        if self._source_type != "video":
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[Camera] Source : {self._source_type} ({self._source})")
        print(f"[Camera] Resolution: {actual_w}×{actual_h}")
        return True

    def release(self):
        """Release the video source."""
        if self._cap:
            self._cap.release()
            self._cap = None

    # ----- frame reading --------------------------------------------------
    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Read the next frame.

        Returns (success, frame). If paused, returns the last frame.
        """
        if self._cap is None:
            return False, None

        if self._paused and self._last_frame is not None:
            return True, self._last_frame.copy()

        ret, frame = self._cap.read()
        if not ret:
            # For video files, loop back to start
            if self._source_type == "video":
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()
            if not ret:
                return False, None

        self._last_frame = frame
        return True, frame

    # ----- FPS ------------------------------------------------------------
    def tick_fps(self) -> float:
        """Call once per displayed frame. Returns current smoothed FPS."""
        return self._fps_tracker.tick()

    # ----- controls -------------------------------------------------------
    def toggle_pause(self):
        self._paused = not self._paused
        state = "PAUSED" if self._paused else "RESUMED"
        print(f"[Camera] {state}")

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def source_type(self) -> str:
        return self._source_type


# ---------------------------------------------------------------------------
# HUD Overlay
# ---------------------------------------------------------------------------
def draw_hud(frame: np.ndarray, fps: float, paused: bool = False) -> np.ndarray:
    """Draw FPS counter and status on the frame."""
    display = frame.copy()
    h, w = display.shape[:2]

    # FPS — top-left
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(display, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Pause indicator
    if paused:
        cv2.putText(display, "PAUSED", (w // 2 - 60, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Guide zones (left | center | right) — thin vertical lines at 1/3 & 2/3
    cv2.line(display, (w // 3, 0), (w // 3, h), (255, 255, 255), 1)
    cv2.line(display, (2 * w // 3, 0), (2 * w // 3, h), (255, 255, 255), 1)

    # Zone labels — bottom
    for label, x in [("LEFT", w // 6), ("CENTER", w // 2), ("RIGHT", 5 * w // 6)]:
        cv2.putText(display, label, (x - 30, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return display


# ---------------------------------------------------------------------------
# Screenshot helper
# ---------------------------------------------------------------------------
def save_screenshot(frame: np.ndarray, directory: str = "screenshots") -> str:
    """Save frame as timestamped PNG. Returns the file path."""
    os.makedirs(directory, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(directory, f"margdarshak_{timestamp}.png")
    cv2.imwrite(path, frame)
    print(f"[Camera] Screenshot saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Main loop — run when invoked directly
# ---------------------------------------------------------------------------
def run_camera(source: int | str = 0, config: CameraConfig | None = None):
    """
    Main camera loop. Opens source, shows live feed with HUD, handles keys.
    """
    config = config or CameraConfig()
    cam = CameraSource(source, config)

    if not cam.open():
        sys.exit(1)

    print("\n[MargDarshak Camera — Stage 1]")
    print("  q / Esc / X → quit  |  s → screenshot  |  p → pause/resume\n")

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)

    window_name = "MargDarshak — Camera"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret:
                print("[Camera] No frame received — exiting.")
                break

            fps = cam.tick_fps()

            # Draw HUD
            display = draw_hud(frame, fps, cam.is_paused)

            cv2.imshow(window_name, display)

            # --- Key & window-close handling ---
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[Camera] Quit requested.")
                break
            elif key == ord("s"):
                save_screenshot(frame, config.screenshot_dir)
            elif key == ord("p"):
                cam.toggle_pause()

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[Camera] Window closed.")
                break

    except KeyboardInterrupt:
        print("\n[Camera] Interrupted.")
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        cam.release()
        cv2.destroyAllWindows()
        print("[Camera] Released.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Parse source from command line
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        # Try to interpret as int (webcam index)
        try:
            src = int(arg)
        except ValueError:
            src = arg  # file path or URL
    else:
        src = 0  # default webcam

    run_camera(source=src)
