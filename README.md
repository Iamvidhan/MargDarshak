# MargDarshak — Context-Aware Indoor Mobility Assistant

Voice-first indoor mobility assistant combining floor-plan semantic navigation graphs (**Member 1**), real-time Computer Vision + OCR + IMU localization (**Member 2**), and an accessible Voice-First Mobile/Web Frontend (**Member 3**).

---

## Architecture Overview

- **Member 1 (`building_ingestion/`):** Converts floor-plan images into validated `Building` JSON (`schema_version: "1.0"`), computes A* routes across single or multi-floor buildings, respects accessibility/stairs preferences, and generates step-by-step instructions + floor overlays.
- **Member 2 (`vision/` + `localization/`):** Runs YOLOv8n obstacle/person detection, EasyOCR landmark/room sign recognition, IMU step/heading estimation, confidence scoring, and route-deviation / `PATH_BLOCKED` detection.
- **Member 3 (`frontend/` + `app_server.py` + `integrated_engine.py`):** Voice-first accessible web app (SpeechRecognition in Hindi/Hinglish/English + SpeechSynthesis TTS + live camera & sensor streaming + interactive floorplan map + demo simulation controls) connected to the unified Member 1 + Member 2 engine.

---

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install all dependencies (requires Tesseract OCR on system PATH)
pip install -r requirements.txt

# 3. Launch the full integrated MargDarshak app (Member 1 + Member 2 + Member 3)
uvicorn app_server:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000 in your browser (or http://<PC_IP>:8000 on phone)
```

---

## Documentation

- [Building JSON Schema](docs/building_schema.md)
- [Floor-Plan Ingestion](docs/ingestion.md)
- [Navigation API & Integration](docs/navigation_api.md)
- [Android On-Device Handoff](docs/android_ondevice.md)
