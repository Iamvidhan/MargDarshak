# MargDarshak — Member 2: Computer Vision & Localization Module

> **Note:** This `README.md` documents **only Member 2's module** (Computer Vision, OCR, IMU tracking, Localization, and Integration Contracts).  
> The full project-level `README.md` for **MargDarshak** will be finalized after integrating Member 1 (Map & Routing) and Member 3 (Mobile/Frontend & Voice).

---

## 🎯 Scope of Member 2's Work

Member 2 answers two core questions for the system in real time:
1. **Where is the user?** → Visual landmark matching (`Room 204`, `STAIRS`, `EXIT`) + IMU step/heading tracking
2. **What is happening around the user?** → Obstacle & hazard detection (`PATH_BLOCKED`, `PERSON_AHEAD`, `STAIRS_DETECTED`, `ROUTE_DEVIATION`)

---

## 📁 Module Structure

```text
margdarshak/
├── vision/                        # Member 2 — Perception
│   ├── detector.py                # YOLOv8n object & obstacle detection
│   ├── ocr.py                     # EasyOCR sign & room-number recognition
│   ├── events.py                  # Standardized NavigationEvent types & cooldowns
│   └── vision_pipeline.py         # Fuses YOLO + OCR into rate-limited events
│
├── localization/                  # Member 2 — Positioning
│   ├── landmark_matcher.py        # Matches OCR text to building graph nodes
│   ├── imu_tracker.py             # Accelerometer step counter + gyro heading
│   ├── confidence.py              # Time-decaying confidence tracker
│   └── location_manager.py        # Fuses landmarks + IMU → current node estimate
│
├── docs/
│   └── android_ondevice.md        # Serverless / On-device Kotlin handoff guide
│
├── navigation/
│   └── building_graph.json        # Sample building map (to be replaced by Member 1)
│
├── tests/
│   ├── test_detector.py           # Unit tests for detector logic
│   ├── test_pipeline.py           # Unit tests for OCR, events, matcher, IMU, locator
│   └── test_integration.py        # End-to-end simulation & rerouting tests
│
├── engine.py                      # Central glue (NavigationGraph + Vision + Location)
├── on_device_engine.py            # Direct byte-frame wrapper (no HTTP)
├── api.py                         # Optional FastAPI bridge for laptop-based demo
├── main.py                        # CLI runner (test / simulate / image / webcam)
├── yolov8n.onnx                   # Exported YOLO model (~12.3 MB) for Android ONNX Runtime
└── requirements.txt               # Python dependencies
```

---

## ⚙️ Setup & Verification (Member 2 PC)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit & pipeline tests (no camera needed)
python main.py --mode test

# 3. Run full end-to-end simulation (with rerouting & arrival)
python main.py --mode simulate

# 4. Run integration tests
python tests/test_integration.py

# 5. Test on a hallway image or live webcam
python main.py --mode image --input path/to/hallway.jpg
python main.py --mode webcam
```

---

## 📦 What Member 2 Delivers to Teammates

### For Member 3 (Frontend / Mobile App)
- **Serverless / On-Device Android:**
  - `yolov8n.onnx` → place in `app/src/main/assets/yolov8n.onnx`
  - Follow `docs/android_ondevice.md` for ML Kit OCR, ONNX Runtime object detection, `SensorManager` IMU logic, and `MargDarshakController` structure.
- **Optional Local Demo API (if testing without on-device ML):**
  - Run `uvicorn api:app --host 0.0.0.0 --port 8000`
  - Endpoints: `POST /navigate/start`, `POST /navigate/frame`, `POST /navigate/sensors`, `GET /navigate/status`, `GET /building/nodes`

### For Member 1 (Map & Navigation)
- Shared `building_graph.json` schema expectation:
  - Room OCR resolves `"Room 204"` → `node_id = "room_204"` (and checks node `id`, `name`, `label`)
  - Landmark types recognized: `room`, `stairs`, `lift`, `exit`, `entrance`, `reception`, `washroom`, `lab`, `office`, `classroom`

---

## 🔄 Shared Data Contracts

### Output → Navigation / Frontend
```python
# LocationManager.get_location()
{
    "node_id":        "corridor_2",
    "confidence":     0.81,
    "last_landmark":  "Room 204",
    "heading_deg":    15.0,
    "movement_level": "walking"
}
```

### Output → Voice / TTS Layer
```python
NavigationEvent(
    event      = EventType.PATH_BLOCKED,
    confidence = 0.91,
    direction  = "ahead",
    extra      = {"object": "person"}
)
# event.voice_message() → "Path appears blocked by person. Finding another route."
```

### Inputs Expected from Teammates
- **From Member 1:** Updated `building_graph.json` + planned route list (`lm.set_expected_route([...])`)
- **From Member 3:** Camera frames + accelerometer/gyroscope readings (`lm.update_imu_accel(x, y, z)`, `lm.update_imu_gyro(x, y, z)`)

---

## 🚦 Standardized Event Types

| Event | Source | Default Voice Message |
|---|---|---|
| `PATH_BLOCKED` | YOLO (obstacle in center) | `"Path appears blocked by <object>. Finding another route."` |
| `PERSON_AHEAD` | YOLO (person in center) | `"Person ahead, please slow down."` |
| `OBSTACLE_DETECTED` | YOLO (non-person obstacle) | `"<Object> detected <position>."` |
| `ROOM_DETECTED` | OCR (`Room 204`, `101`, etc.) | `"<Label> is nearby."` |
| `STAIRS_DETECTED` | OCR (`STAIRS` / `STAIRCASE`) | `"Stairs ahead."` |
| `LIFT_DETECTED` | OCR (`LIFT` / `ELEVATOR`) | `"Lift ahead."` |
| `EXIT_DETECTED` | OCR (`EXIT`) | `"Exit sign detected."` |
| `ROUTE_DEVIATION` | LocationManager vs route | `"You seem to have left the route. Recalculating."` |
| `UNKNOWN_LOCATION` | Low confidence | `"I'm not sure where you are. Please walk toward a room sign."` |
