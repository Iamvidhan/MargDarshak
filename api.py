"""
MargDarshak - FastAPI Backend Server
Member 3's Android app sends data HERE via HTTP.

This is the integration point between:
  - Android app (Member 3)
  - CV + Localization (Member 2)
  - Navigation graph (Member 1)

Run with:
    pip install fastapi uvicorn python-multipart
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Android connects to: http://<YOUR_PC_IP>:8000
"""

import io
import os
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any

from engine import MargDarshakEngine

# ── Graph path ──
GRAPH_PATH = os.path.join(os.path.dirname(__file__), "navigation", "building_graph.json")

app    = FastAPI(title="MargDarshak API", version="1.0")
engine = MargDarshakEngine(GRAPH_PATH, start_node="entrance")

# Allow Android app to connect from any IP
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


# ══════════════════════════════════════════════════
# REQUEST / RESPONSE MODELS
# ══════════════════════════════════════════════════

class DestinationRequest(BaseModel):
    destination_node: str          # e.g. "room_204"
    start_node: Optional[str] = None

class SensorRequest(BaseModel):
    accel: Dict[str, float]        # {"x": 0.1, "y": 9.8, "z": 0.3}
    gyro:  Dict[str, float]        # {"x": 0.0, "y": 0.0, "z": 0.1}


# ══════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════

@app.get("/")
def root():
    return {"status": "MargDarshak running", "version": "1.0"}


@app.post("/navigate/start")
def start_navigation(req: DestinationRequest):
    """
    Member 3 calls this after speech recognition resolves the destination.

    Android call example:
        POST /navigate/start
        { "destination_node": "room_204" }

    Returns first instruction to speak.
    """
    result = engine.set_destination(req.destination_node, req.start_node)
    return result


@app.post("/navigate/frame")
async def process_frame(image: UploadFile = File(...)):
    """
    Member 3 sends camera frames here (~5-10 FPS from Android CameraX).

    Android sends a JPEG image as multipart/form-data.

    Returns:
        {
            "speak":    "Stairs ahead.",   # TTS string (null = silent)
            "location": { ... },
            "arrived":  false,
            "rerouted": false
        }
    """
    try:
        import cv2
        contents = await image.read()
        nparr    = np.frombuffer(contents, np.uint8)
        frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image")

        result = engine.process_frame(frame)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/navigate/sensors")
def update_sensors(req: SensorRequest):
    """
    Member 3 sends accelerometer + gyroscope data here at ~50Hz.

    Android SensorManager data → POST here.
    """
    engine.update_sensors(req.accel, req.gyro)
    return {"status": "ok"}


@app.get("/navigate/status")
def get_status():
    """
    Member 3 polls this for the current navigation status (optional).
    Useful for debug UI on Android.
    """
    return engine.get_status()


@app.get("/building/nodes")
def get_nodes():
    """
    Returns all building nodes — Member 3 uses this to show destination list.
    User can pick "Room 204" from a dropdown or speech → this list.
    """
    nodes = engine.graph.nodes
    return {
        "nodes": [
            {
                "id":   nid,
                "name": n.get("name", nid),
                "type": n.get("type", "unknown"),
            }
            for nid, n in nodes.items()
        ]
    }
