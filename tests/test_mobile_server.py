"""Unit tests for mobile_server.py."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

import mobile_server


def test_mobile_server_endpoints(tmp_path):
    # Pre-seed a lightweight pipeline (no MiDaS download in unit test)
    mobile_server._pipeline = mobile_server.PipelineHolder(use_depth=False)
    client = TestClient(mobile_server.app)

    # 1. HTML page loads
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "MargDarshak" in r_home.text

    # 2. Frame upload works
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    r_frame = client.post(
        "/api/frame",
        files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
        data={"language": "en"},
    )
    assert r_frame.status_code == 200
    payload = r_frame.json()
    assert "event" in payload
    assert payload["language"] == "en"

    # 3. Ask endpoint adapts language
    r_ask = client.post("/api/ask", json={"question": "Mere saamne kya hai?"})
    assert r_ask.status_code == 200
    assert r_ask.json()["language"] == "hinglish"

    # 4. Self-signed cert generation
    cert_p, key_p = mobile_server.ensure_self_signed_cert(cert_dir=str(tmp_path))
    assert (tmp_path / "cert.pem").exists()
    assert (tmp_path / "key.pem").exists()
    assert cert_p.endswith("cert.pem") and key_p.endswith("key.pem")
