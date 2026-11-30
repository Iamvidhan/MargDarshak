"""
MargDarshak — Mobile Web App Server (Phone Camera + Mic + Speaker)
==================================================================

Serves a mobile-friendly web app over HTTPS so you can open MargDarshak
directly in Chrome on your phone (using your phone's rear camera, mic,
and speaker) while your laptop runs YOLO + Temporal Memory + MiDaS + Stairs.

Usage
-----
    python mobile_server.py

Then on your phone (connected to the same Wi-Fi or hotspot):
    Open the printed https://<laptop-ip>:8000 URL in Chrome.
    (Tap "Advanced → Proceed" once for the self-signed local certificate.)
"""

from __future__ import annotations

import datetime
import ipaddress
import os
import socket
import threading
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from src.agent import AgentConfig, MargDarshakAgent, describe_current_scene
from src.conversation import SceneContext, answer_question
from src.spatial import DepthEstimator, DepthSummary
from src.stairs import StairDetector, StairObservation, StairStateMachine
from src.vision import FrameDetections, VisionDetector


# ---------------------------------------------------------------------------
# Local IP & Self-Signed HTTPS Certificate (required by Chrome for Camera/Mic)
# ---------------------------------------------------------------------------
def get_local_ip() -> str:
    """Detect the laptop's LAN/hotspot IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def ensure_self_signed_cert(cert_dir: str = ".certs") -> tuple[str, str]:
    """Generate a self-signed cert for localhost + local IP if missing."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    os.makedirs(cert_dir, exist_ok=True)
    cert_path = Path(cert_dir) / "cert.pem"
    key_path = Path(cert_dir) / "key.pem"
    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "MargDarshak Local")]
    )
    now = datetime.datetime.now(datetime.timezone.utc)
    local_ip = get_local_ip()
    alt_names: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        alt_names.append(x509.IPAddress(ipaddress.ip_address(local_ip)))
    except ValueError:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


# ---------------------------------------------------------------------------
# Shared Pipeline State
# ---------------------------------------------------------------------------
class PipelineHolder:
    """Thread-safe container for the MargDarshak vision/agent pipeline."""

    def __init__(self, use_depth: bool = True):
        self.lock = threading.Lock()
        self.detector = VisionDetector()
        self.depth_est = DepthEstimator() if use_depth else None
        self.stair_det = StairDetector()
        self.stair_fsm = StairStateMachine()
        self.agent = MargDarshakAgent(AgentConfig(language="en"))

        self.last_dets = FrameDetections()
        self.last_depth = DepthSummary()
        self.last_stair_obs = StairObservation()
        self.last_frame: np.ndarray | None = None


_pipeline: PipelineHolder | None = None
_pipeline_loading = False
_pipeline_lock = threading.Lock()


def get_pipeline() -> PipelineHolder:
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _pipeline = PipelineHolder()
    return _pipeline


def _warm_pipeline_async() -> None:
    global _pipeline_loading
    if _pipeline is not None or _pipeline_loading:
        return
    _pipeline_loading = True
    threading.Thread(target=get_pipeline, name="MargDarshak-Warmup", daemon=True).start()


# ---------------------------------------------------------------------------
# FastAPI App & Endpoints
# ---------------------------------------------------------------------------
app = FastAPI(title="MargDarshak Mobile")


class AskRequest(BaseModel):
    question: str = ""
    language: str | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return MOBILE_HTML


@app.post("/api/frame")
async def process_frame(
    file: UploadFile = File(...),
    language: str = Form("en"),
) -> JSONResponse:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "invalid_image"}, status_code=400)

    if _pipeline is None:
        _warm_pipeline_async()
        return JSONResponse(
            {
                "event": "WARMING_UP",
                "message": "",
                "should_speak": False,
                "interrupt": False,
                "language": language,
                "stairs_phase": "NONE",
                "boxes": [],
            }
        )

    pipe = get_pipeline()
    with pipe.lock:
        if language in ("en", "hi", "hinglish") and pipe.agent.state["language"] != language:
            pipe.agent.set_language(language)

        dets = pipe.detector.detect(frame)
        depth_sum = pipe.depth_est.estimate(frame) if pipe.depth_est else DepthSummary()
        stair_obs = pipe.stair_det.detect(frame, depth_map=depth_sum.depth_map)
        stair_upd = pipe.stair_fsm.update(stair_obs, language=pipe.agent.state["language"])
        decision = pipe.agent.step(dets, depth_summary=depth_sum, stair_update=stair_upd)

        pipe.last_dets = dets
        pipe.last_depth = depth_sum
        pipe.last_stair_obs = stair_obs
        pipe.last_frame = frame

        h, w = frame.shape[:2]
        boxes = [
            {
                "label": d.label,
                "zone": d.zone,
                "distance": d.distance,
                "conf": round(d.confidence, 2),
                "bbox": [
                    round(d.bbox[0] / w, 3),
                    round(d.bbox[1] / h, 3),
                    round(d.bbox[2] / w, 3),
                    round(d.bbox[3] / h, 3),
                ],
            }
            for d in dets.relevant
            if not MargDarshakAgent._is_self_body_part(d)
        ]

        return JSONResponse(
            {
                "event": decision.event,
                "message": decision.message,
                "should_speak": decision.should_speak,
                "interrupt": decision.interrupt,
                "language": pipe.agent.state["language"],
                "stairs_phase": pipe.stair_fsm.phase.value,
                "boxes": boxes,
            }
        )


@app.post("/api/ask")
def ask_scene(req: AskRequest) -> JSONResponse:
    pipe = get_pipeline()
    with pipe.lock:
        cur_lang = req.language or pipe.agent.state["language"]
        if not req.question.strip():
            reply = describe_current_scene(pipe.last_dets, cur_lang)
            detected_lang = cur_lang
        else:
            ctx = SceneContext(
                frame_dets=pipe.last_dets,
                depth_summary=pipe.last_depth,
                stair_obs=pipe.last_stair_obs,
                stair_phase=pipe.stair_fsm.phase,
                frame_bgr=pipe.last_frame,
            )
            reply, detected_lang = answer_question(req.question, ctx, current_language=cur_lang)

        if detected_lang != pipe.agent.state["language"]:
            pipe.agent.set_language(detected_lang)

        return JSONResponse({"reply": reply, "language": detected_lang})


# ---------------------------------------------------------------------------
# Mobile Web App UI (Single-Page HTML + JS)
# ---------------------------------------------------------------------------
MOBILE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>MargDarshak</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: #0b0f17; color: #f8fafc; height: 100dvh; display: flex; flex-direction: column; overflow: hidden; }
    .topbar { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; background: #111827; border-bottom: 1px solid #1f2937; }
    .brand { font-weight: 700; font-size: 1.05rem; letter-spacing: 0.4px; }
    .badge { background: #2563eb; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
    .stage { position: relative; flex: 1; background: #000; display: flex; align-items: center; justify-content: center; overflow: hidden; }
    video, canvas { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
    .caption { position: absolute; bottom: 12px; left: 12px; right: 12px; background: rgba(15, 23, 42, 0.85); padding: 12px 14px; border-radius: 12px; border: 1px solid #334155; font-size: 1rem; line-height: 1.35; }
    .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding: 12px; background: #111827; border-top: 1px solid #1f2937; }
    button { border: none; border-radius: 12px; padding: 15px 10px; font-size: 1rem; font-weight: 700; color: #fff; cursor: pointer; }
    #startBtn { grid-column: span 2; background: #16a34a; }
    #askBtn { background: #2563eb; }
    #micBtn { background: #7c3aed; }
    #micBtn.active { background: #dc2626; }
  </style>
</head>
<body>
  <div class="topbar">
    <span class="brand">MargDarshak</span>
    <span id="langBadge" class="badge" onclick="cycleLang()">EN</span>
  </div>

  <div class="stage">
    <video id="video" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
    <div id="caption" class="caption">Tap <b>Start Assistant</b> to grant camera &amp; audio permissions.</div>
  </div>

  <div class="controls">
    <button id="startBtn" onclick="startApp()">Start Assistant</button>
    <button id="askBtn" onclick="askAhead()" style="display:none;">What's Ahead?</button>
    <button id="micBtn" onclick="toggleMic()" style="display:none;">Mic: OFF</button>
  </div>

  <script>
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const ctx = overlay.getContext("2d");
    const caption = document.getElementById("caption");
    const langBadge = document.getElementById("langBadge");
    const langs = ["en", "hi", "hinglish"];
    let currentLang = "en";
    let running = false;
    let busy = false;
    let speaking = false;
    let lastSpokenAt = 0;
    let recognition = null;
    let micActive = false;

    const capCanvas = document.createElement("canvas");
    const capCtx = capCanvas.getContext("2d");

    function speakText(text, lang, interrupt = false) {
      if (!text) return;
      const now = Date.now();
      if (speaking && (!interrupt || (now - lastSpokenAt) < 1500)) {
        return;
      }
      caption.textContent = text;
      if (!("speechSynthesis" in window)) return;
      if (interrupt) window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = lang === "hi" ? "hi-IN" : "en-IN";
      u.rate = 1.02;
      speaking = true;
      lastSpokenAt = now;
      u.onend = () => { speaking = false; };
      u.onerror = () => { speaking = false; };
      window.speechSynthesis.speak(u);
    }

    function cycleLang() {
      currentLang = langs[(langs.indexOf(currentLang) + 1) % langs.length];
      langBadge.textContent = currentLang.toUpperCase();
      const msg = currentLang === "hi" ? "हिंदी मोड चालू है।" : (currentLang === "hinglish" ? "Hinglish mode chalu hai." : "English mode active.");
      speakText(msg, currentLang, true);
    }

    async function startApp() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } }
        });
        video.srcObject = stream;
        running = true;
        document.getElementById("startBtn").style.display = "none";
        document.getElementById("askBtn").style.display = "block";
        document.getElementById("micBtn").style.display = "block";
        speakText("MargDarshak ready.", currentLang, true);
        setInterval(sendFrame, 250);
      } catch (e) {
        caption.textContent = "Permission error: " + e.message;
      }
    }

    async function sendFrame() {
      if (!running || busy || video.videoWidth === 0) return;
      busy = true;
      try {
        capCanvas.width = 480;
        capCanvas.height = 360;
        capCtx.drawImage(video, 0, 0, 480, 360);
        const blob = await new Promise(res => capCanvas.toBlob(res, "image/jpeg", 0.7));
        const fd = new FormData();
        fd.append("file", blob, "frame.jpg");
        fd.append("language", currentLang);
        const r = await fetch("/api/frame", { method: "POST", body: fd });
        const data = await r.json();
        drawBoxes(data.boxes || [], data.stairs_phase, data.event);
        if (data.should_speak && data.message && (Date.now() - lastSpokenAt) >= 2000) {
          speakText(data.message, data.language, data.interrupt);
        }
      } catch (_) {}
      busy = false;
    }

    function drawBoxes(boxes, stairsPhase = "NONE", eventName = "") {
      overlay.width = overlay.clientWidth;
      overlay.height = overlay.clientHeight;
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      if (stairsPhase && stairsPhase !== "NONE") {
        ctx.fillStyle = "rgba(147, 51, 234, 0.85)";
        ctx.fillRect(10, 10, 210, 28);
        ctx.fillStyle = "#fff";
        ctx.font = "bold 14px system-ui";
        ctx.fillText(`STAIRS: ${stairsPhase}`, 18, 29);
      }
      for (const b of boxes) {
        const [x1, y1, x2, y2] = b.bbox;
        const px = x1 * overlay.width, py = y1 * overlay.height;
        const pw = (x2 - x1) * overlay.width, ph = (y2 - y1) * overlay.height;
        ctx.strokeStyle = (b.zone === "center" && b.distance === "near") ? "#ef4444" : "#22c55e";
        ctx.lineWidth = 3;
        ctx.strokeRect(px, py, pw, ph);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.font = "bold 14px system-ui";
        ctx.fillText(`${b.label} (${b.distance})`, px + 4, Math.max(18, py - 6));
      }
    }

    async function askAhead(spokenQuestion = "") {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: spokenQuestion, language: currentLang })
      });
      const data = await r.json();
      if (data.language && data.language !== currentLang) {
        currentLang = data.language;
        langBadge.textContent = currentLang.toUpperCase();
      }
      speakText(data.reply, currentLang, true);
    }

    function toggleMic() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) {
        caption.textContent = "Speech recognition not supported in this browser. Use 'What\\'s Ahead?' button.";
        return;
      }
      const btn = document.getElementById("micBtn");
      if (micActive) {
        micActive = false;
        btn.textContent = "Mic: OFF";
        btn.classList.remove("active");
        if (recognition) recognition.stop();
        return;
      }
      micActive = true;
      btn.textContent = "Mic: ON";
      btn.classList.add("active");
      recognition = new SR();
      recognition.continuous = true;
      recognition.interimResults = false;
      recognition.lang = currentLang === "hi" ? "hi-IN" : "en-IN";
      recognition.onresult = (ev) => {
        if (speaking) return;
        const text = ev.results[ev.results.length - 1][0].transcript;
        caption.textContent = "You: " + text;
        askAhead(text);
      };
      recognition.onend = () => { if (micActive) recognition.start(); };
      recognition.start();
    }
  </script>
</body>
</html>
"""


def main() -> None:
    import sys

    port = int(os.environ.get("PORT", "8000"))
    is_cloud = bool(os.environ.get("SPACE_ID")) or os.environ.get("MARGDARSHAK_HTTP") == "1"
    use_http = ("--http" in sys.argv) or is_cloud
    ip = get_local_ip()

    # Warm up models in background so GET / opens immediately even on cold start
    _warm_pipeline_async()

    if use_http:
        print("\n" + "=" * 58)
        print("  MargDarshak Mobile Server (HTTP Mode)")
        print("=" * 58)
        print(f"  Local / Cloud Port: {port}")
        print(f"  LAN URL (with chrome://flags):   http://{ip}:{port}")
        print("=" * 58 + "\n")
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
        return

    cert_path, key_path = ensure_self_signed_cert()
    print("\n" + "=" * 58)
    print("  MargDarshak Mobile Server — Ready for Phone Demo")
    print("=" * 58)
    print(f"  Open on your phone Chrome:  https://{ip}:{port}")
    print("  (Tap 'Advanced → Proceed' once for the local HTTPS cert)")
    print("=" * 58 + "\n")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        ssl_certfile=cert_path,
        ssl_keyfile=key_path,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
