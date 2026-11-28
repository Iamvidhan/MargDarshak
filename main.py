"""
MargDarshak — Main Demo Runner
Member 2 | Computer Vision & Localization Engineer

Demonstrates the full pipeline without an Android phone:
  - Simulated camera frames (or real webcam)
  - Object detection (YOLO)
  - OCR landmark recognition
  - Location estimation
  - Navigation event generation

Usage:
    # Run logic-only tests (no camera needed):
    python main.py --mode test

    # Run with webcam:
    python main.py --mode webcam

    # Run on a static image:
    python main.py --mode image --input path/to/image.jpg

    # Run full end-to-end simulation:
    python main.py --mode simulate
"""

import argparse
import sys
import os
import json
import time

# ── Ensure project root is on path ──
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

GRAPH_PATH = os.path.join(ROOT, "navigation", "building_graph.json")


# ════════════════════════════════════════════════════
# MODE: test  — logic tests, no camera needed
# ════════════════════════════════════════════════════
def run_tests():
    print("\n" + "="*55)
    print("  MargDarshak — Logic Tests (no camera required)")
    print("="*55 + "\n")
    os.system(f"{sys.executable} tests/test_detector.py")
    os.system(f"{sys.executable} tests/test_vision_pipeline.py")


# ════════════════════════════════════════════════════
# MODE: simulate  — full pipeline with fake data
# ════════════════════════════════════════════════════
def run_simulation():
    print("\n" + "="*55)
    print("  MargDarshak — Full Simulation Demo")
    print("="*55 + "\n")

    from localization.location_manager import LocationManager
    from localization.imu_tracker      import IMUTracker
    from vision.events                 import NavigationEvent, EventType

    lm = LocationManager(GRAPH_PATH, start_node="entrance")

    # Planned route from Member 1
    route = ["entrance", "corridor_1", "corridor_2", "room_204"]
    lm.set_expected_route(route)
    print(f"  Planned route: {' → '.join(route)}\n")

    # ── Step 1: User walks from entrance ──
    print("STEP 1: User starts walking from entrance...")
    lm.imu.inject_simulated_movement(steps=12)
    _print_location(lm)
    time.sleep(0.5)

    # ── Step 2: OCR sees "Corridor 1" sign ──
    print("\nSTEP 2: OCR detects 'CORRIDOR 1' sign...")
    lm.update_from_ocr([{
        "text": "Corridor 1", "category": "unknown",
        "room_number": None, "confidence": 0.82
    }])
    _print_location(lm)
    time.sleep(0.5)

    # ── Step 3: Obstacle blocks path! ──
    print("\nSTEP 3: YOLO detects person blocking center path!")
    from vision.events import NavigationEvent, EventType
    blocked_event = NavigationEvent(
        event=EventType.PATH_BLOCKED,
        confidence=0.91,
        direction="ahead",
        extra={"object": "person"}
    )
    msg = blocked_event.voice_message()
    print(f"  🔊 Voice: \"{msg}\"")
    print("  → Member 1 will re-run A* to find alternate route")
    time.sleep(0.5)

    # ── Step 4: OCR sees Room 101 (off route) ──
    print("\nSTEP 4: OCR detects 'Room 101' (not in planned route)...")
    lm.update_from_ocr([{
        "text": "Room 101", "category": "room",
        "room_number": "101", "confidence": 0.90
    }])
    _print_location(lm)
    deviation = lm.check_route_deviation()
    if deviation:
        print(f"  🔊 Voice: \"{deviation.voice_message()}\"")
    time.sleep(0.5)

    # ── Step 5: Navigate via corridor_3 (alternate route) ──
    print("\nSTEP 5: Taking alternate route via Corridor 3...")
    new_route = ["room_101", "corridor_1", "corridor_3", "corridor_2", "room_204"]
    lm.set_expected_route(new_route)
    lm.imu.inject_simulated_movement(steps=20, heading_change_deg=90)
    _print_location(lm)
    time.sleep(0.5)

    # ── Step 6: Destination reached ──
    print("\nSTEP 6: OCR detects 'Room 204' — destination reached!")
    lm.update_from_ocr([{
        "text": "Room 204", "category": "room",
        "room_number": "204", "confidence": 0.97
    }])
    loc = lm.get_location()
    print(f"  📍 Location: {loc['node_id']} | Confidence: {loc['confidence']:.0%}")
    print(f"  🔊 Voice: \"Room 204 — you have arrived at your destination.\"")

    print("\n" + "="*55)
    print("  ✅ Simulation Complete!")
    print("     This demonstrates:")
    print("     • OCR → landmark match → location update")
    print("     • YOLO → path blocked → voice alert")
    print("     • Route deviation detection")
    print("     • IMU step + heading tracking")
    print("="*55 + "\n")


# ════════════════════════════════════════════════════
# MODE: image  — static image file
# ════════════════════════════════════════════════════
def run_image(image_path: str):
    print(f"\nProcessing image: {image_path}")
    try:
        from vision.vision_pipeline import VisionPipeline
        pipeline = VisionPipeline()
        events = pipeline.process_image_file(image_path)

        if not events:
            print("No navigation-relevant content detected.")
        else:
            print(f"\nDetected {len(events)} event(s):\n")
            for e in events:
                d = e.to_dict()
                msg = e.voice_message()
                print(f"  [{d['event']}] conf={d['confidence']:.2f}")
                if msg:
                    print(f"  🔊 \"{msg}\"")
                print()
    except Exception as ex:
        print(f"Error: {ex}")


# ════════════════════════════════════════════════════
# MODE: webcam  — live camera feed
# ════════════════════════════════════════════════════
def run_webcam():
    try:
        import cv2
    except ImportError:
        print("opencv-python not installed. Run: pip install opencv-python")
        return

    print("\nStarting webcam... Press 'q' to quit.\n")

    from vision.vision_pipeline import VisionPipeline
    from localization.location_manager import LocationManager

    pipeline = VisionPipeline()
    lm       = LocationManager(GRAPH_PATH, start_node="entrance")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        events = pipeline.process(frame)

        for e in events:
            lm.update_from_vision([e])
            msg = e.voice_message()
            if msg:
                print(f"🔊 {msg}")

        # Display location overlay
        loc = lm.get_location()
        overlay = (
            f"Node: {loc['node_id'] or 'Unknown'} | "
            f"Conf: {loc['confidence']:.0%} | "
            f"Move: {loc['movement_level']}"
        )
        cv2.putText(frame, overlay, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("MargDarshak CV", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════
def _print_location(lm):
    loc = lm.get_location()
    print(f"  📍 Node: {loc['node_id'] or 'Unknown'} | "
          f"Confidence: {loc['confidence']:.0%} | "
          f"Last landmark: {loc['last_landmark'] or 'none'}")


# ════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MargDarshak CV Demo")
    parser.add_argument("--mode", choices=["test", "simulate", "image", "webcam"],
                        default="simulate", help="Demo mode")
    parser.add_argument("--input", type=str, default="",
                        help="Image path (for --mode image)")
    args = parser.parse_args()

    if args.mode == "test":
        run_tests()
    elif args.mode == "simulate":
        run_simulation()
    elif args.mode == "image":
        if not args.input:
            print("Provide --input path/to/image.jpg")
        else:
            run_image(args.input)
    elif args.mode == "webcam":
        run_webcam()
