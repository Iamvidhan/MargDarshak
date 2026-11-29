"""Unit tests for Stage 8 — Conversational Vision Module."""

from src.conversation import SceneContext, answer_question
from src.stairs import StairObservation, StairPhase
from src.vision import Detection, FrameDetections


def _det(label: str, zone: str = "center", distance: str = "medium", bbox=(200, 150, 400, 350)) -> Detection:
    return Detection(
        label=label,
        confidence=0.90,
        bbox=bbox,
        zone=zone,
        distance=distance,
        height_ratio=0.35,
        area_ratio=0.15,
        is_relevant=True,
    )


def test_demo_g_table_and_bottle_question():
    table = _det("dining table", bbox=(100, 260, 540, 460))
    bottle = _det("bottle", bbox=(280, 180, 340, 275))
    ctx = SceneContext(frame_dets=FrameDetections(detections=[table, bottle], relevant=[table, bottle]))

    reply, lang = answer_question("Is there anything on the table?", ctx, "en")
    assert lang == "en"
    assert reply == "There is a table ahead with a bottle on it."


def test_automatic_language_adaptation_hinglish_and_hindi():
    bottle = _det("bottle")
    ctx = SceneContext(frame_dets=FrameDetections(detections=[bottle], relevant=[bottle]))

    reply_hinglish, lang_h = answer_question("Mere saamne kya hai?", ctx, "en")
    assert lang_h == "hinglish"
    assert "bottle" in reply_hinglish.lower()

    reply_hi, lang_hi = answer_question("आगे रास्ता साफ़ है?", ctx, "en")
    assert lang_hi == "hi"
    assert "बोतल" in reply_hi


def test_stairs_and_path_clear_questions():
    ctx_stairs = SceneContext(
        frame_dets=FrameDetections(),
        stair_obs=StairObservation(detected=True, confidence=0.85, visible_steps=5),
        stair_phase=StairPhase.ON_STAIRS,
    )
    reply, lang = answer_question("Where are the stairs?", ctx_stairs, "en")
    assert lang == "en"
    assert "About 5 steps remaining" in reply

    ctx_clear = SceneContext(frame_dets=FrameDetections())
    reply_clear, _ = answer_question("Is the path clear?", ctx_clear, "en")
    assert "You can go ahead" in reply_clear
