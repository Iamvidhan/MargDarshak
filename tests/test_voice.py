"""Unit tests for Stage 3 — Voice Output Module."""

import threading
import time

from src.voice import (
    VOICE_MAP,
    VoiceConfig,
    VoiceEngine,
    VoicePriority,
    resolve_voice_id,
)


def test_priority_ordering():
    spoken: list[str] = []
    gate = threading.Event()
    done = threading.Event()

    def fake_speak(text: str) -> None:
        if text == "first":
            gate.wait(timeout=2.0)
        spoken.append(text)
        if len(spoken) == 3:
            done.set()

    voice = VoiceEngine(VoiceConfig(), speak_fn=fake_speak)
    voice.start()

    # Hold worker on "first", then queue NORMAL and URGENT
    voice.speak("first", priority=VoicePriority.NORMAL)
    time.sleep(0.05)
    voice.speak("normal_msg", priority=VoicePriority.NORMAL)
    voice.speak("urgent_msg", priority=VoicePriority.URGENT)
    gate.set()

    assert done.wait(timeout=2.0)
    voice.stop()
    assert spoken == ["first", "urgent_msg", "normal_msg"]


def test_interrupt_clears_pending_queue():
    spoken: list[str] = []
    gate = threading.Event()
    done = threading.Event()

    def fake_speak(text: str) -> None:
        if text == "blocking":
            gate.wait(timeout=2.0)
        spoken.append(text)
        if text == "obstacle_now":
            done.set()

    voice = VoiceEngine(VoiceConfig(), speak_fn=fake_speak)
    voice.start()

    voice.speak("blocking", priority=VoicePriority.NORMAL)
    time.sleep(0.05)
    voice.speak("stale_1", priority=VoicePriority.NORMAL)
    voice.speak("stale_2", priority=VoicePriority.NORMAL)
    voice.speak("obstacle_now", priority=VoicePriority.URGENT, interrupt=True)
    gate.set()

    assert done.wait(timeout=2.0)
    time.sleep(0.05)
    voice.stop()

    assert "stale_1" not in spoken
    assert "stale_2" not in spoken
    assert spoken == ["blocking", "obstacle_now"]


def test_is_speaking_flag():
    inside = threading.Event()
    release = threading.Event()

    def fake_speak(_text: str) -> None:
        inside.set()
        release.wait(timeout=2.0)

    voice = VoiceEngine(VoiceConfig(), speak_fn=fake_speak)
    voice.start()
    assert voice.is_speaking is False

    voice.speak("hello")
    assert inside.wait(timeout=2.0)
    assert voice.is_speaking is True

    release.set()
    time.sleep(0.05)
    voice.stop()
    assert voice.is_speaking is False


def test_multilingual_voice_resolution():
    assert resolve_voice_id("You can go ahead.", "en") == VOICE_MAP["en"]
    assert resolve_voice_id("आगे सीढ़ियाँ हैं", "en") == VOICE_MAP["hi"]
    assert resolve_voice_id("Saamne obstacle hai", "hinglish") == VOICE_MAP["hinglish"]

    voice = VoiceEngine(VoiceConfig(dry_run=True))
    voice.set_language("hi")
    assert voice.config.language == "hi"
    voice.set_language("hinglish")
    assert voice.config.language == "hinglish"
    voice.stop()
