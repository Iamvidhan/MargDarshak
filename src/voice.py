"""
MargDarshak — Stage 3: Multilingual Voice Output Module
=======================================================

Non-blocking, priority-queued Text-to-Speech supporting:
  • English  ("en")       — Indian English neural voice (en-IN-NeerjaNeural)
  • Hindi    ("hi")       — Hindi neural voice (hi-IN-SwaraNeural)
  • Hinglish ("hinglish") — Hindi/Indian-English hybrid pronunciation

Architecture
------------
  1. Primary : `edge-tts` neural voices + `pygame.mixer` playback + disk MP3
               cache (`.tts_cache/`) so repeated alerts play instantaneously.
  2. Fallback: Offline Windows SAPI5 (`SAPI.SpVoice`) if offline & uncached.
  3. Queue   : Background thread with `PriorityQueue` (`URGENT`, `HIGH`, `NORMAL`)
               and clean `interrupt=True` support.

Usage
-----
    python -m src.voice
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Callable


class VoicePriority(IntEnum):
    """Lower integer = higher priority."""

    URGENT = 0
    HIGH = 1
    NORMAL = 2


# Neural voices tuned for India
VOICE_MAP: dict[str, str] = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "hinglish": "hi-IN-SwaraNeural",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def resolve_voice_id(text: str, language: str = "en") -> str:
    """Pick the best neural voice based on text script and target language."""
    if _DEVANAGARI_RE.search(text):
        return VOICE_MAP["hi"]
    return VOICE_MAP.get(language.lower(), VOICE_MAP["en"])


@dataclass
class VoiceConfig:
    """Tuneable multilingual TTS settings."""

    language: str = "en"              # "en" | "hi" | "hinglish"
    rate: str = "+10%"                # Edge-TTS rate adjustment (e.g. "+10%", "-5%")
    offline_rate: int = 1             # SAPI5 rate (-10 to +10)
    volume: float = 1.0               # 0.0 to 1.0
    max_queue_size: int = 5
    cache_dir: str = ".tts_cache"
    dry_run: bool = False             # Print instead of audio output (for tests)
    prefer_offline: bool = False      # Force SAPI5 offline fallback


class VoiceEngine:
    """Thread-safe, priority-queued multilingual TTS speaker."""

    def __init__(
        self,
        config: VoiceConfig | None = None,
        speak_fn: Callable[[str], None] | None = None,
    ):
        self.config = config or VoiceConfig()
        self._custom_speak_fn = speak_fn
        self._queue: queue.PriorityQueue[tuple[int, int, str, str]] = (
            queue.PriorityQueue()
        )
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._interrupt_event = threading.Event()
        self._speaking_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._mixer_ready = False

        os.makedirs(self.config.cache_dir, exist_ok=True)

    # ----- lifecycle ------------------------------------------------------
    def start(self) -> None:
        """Start the background TTS worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._interrupt_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="MargDarshak-TTS",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the worker thread cleanly."""
        self._stop_event.set()
        self._interrupt_event.set()
        self._clear_queue()
        self._stop_audio_playback()
        self._queue.put((VoicePriority.URGENT, next(self._seq), "", self.config.language))
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    @property
    def is_speaking(self) -> bool:
        """True while an utterance is actively being spoken."""
        return self._speaking_event.is_set()

    def set_language(self, language: str) -> None:
        """Switch active language ('en', 'hi', 'hinglish')."""
        lang = language.lower()
        if lang not in VOICE_MAP:
            raise ValueError(f"Unsupported language '{language}'. Choose from: {list(VOICE_MAP)}")
        self.config.language = lang

    # ----- public API -----------------------------------------------------
    def speak(
        self,
        text: str,
        priority: VoicePriority | int = VoicePriority.NORMAL,
        interrupt: bool = False,
        language: str | None = None,
    ) -> None:
        """
        Queue `text` to be spoken asynchronously.

        Parameters
        ----------
        text : str
            Short phrase to speak.
        priority : VoicePriority | int
            URGENT (0), HIGH (1), or NORMAL (2).
        interrupt : bool
            If True, clear pending items and stop current playback immediately.
        language : str | None
            Override config language ('en', 'hi', 'hinglish') for this phrase.
        """
        clean = text.strip()
        if not clean:
            return

        if self._thread is None or not self._thread.is_alive():
            self.start()

        if interrupt:
            self._clear_queue()
            self._interrupt_event.set()
            self._stop_audio_playback()

        if self._queue.qsize() >= self.config.max_queue_size:
            self._drop_lowest_priority()

        lang = (language or self.config.language).lower()
        self._queue.put((int(priority), next(self._seq), clean, lang))

    # ----- queue helpers --------------------------------------------------
    def _clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def _drop_lowest_priority(self) -> None:
        items: list[tuple[int, int, str, str]] = []
        while True:
            try:
                items.append(self._queue.get_nowait())
                self._queue.task_done()
            except queue.Empty:
                break
        items.sort(key=lambda item: (item[0], item[1]))
        keep = max(0, self.config.max_queue_size - 1)
        for item in items[:keep]:
            self._queue.put(item)

    # ----- audio backends -------------------------------------------------
    def _ensure_mixer(self) -> bool:
        if self._mixer_ready:
            return True
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.set_volume(self.config.volume)
            self._mixer_ready = True
            return True
        except Exception as exc:
            print(f"[Voice] pygame mixer init failed: {exc}")
            return False

    def _stop_audio_playback(self) -> None:
        if self._mixer_ready:
            try:
                import pygame

                if pygame.mixer.get_init():
                    pygame.mixer.music.stop()
                    pygame.mixer.music.unload()
            except Exception:
                pass

    def _cache_path(self, text: str, voice_id: str) -> Path:
        key = hashlib.sha1(f"{voice_id}|{self.config.rate}|{text}".encode("utf-8")).hexdigest()[:16]
        return Path(self.config.cache_dir) / f"{key}.mp3"

    def _synthesize_edge_tts(self, text: str, voice_id: str) -> Path | None:
        out_path = self._cache_path(text, voice_id)
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path

        try:
            import edge_tts

            async def _save() -> None:
                comm = edge_tts.Communicate(text, voice_id, rate=self.config.rate)
                await comm.save(str(out_path))

            asyncio.run(_save())
            return out_path if out_path.exists() else None
        except Exception:
            return None

    def _play_mp3(self, mp3_path: Path) -> bool:
        if not self._ensure_mixer():
            return False
        import pygame

        self._interrupt_event.clear()
        pygame.mixer.music.load(str(mp3_path))
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if self._stop_event.is_set() or self._interrupt_event.is_set():
                pygame.mixer.music.stop()
                break
            time.sleep(0.02)
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass
        return True

    def _speak_sapi5_offline(self, text: str) -> None:
        """Reliable offline Windows SAPI5 fallback via win32com SpVoice."""
        try:
            import pythoncom  # type: ignore[import-untyped]
            import win32com.client  # type: ignore[import-untyped]

            pythoncom.CoInitialize()
            try:
                speaker = win32com.client.Dispatch("SAPI.SpVoice")
                speaker.Rate = self.config.offline_rate
                speaker.Volume = int(self.config.volume * 100)
                # SVSFlagsAsync = 1
                self._interrupt_event.clear()
                speaker.Speak(text, 1)
                while not speaker.WaitUntilDone(40):
                    if self._stop_event.is_set() or self._interrupt_event.is_set():
                        # SVSFPurgeBeforeSpeak = 2
                        speaker.Speak("", 2)
                        break
            finally:
                pythoncom.CoUninitialize()
        except Exception as exc:
            print(f"[Voice] Offline TTS fallback error: {exc}")

    def _deliver_speech(self, text: str, language: str) -> None:
        if self._custom_speak_fn is not None:
            self._custom_speak_fn(text)
            return
        if self.config.dry_run:
            print(f"[Voice dry-run ({language})] {text}")
            return

        if not self.config.prefer_offline:
            voice_id = resolve_voice_id(text, language)
            mp3_path = self._synthesize_edge_tts(text, voice_id)
            if mp3_path is not None and self._play_mp3(mp3_path):
                return

        self._speak_sapi5_offline(text)

    # ----- worker loop ----------------------------------------------------
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                _prio, _seq, text, lang = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._stop_event.is_set() or not text:
                self._queue.task_done()
                continue

            self._speaking_event.set()
            try:
                self._deliver_speech(text, lang)
            except Exception as exc:
                print(f"[Voice] TTS error: {exc}")
            finally:
                self._speaking_event.clear()
                self._queue.task_done()


# ---------------------------------------------------------------------------
# Standalone Multilingual Demo
# ---------------------------------------------------------------------------
def run_voice_demo() -> None:
    """Speak English, Hindi, and Hinglish test phrases sequentially."""
    voice = VoiceEngine(VoiceConfig())
    voice.start()

    print("[MargDarshak Voice — Stage 3 (EN / HI / Hinglish)]")
    phrases = [
        ("en", "MargDarshak voice system ready.", VoicePriority.NORMAL),
        ("en", "You can go ahead.", VoicePriority.NORMAL),
        ("hi", "आगे सीढ़ियाँ हैं, ध्यान से चलिए।", VoicePriority.HIGH),
        ("hinglish", "Rukiye, saamne obstacle hai.", VoicePriority.URGENT),
    ]

    for lang, text, prio in phrases:
        print(f"  [{lang}] {text}")
        voice.speak(text, priority=prio, language=lang)
        # Wait until queue drains & speaking finishes before next demo line
        while voice.is_speaking or not voice._queue.empty():
            time.sleep(0.05)
        time.sleep(0.25)

    voice.stop()
    print("[Voice] Demo complete.")


if __name__ == "__main__":
    run_voice_demo()
