"""Asynchronous non-blocking background TTS worker preventing overlapping speech."""

from __future__ import annotations

import atexit
import queue
import threading
from dataclasses import dataclass

from app.services.logging_manager import get_logger
from app.speech.tts_engine import OfflineTTSEngine, VoiceInfo

logger = get_logger("speech_worker")


@dataclass(frozen=True)
class SpeechRequest:
    text: str
    voice_id: str = ""
    rate_wpm: int = 175
    volume: float = 1.0


@dataclass(frozen=True)
class SpeechStatus:
    is_speaking: bool
    available: bool
    last_spoken: str
    last_error: str | None


class SpeechWorker:
    """Single-worker async speech queue that drops stale overlapping requests."""

    def __init__(self, engine: OfflineTTSEngine | None = None) -> None:
        self._engine = engine or OfflineTTSEngine()
        self._queue: queue.Queue[SpeechRequest | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._is_speaking = False
        self._available = True
        self._last_spoken = ""
        self._last_error: str | None = None
        self._voices_cache: list[VoiceInfo] | None = None

        self._thread = threading.Thread(target=self._run, name="asl-speech-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        pythoncom = None
        try:
            import pythoncom as _pythoncom

            _pythoncom.CoInitialize()
            pythoncom = _pythoncom
        except Exception:
            pythoncom = None

        try:
            self._voices_cache = self._engine.list_voices()
            if self._engine.last_error:
                with self._lock:
                    self._available = False
                    self._last_error = self._engine.last_error

            while not self._stop_event.is_set():
                try:
                    req = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if req is None:
                    break

                with self._lock:
                    self._is_speaking = True
                ok, err = self._engine.speak_blocking(
                    req.text,
                    voice_id=req.voice_id,
                    rate_wpm=req.rate_wpm,
                    volume=req.volume,
                )
                with self._lock:
                    self._is_speaking = False
                    self._available = ok or (err is None)
                    self._last_error = err
                    if ok:
                        self._last_spoken = req.text
        finally:
            self._engine.close()
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def speak_async(
        self,
        text: str,
        voice_id: str = "",
        rate_wpm: int = 175,
        volume: float = 1.0,
    ) -> tuple[bool, str]:
        """Enqueue text asynchronously; ignores request if already speaking or text is empty."""
        clean = text.strip()
        if not clean:
            return False, "No text to speak."

        with self._lock:
            if self._is_speaking:
                return False, "Speech already in progress."

        req = SpeechRequest(text=clean, voice_id=voice_id, rate_wpm=rate_wpm, volume=volume)
        # Replace any unstarted stale request cleanly without blocking caller
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(req)
            return True, "Speaking..."
        except queue.Full:
            return False, "Speech queue busy."

    def list_voices(self) -> list[VoiceInfo]:
        if self._voices_cache is not None:
            return list(self._voices_cache)
        return []

    def status(self) -> SpeechStatus:
        with self._lock:
            return SpeechStatus(
                is_speaking=self._is_speaking,
                available=self._available,
                last_spoken=self._last_spoken,
                last_error=self._last_error,
            )

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)


_SPEECH_LOCK = threading.Lock()
_SPEECH_SINGLETON: SpeechWorker | None = None


def get_speech_worker() -> SpeechWorker:
    global _SPEECH_SINGLETON
    with _SPEECH_LOCK:
        if _SPEECH_SINGLETON is None:
            _SPEECH_SINGLETON = SpeechWorker()
            atexit.register(_SPEECH_SINGLETON.stop)
        return _SPEECH_SINGLETON
