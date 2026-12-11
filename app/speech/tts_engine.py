"""Offline Windows SAPI5 TTS engine wrapper with direct COM SAPI + pyttsx3 fallback."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from app.services.logging_manager import get_logger

logger = get_logger("tts_engine")


@dataclass(frozen=True)
class VoiceInfo:
    """Available system TTS voice."""

    voice_id: str
    name: str
    languages: tuple[str, ...]


class OfflineTTSEngine:
    """Wraps native Windows SAPI5 COM (`SAPI.SpVoice`) with pyttsx3 fallback."""

    def __init__(self) -> None:
        self._sapi = None
        self._pyttsx_engine = None
        self._last_error: str | None = None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _ensure_init(self) -> bool:
        if self._sapi is not None or self._pyttsx_engine is not None:
            return True

        if sys.platform == "win32":
            try:
                import win32com.client

                self._sapi = win32com.client.Dispatch("SAPI.SpVoice")
                try:
                    # Silent async warmup prevents Windows audio endpoint first-word clipping
                    self._sapi.Speak("", 1)
                except Exception:
                    pass
                self._last_error = None
                return True
            except Exception as exc:
                logger.warning("Direct SAPI.SpVoice init failed (%s); trying pyttsx3 fallback.", exc)

        try:
            import pyttsx3

            self._pyttsx_engine = pyttsx3.init()
            self._last_error = None
            return True
        except Exception as exc:
            self._last_error = f"Offline TTS unavailable: {exc}"
            logger.warning(self._last_error)
            return False

    def list_voices(self) -> list[VoiceInfo]:
        """Return locally installed TTS voices (empty list if unavailable)."""
        if not self._ensure_init():
            return []

        if self._sapi is not None:
            try:
                voices = self._sapi.GetVoices()
                result: list[VoiceInfo] = []
                for i in range(voices.Count):
                    v = voices.Item(i)
                    result.append(
                        VoiceInfo(
                            voice_id=str(v.Id),
                            name=str(v.GetDescription()),
                            languages=(),
                        )
                    )
                return result
            except Exception as exc:
                self._last_error = f"Failed to list SAPI voices: {exc}"
                logger.warning(self._last_error)
                return []

        try:
            voices = self._pyttsx_engine.getProperty("voices") or []
            return [
                VoiceInfo(
                    voice_id=str(getattr(v, "id", "")),
                    name=str(getattr(v, "name", "Default Voice")),
                    languages=tuple(str(x) for x in (getattr(v, "languages", None) or [])),
                )
                for v in voices
            ]
        except Exception as exc:
            self._last_error = f"Failed to enumerate TTS voices: {exc}"
            logger.warning(self._last_error)
            return []

    def speak_blocking(
        self,
        text: str,
        voice_id: str = "",
        rate_wpm: int = 175,
        volume: float = 1.0,
    ) -> tuple[bool, str | None]:
        """Speak text on the worker thread; returns (success, error_message)."""
        clean = text.strip()
        if not clean:
            return True, None
        if not self._ensure_init():
            return False, self._last_error

        if self._sapi is not None:
            try:
                if voice_id:
                    voices = self._sapi.GetVoices()
                    for i in range(voices.Count):
                        v = voices.Item(i)
                        if str(v.Id) == voice_id:
                            self._sapi.Voice = v
                            break
                # Map ~90..300 WPM to SAPI Rate (-6 .. +6, 0 ~ 175 WPM)
                sapi_rate = int(max(-10, min(10, round((int(rate_wpm) - 175) / 20.0))))
                self._sapi.Rate = sapi_rate
                self._sapi.Volume = int(max(0, min(100, round(float(volume) * 100))))
                # Flag 0 = synchronous on this dedicated background worker thread
                self._sapi.Speak(clean, 0)
                self._last_error = None
                return True, None
            except Exception as exc:
                self._last_error = f"SAPI5 playback error: {exc}"
                logger.error(self._last_error)
                self._sapi = None
                return False, self._last_error

        try:
            if voice_id:
                self._pyttsx_engine.setProperty("voice", voice_id)
            self._pyttsx_engine.setProperty("rate", int(rate_wpm))
            self._pyttsx_engine.setProperty("volume", float(max(0.0, min(1.0, volume))))
            self._pyttsx_engine.say(clean)
            self._pyttsx_engine.runAndWait()
            self._last_error = None
            return True, None
        except Exception as exc:
            self._last_error = f"TTS playback error: {exc}"
            logger.error(self._last_error)
            self._pyttsx_engine = None
            return False, self._last_error

    def close(self) -> None:
        self._sapi = None
        if self._pyttsx_engine is not None:
            try:
                self._pyttsx_engine.stop()
            except Exception:
                pass
            self._pyttsx_engine = None
