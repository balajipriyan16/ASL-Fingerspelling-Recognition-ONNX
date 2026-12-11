"""MediaPipe Hand Landmarker (Tasks API) wrapper for single images, videos, and streams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEFAULT_HAND_LANDMARKER_PATH = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"


@dataclass(frozen=True)
class DetectedHand:
    """Single detected hand from MediaPipe Hand Landmarker."""

    landmarks: np.ndarray  # shape (21, 3), normalized image coordinates [x, y, z]
    handedness: str  # 'Left' or 'Right' as reported by MediaPipe
    handedness_score: float


class HandDetector:
    """Thread-safe lifecycle wrapper around MediaPipe HandLandmarker Tasks API."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_HAND_LANDMARKER_PATH,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.6,
        min_hand_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
        running_mode: str = "IMAGE",
    ) -> None:
        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(
                f"MediaPipe Hand Landmarker task file not found: {model_file}. "
                "Download hand_landmarker.task into models/."
            )

        mode_map = {
            "IMAGE": vision.RunningMode.IMAGE,
            "VIDEO": vision.RunningMode.VIDEO,
        }
        mode_key = running_mode.upper()
        if mode_key not in mode_map:
            raise ValueError(f"Unsupported running_mode={running_mode!r}; expected IMAGE or VIDEO.")

        self._running_mode = mode_key
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=mode_map[mode_key],
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._closed = False

    def detect_bgr(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> list[DetectedHand]:
        """Detect hands in an OpenCV BGR uint8 frame."""
        if self._closed:
            raise RuntimeError("HandDetector has been closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Empty frame passed to HandDetector.detect_bgr.")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._running_mode == "VIDEO":
            if timestamp_ms is None:
                raise ValueError("timestamp_ms is required when running_mode='VIDEO'.")
            result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms))
        else:
            result = self._landmarker.detect(mp_image)

        detections: list[DetectedHand] = []
        if not result.hand_landmarks:
            return detections

        for idx, lm_list in enumerate(result.hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
            label = "Right"
            score = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                label = str(cat.category_name or cat.display_name or "Right").capitalize()
                score = float(cat.score)
            detections.append(
                DetectedHand(
                    landmarks=coords,
                    handedness=label,
                    handedness_score=score,
                )
            )
        return detections

    def close(self) -> None:
        if not self._closed:
            self._landmarker.close()
            self._closed = True

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
