"""Bounded latest-frame thread-safe slot preventing stale frame queuing."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from app.hand_tracking.hand_detector import DetectedHand
from app.recognition.commitment_state_machine import CommitmentState


@dataclass(frozen=True)
class RecognitionSnapshot:
    """Latest published frame + recognition state consumed by UIs."""

    frame_rgb: np.ndarray | None
    preview_jpeg: bytes | None  # Lightweight pre-encoded JPEG for low-overhead Streamlit streaming
    raw_landmarks: np.ndarray | None  # Selected hand (21, 3) for dataset collection
    raw_handedness: str | None
    num_hands_detected: int
    tracking_status: str
    candidate_label: str | None
    confidence: float
    prediction_source: str
    commitment_state: str
    dwell_progress: float
    status_message: str
    fps: float
    landmark_ms: float
    feature_ms: float
    inference_ms: float
    e2e_ms: float
    timestamp_ms: float
    worker_status: str  # 'STOPPED', 'STARTING', 'RUNNING', 'RECONNECTING', 'ERROR'
    worker_error: str | None


def empty_snapshot(worker_status: str = "STOPPED", worker_error: str | None = None) -> RecognitionSnapshot:
    return RecognitionSnapshot(
        frame_rgb=None,
        preview_jpeg=None,
        raw_landmarks=None,
        raw_handedness=None,
        num_hands_detected=0,
        tracking_status="NO_HAND",
        candidate_label=None,
        confidence=0.0,
        prediction_source="uncertain",
        commitment_state=CommitmentState.WAITING.value,
        dwell_progress=0.0,
        status_message="Camera inactive." if worker_status == "STOPPED" else "Initializing camera...",
        fps=0.0,
        landmark_ms=0.0,
        feature_ms=0.0,
        inference_ms=0.0,
        e2e_ms=0.0,
        timestamp_ms=0.0,
        worker_status=worker_status,
        worker_error=worker_error,
    )


class LatestFrameBuffer:
    """Single-slot thread-safe container holding only the newest processed snapshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: RecognitionSnapshot = empty_snapshot()
        self._detections: list[DetectedHand] = []

    def publish(self, snapshot: RecognitionSnapshot, detections: list[DetectedHand] | None = None) -> None:
        with self._lock:
            self._snapshot = snapshot
            self._detections = list(detections) if detections else []

    def get_latest(self) -> RecognitionSnapshot:
        with self._lock:
            return self._snapshot

    def clear(self, worker_status: str = "STOPPED", worker_error: str | None = None) -> None:
        with self._lock:
            self._snapshot = empty_snapshot(worker_status=worker_status, worker_error=worker_error)
            self._detections = []
