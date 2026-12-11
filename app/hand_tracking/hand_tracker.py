"""Temporal signing-hand tracker with non-signing isolation and hand-loss grace period."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.hand_tracking.hand_detector import DetectedHand
from app.hand_tracking.handedness import HandednessConfig, resolve_physical_handedness
from app.hand_tracking.landmark_smoother import AdaptiveLandmarkSmoother


@dataclass
class TrackedHandState:
    """Output of temporal hand association for a single frame."""

    status: str  # 'TRACKING', 'GRACE_LOST', 'PROLONGED_LOSS', 'WRONG_HAND_ONLY', 'NO_HAND'
    selected_hand: DetectedHand | None
    selected_physical_handedness: str | None
    num_hands_detected: int
    grace_remaining_ms: float
    selected_index: int | None = None


class SigningHandTracker:
    """Tracks the configured signing hand across consecutive frames without letting the other hand leak."""

    def __init__(
        self,
        handedness_cfg: HandednessConfig | None = None,
        hand_loss_grace_ms: float = 500.0,
        smooth_landmarks: bool = True,
    ) -> None:
        self.cfg = handedness_cfg or HandednessConfig()
        self.hand_loss_grace_ms = float(hand_loss_grace_ms)
        self._smoother = AdaptiveLandmarkSmoother() if smooth_landmarks else None
        self._last_wrist: np.ndarray | None = None
        self._last_seen_ms: float | None = None
        self._was_tracking: bool = False

    def reset(self) -> None:
        self._last_wrist = None
        self._last_seen_ms = None
        self._was_tracking = False
        if self._smoother is not None:
            self._smoother.reset()

    def update(self, detections: list[DetectedHand], timestamp_ms: float) -> TrackedHandState:
        target_side = self.cfg.signing_hand.strip().capitalize()
        resolved: list[tuple[int, DetectedHand, str]] = [
            (idx, det, resolve_physical_handedness(det.handedness, self.cfg))
            for idx, det in enumerate(detections)
        ]

        if target_side == "Auto":
            matching = resolved
        else:
            matching = [item for item in resolved if item[2] == target_side]

        if matching:
            sel_idx, chosen, chosen_phys = self._associate_candidate(matching)
            if self._smoother is not None:
                chosen = DetectedHand(
                    landmarks=self._smoother.smooth(chosen.landmarks),
                    handedness=chosen.handedness,
                    handedness_score=chosen.handedness_score,
                )
            self._last_wrist = chosen.landmarks[0].copy()
            self._last_seen_ms = float(timestamp_ms)
            self._was_tracking = True
            return TrackedHandState(
                status="TRACKING",
                selected_hand=chosen,
                selected_physical_handedness=chosen_phys,
                num_hands_detected=len(detections),
                grace_remaining_ms=self.hand_loss_grace_ms,
                selected_index=sel_idx,
            )

        # Selected hand not currently found among detections
        if self._was_tracking and self._last_seen_ms is not None:
            elapsed = max(0.0, float(timestamp_ms) - self._last_seen_ms)
            if elapsed <= self.hand_loss_grace_ms:
                return TrackedHandState(
                    status="GRACE_LOST",
                    selected_hand=None,
                    selected_physical_handedness=None,
                    num_hands_detected=len(detections),
                    grace_remaining_ms=self.hand_loss_grace_ms - elapsed,
                )
            self.reset()
            return TrackedHandState(
                status="PROLONGED_LOSS",
                selected_hand=None,
                selected_physical_handedness=None,
                num_hands_detected=len(detections),
                grace_remaining_ms=0.0,
            )

        status = "WRONG_HAND_ONLY" if detections else "NO_HAND"
        return TrackedHandState(
            status=status,
            selected_hand=None,
            selected_physical_handedness=None,
            num_hands_detected=len(detections),
            grace_remaining_ms=0.0,
        )

    def _associate_candidate(
        self, candidates: list[tuple[int, DetectedHand, str]]
    ) -> tuple[int, DetectedHand, str]:
        if len(candidates) == 1 or self._last_wrist is None:
            return max(candidates, key=lambda item: item[1].handedness_score)
        return min(
            candidates,
            key=lambda item: float(np.linalg.norm(item[1].landmarks[0] - self._last_wrist)),
        )
