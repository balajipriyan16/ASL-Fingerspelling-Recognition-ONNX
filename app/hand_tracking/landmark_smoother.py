"""Adaptive exponential moving average smoother for 21-point 3D hand landmarks."""

from __future__ import annotations

import numpy as np


class AdaptiveLandmarkSmoother:
    """Smooths MediaPipe landmark jitter when stationary while tracking fast motion cleanly."""

    def __init__(
        self,
        steady_alpha: float = 0.65,
        moving_alpha: float = 0.95,
        motion_cutoff: float = 0.025,
    ) -> None:
        self.steady_alpha = float(steady_alpha)
        self.moving_alpha = float(moving_alpha)
        self.motion_cutoff = float(motion_cutoff)
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def smooth(self, landmarks: np.ndarray) -> np.ndarray:
        curr = np.asarray(landmarks, dtype=np.float32)
        if self._prev is None or curr.shape != self._prev.shape:
            self._prev = curr.copy()
            return curr.copy()

        palm = max(float(np.linalg.norm(curr[9] - curr[0])), 1e-4)
        mean_disp = float(np.mean(np.linalg.norm(curr - self._prev, axis=1)) / palm)
        ratio = min(1.0, mean_disp / max(self.motion_cutoff, 1e-4))
        alpha = self.steady_alpha + ratio * (self.moving_alpha - self.steady_alpha)

        smoothed = (alpha * curr + (1.0 - alpha) * self._prev).astype(np.float32)
        self._prev = smoothed.copy()
        return smoothed
