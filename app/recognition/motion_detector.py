"""Rolling motion detector & temporal gate for dynamic J and Z sequences."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MotionStatus:
    """Summary of recent hand trajectory motion."""

    buffer_len: int
    mean_step_motion: float
    total_path_length: float
    net_displacement: float
    is_moving: bool
    has_completed_stroke: bool


class MotionDetector:
    """Monitors normalized wrist & fingertip motion to gate dynamic GRU evaluation.

    Uses palm-normalized step displacements so tiny hand tremor does NOT freeze
    static recognition or falsely trigger J/Z, while deliberate J-hook and Z-zigzag
    strokes reliably open the dynamic gate.
    """

    def __init__(
        self,
        window_size: int = 25,
        motion_threshold: float = 0.075,
        min_frames_for_dynamic: int = 12,
        min_path_multiplier: float = 9.5,
        min_net_displacement: float = 0.35,
    ) -> None:
        self.window_size = int(window_size)
        self.motion_threshold = float(motion_threshold)
        self.min_frames_for_dynamic = int(min_frames_for_dynamic)
        self.min_path_multiplier = float(min_path_multiplier)
        self.min_net_displacement = float(min_net_displacement)

        self._landmarks: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._timestamps_ms: deque[float] = deque(maxlen=self.window_size)
        self._handedness: deque[str] = deque(maxlen=self.window_size)
        self._step_motions: deque[float] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._landmarks.clear()
        self._timestamps_ms.clear()
        self._handedness.clear()
        self._step_motions.clear()

    def push(self, landmarks: np.ndarray, handedness: str, timestamp_ms: float) -> MotionStatus:
        """Append a valid (21, 3) landmark frame and evaluate motion state."""
        lm = np.asarray(landmarks, dtype=np.float32)
        if self._landmarks:
            prev = self._landmarks[-1]
            palm = max(float(np.linalg.norm(lm[9] - lm[0])), 1e-4)
            step = float(
                (
                    np.linalg.norm(lm[0] - prev[0])
                    + np.linalg.norm(lm[8] - prev[8])
                    + np.linalg.norm(lm[20] - prev[20])
                )
                / (3.0 * palm)
            )
            self._step_motions.append(step)
        else:
            self._step_motions.append(0.0)

        self._landmarks.append(lm.copy())
        self._timestamps_ms.append(float(timestamp_ms))
        self._handedness.append(handedness)
        return self.status()

    def status(self) -> MotionStatus:
        n = len(self._landmarks)
        if n < 2:
            return MotionStatus(
                buffer_len=n,
                mean_step_motion=0.0,
                total_path_length=0.0,
                net_displacement=0.0,
                is_moving=False,
                has_completed_stroke=False,
            )

        steps = list(self._step_motions)[1:]
        recent_steps = steps[-min(5, len(steps)) :]
        mean_recent = float(np.mean(recent_steps))
        total_path = float(np.sum(steps))

        first = self._landmarks[0]
        last = self._landmarks[-1]
        palm = max(float(np.linalg.norm(last[9] - last[0])), 1e-4)
        net_disp = float(
            max(
                np.linalg.norm(last[8] - first[8]),
                np.linalg.norm(last[20] - first[20]),
                np.linalg.norm(last[0] - first[0]),
            )
            / palm
        )

        # Sustained deliberate motion vs micro-tremor
        is_moving = mean_recent >= self.motion_threshold
        has_completed_stroke = (
            n >= self.min_frames_for_dynamic
            and total_path >= (self.motion_threshold * self.min_path_multiplier)
            and net_disp >= self.min_net_displacement
        )
        return MotionStatus(
            buffer_len=n,
            mean_step_motion=mean_recent,
            total_path_length=total_path,
            net_displacement=net_disp,
            is_moving=is_moving,
            has_completed_stroke=has_completed_stroke,
        )

    def get_sequence(self) -> tuple[np.ndarray, np.ndarray, str]:
        """Return (T, 21, 3), (T,), and dominant handedness for dynamic feature extraction."""
        if len(self._landmarks) < 2:
            raise ValueError("Not enough buffered frames to build dynamic sequence.")
        seq = np.stack(list(self._landmarks), axis=0)
        ts = np.array(list(self._timestamps_ms), dtype=np.float64)
        left_count = sum(1 for h in self._handedness if h == "Left")
        dom_hand = "Left" if left_count > len(self._handedness) / 2 else "Right"
        return seq, ts, dom_hand
