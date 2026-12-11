"""Landmark validation, canonical handedness mirroring, and wrist/scale normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST_IDX = 0
INDEX_MCP_IDX = 5
MIDDLE_MCP_IDX = 9
PINKY_MCP_IDX = 17
EXPECTED_NUM_LANDMARKS = 21
EXPECTED_DIMS = 3


class InvalidLandmarkError(ValueError):
    """Raised when hand landmarks are missing, malformed, non-finite, or degenerate."""


@dataclass(frozen=True)
class NormalizedHand:
    """Container for wrist-centered, palm-scaled, canonically oriented landmarks."""

    landmarks: np.ndarray  # shape (21, 3), float32, wrist at origin
    raw_wrist: np.ndarray  # shape (3,), float32, original frame coordinates
    palm_scale: float
    handedness: str
    was_mirrored: bool


def validate_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Validate shape (21, 3), finiteness, and non-zero spread."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape != (EXPECTED_NUM_LANDMARKS, EXPECTED_DIMS):
        raise InvalidLandmarkError(
            f"Expected landmarks shape {(EXPECTED_NUM_LANDMARKS, EXPECTED_DIMS)}, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise InvalidLandmarkError("Landmarks contain NaN or infinite values.")
    if np.allclose(arr, 0.0, atol=1e-7):
        raise InvalidLandmarkError("Landmarks are all zeros.")
    return arr


def normalize_handedness_label(handedness: str) -> str:
    """Normalize handedness string to 'Left' or 'Right'."""
    norm = handedness.strip().capitalize()
    if norm not in {"Left", "Right"}:
        raise ValueError(f"Handedness must be 'Left' or 'Right', got {handedness!r}.")
    return norm


def normalize_landmarks(
    landmarks: np.ndarray,
    handedness: str = "Right",
    mirror_left_to_right: bool = True,
    min_scale_epsilon: float = 1e-6,
) -> NormalizedHand:
    """Center landmarks at wrist, scale by wrist-to-middle-MCP distance, and mirror Left->Right."""
    arr = validate_landmarks(landmarks)
    hand_label = normalize_handedness_label(handedness)

    raw_wrist = arr[WRIST_IDX].copy()
    centered = arr - raw_wrist

    palm_scale = float(np.linalg.norm(centered[MIDDLE_MCP_IDX]))
    if not np.isfinite(palm_scale) or palm_scale < min_scale_epsilon:
        raise InvalidLandmarkError(
            f"Degenerate palm scale ({palm_scale}); wrist and middle MCP are too close."
        )

    scaled = centered / palm_scale

    was_mirrored = False
    if mirror_left_to_right and hand_label == "Left":
        scaled[:, 0] = -scaled[:, 0]
        was_mirrored = True

    return NormalizedHand(
        landmarks=scaled.astype(np.float32),
        raw_wrist=raw_wrist.astype(np.float32),
        palm_scale=palm_scale,
        handedness=hand_label,
        was_mirrored=was_mirrored,
    )
