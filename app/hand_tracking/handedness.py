"""Handedness resolution and webcam mirroring calibration utilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HandednessConfig:
    """Configuration controlling how MediaPipe handedness maps to physical signing hand."""

    signing_hand: str = "Right"  # Physical 'Left' or 'Right'
    mirror_preview: bool = True
    invert_mediapipe_handedness_for_mirrored: bool = False


def resolve_physical_handedness(mp_label: str, cfg: HandednessConfig) -> str:
    """Convert MediaPipe's reported handedness into physical 'Left' or 'Right'.

    MediaPipe Hand Landmarker assumes a selfie-mirrored image by default. When
    we apply `cv2.flip(frame, 1)` (`mirror_preview=True`), MediaPipe flips its
    reported Left/Right label relative to the user's physical hand. Therefore:
      - Unmirrored raw frame: MediaPipe 'Right' == physical 'Right'
      - Mirrored frame (`cv2.flip(frame, 1)`): MediaPipe 'Left' == physical 'Right'
    `invert_mediapipe_handedness_for_mirrored` acts as a manual calibration toggle
    for drivers/cameras that behave oppositely.
    """
    norm = mp_label.strip().capitalize()
    if norm not in {"Left", "Right"}:
        raise ValueError(f"Invalid MediaPipe handedness label: {mp_label!r}")

    should_invert = bool(cfg.mirror_preview) ^ bool(cfg.invert_mediapipe_handedness_for_mirrored)
    if not should_invert:
        return norm
    return "Left" if norm == "Right" else "Right"
