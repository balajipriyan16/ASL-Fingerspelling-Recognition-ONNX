"""OpenCV hand landmark drawing utilities for preview frames."""

from __future__ import annotations

import cv2
import numpy as np

from app.hand_tracking.hand_detector import DetectedHand
from app.hand_tracking.handedness import HandednessConfig, resolve_physical_handedness

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_hands_overlay(
    frame_bgr: np.ndarray,
    detections: list[DetectedHand],
    selected_hand: DetectedHand | None,
    handedness_cfg: HandednessConfig,
    *,
    selected_index: int | None = None,
    copy: bool = True,
    fast_mode: bool = False,
) -> np.ndarray:
    """Draw 21-landmark skeletons highlighting the selected signing hand vs ignored hand."""
    canvas = frame_bgr.copy() if copy else frame_bgr
    h, w = canvas.shape[:2]
    line_type = cv2.LINE_8 if fast_mode else cv2.LINE_AA

    # If selected_index is unknown, match selected_hand cleanly even when landmarks were smoothed
    matched_idx = selected_index
    if matched_idx is None and selected_hand is not None and detections:
        same_side = [
            (i, float(np.linalg.norm(det.landmarks[0] - selected_hand.landmarks[0])))
            for i, det in enumerate(detections)
            if det.handedness.strip().capitalize() == selected_hand.handedness.strip().capitalize()
        ]
        if same_side:
            best_i, best_d = min(same_side, key=lambda pair: pair[1])
            if best_d < 0.15:
                matched_idx = best_i
        else:
            best_i, best_d = min(
                ((i, float(np.linalg.norm(det.landmarks[0] - selected_hand.landmarks[0]))) for i, det in enumerate(detections)),
                key=lambda pair: pair[1],
            )
            if best_d < 0.08:
                matched_idx = best_i

    for idx, det in enumerate(detections):
        is_selected = (matched_idx is not None and idx == matched_idx) or (
            selected_hand is not None and np.allclose(det.landmarks, selected_hand.landmarks, atol=1e-3)
        )
        draw_landmarks = selected_hand.landmarks if (is_selected and selected_hand is not None) else det.landmarks
        phys_label = resolve_physical_handedness(det.handedness, handedness_cfg)
        color_line = (46, 204, 113) if is_selected else (149, 165, 166)
        color_pt = (39, 174, 96) if is_selected else (127, 140, 141)

        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in draw_landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], color_line, 2 if is_selected else 1, line_type)
        for px, py in pts:
            cv2.circle(canvas, (px, py), 4 if is_selected else 2, color_pt, -1, line_type)

        wx, wy = pts[0]
        tag = f"{phys_label} ({'SIGNING' if is_selected else 'ignored'})"
        cv2.putText(
            canvas,
            tag,
            (max(8, wx - 30), max(24, wy - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color_line,
            2,
            line_type,
        )
    return canvas
