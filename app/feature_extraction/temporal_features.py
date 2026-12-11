"""Temporal landmark sequence feature extraction for dynamic letters (J and Z)."""

from __future__ import annotations

import numpy as np

from app.feature_extraction.geometry_features import compute_joint_angles, compute_palm_geometry
from app.feature_extraction.landmark_normalizer import (
    InvalidLandmarkError,
    NormalizedHand,
    normalize_landmarks,
)

INDEX_TIP_IDX = 8
PINKY_TIP_IDX = 20


def resample_sequence(
    sequence: np.ndarray,
    target_length: int = 25,
    timestamps_ms: np.ndarray | None = None,
) -> np.ndarray:
    """Resample a (T, D) sequence to fixed (target_length, D) via linear interpolation."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise InvalidLandmarkError(
            f"Dynamic sequence requires shape (T>=2, D), got {arr.shape}."
        )
    if target_length < 2:
        raise ValueError(f"target_length must be >= 2, got {target_length}.")

    num_frames, feat_dim = arr.shape
    if num_frames == target_length and timestamps_ms is None:
        return arr.copy()

    if timestamps_ms is not None:
        ts = np.asarray(timestamps_ms, dtype=np.float64)
        if ts.shape != (num_frames,):
            raise ValueError(f"timestamps_ms shape {ts.shape} != ({num_frames},).")
        if np.any(np.diff(ts) < 0):
            raise ValueError("timestamps_ms must be monotonically non-decreasing.")
        if ts[-1] > ts[0]:
            src_t = (ts - ts[0]) / (ts[-1] - ts[0])
        else:
            src_t = np.linspace(0.0, 1.0, num_frames)
    else:
        src_t = np.linspace(0.0, 1.0, num_frames)

    dst_t = np.linspace(0.0, 1.0, target_length)
    out = np.empty((target_length, feat_dim), dtype=np.float32)
    for d in range(feat_dim):
        out[:, d] = np.interp(dst_t, src_t, arr[:, d]).astype(np.float32)
    return out


def extract_dynamic_sequence_features(
    landmarks_seq: np.ndarray,
    handedness: str = "Right",
    mirror_left_to_right: bool = True,
    target_length: int = 25,
    timestamps_ms: np.ndarray | None = None,
    min_scale_epsilon: float = 1e-6,
) -> np.ndarray:
    """Extract (target_length, 90) temporal feature sequence from raw (T, 21, 3) landmarks.

    Per-frame layout (90 floats):
      [0:60]  Canonically normalized non-wrist landmarks 1..20 flattened (x, y, z)
      [60:63] Palm-scale-normalized wrist displacement delta vs previous frame
      [63:66] Index fingertip (lm 8) normalized frame-to-frame delta
      [66:69] Pinky fingertip (lm 20) normalized frame-to-frame delta
      [69:84] 15 finger joint angles normalized to [0, 1]
      [84:90] Palm normal (3) + palm forward (3)
    """
    seq = np.asarray(landmarks_seq, dtype=np.float32)
    if seq.ndim != 3 or seq.shape[0] < 2 or seq.shape[1:] != (21, 3):
        raise InvalidLandmarkError(
            f"Expected landmarks_seq shape (T>=2, 21, 3), got {seq.shape}."
        )

    normalized_hands: list[NormalizedHand] = [
        normalize_landmarks(
            seq[i],
            handedness=handedness,
            mirror_left_to_right=mirror_left_to_right,
            min_scale_epsilon=min_scale_epsilon,
        )
        for i in range(seq.shape[0])
    ]

    mean_scale = float(np.mean([h.palm_scale for h in normalized_hands]))
    frame_features = np.empty((len(normalized_hands), 90), dtype=np.float32)

    for idx, hand in enumerate(normalized_hands):
        lm = hand.landmarks
        coords = lm[1:].reshape(-1)  # 60
        angles = compute_joint_angles(lm)  # 15
        palm_vecs = compute_palm_geometry(lm)[:6]  # 6 (normal + forward)

        if idx == 0:
            wrist_delta = np.zeros(3, dtype=np.float32)
            index_delta = np.zeros(3, dtype=np.float32)
            pinky_delta = np.zeros(3, dtype=np.float32)
        else:
            prev_hand = normalized_hands[idx - 1]
            wrist_delta = (hand.raw_wrist - prev_hand.raw_wrist) / max(mean_scale, min_scale_epsilon)
            if hand.was_mirrored:
                wrist_delta[0] = -wrist_delta[0]
            index_delta = lm[INDEX_TIP_IDX] - prev_hand.landmarks[INDEX_TIP_IDX]
            pinky_delta = lm[PINKY_TIP_IDX] - prev_hand.landmarks[PINKY_TIP_IDX]

        frame_features[idx] = np.concatenate(
            [coords, wrist_delta, index_delta, pinky_delta, angles, palm_vecs]
        ).astype(np.float32)

    return resample_sequence(frame_features, target_length=target_length, timestamps_ms=timestamps_ms)
