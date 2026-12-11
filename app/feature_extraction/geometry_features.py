"""Geometric hand feature extraction from canonically normalized 3D landmarks."""

from __future__ import annotations

import numpy as np

from app.feature_extraction.landmark_normalizer import (
    INDEX_MCP_IDX,
    MIDDLE_MCP_IDX,
    PINKY_MCP_IDX,
    WRIST_IDX,
    validate_landmarks,
)

# Three consecutive landmark indices defining 15 joint angles across the 5 fingers.
JOINT_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    # Thumb
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    # Index
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    # Middle
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    # Ring
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    # Pinky
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
ADJACENT_TIP_PAIRS: tuple[tuple[int, int], ...] = ((4, 8), (8, 12), (12, 16), (16, 20))
THUMB_TO_TIP_PAIRS: tuple[tuple[int, int], ...] = ((4, 8), (4, 12), (4, 16), (4, 20))
EPSILON = 1e-6


def _safe_unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < EPSILON:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def compute_joint_angles(landmarks: np.ndarray) -> np.ndarray:
    """Compute 15 normalized finger joint angles in [0, 1] (angle / pi)."""
    angles = np.empty(len(JOINT_ANGLE_TRIPLETS), dtype=np.float32)
    for idx, (a, b, c) in enumerate(JOINT_ANGLE_TRIPLETS):
        v1 = landmarks[a] - landmarks[b]
        v2 = landmarks[c] - landmarks[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < EPSILON or n2 < EPSILON:
            angles[idx] = 0.0
            continue
        cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles[idx] = float(np.arccos(cos_theta) / np.pi)
    return angles


def compute_palm_geometry(landmarks: np.ndarray) -> np.ndarray:
    """Compute 9 palm orientation & span features: normal(3), forward(3), spans(3)."""
    wrist = landmarks[WRIST_IDX]
    index_mcp = landmarks[INDEX_MCP_IDX]
    middle_mcp = landmarks[MIDDLE_MCP_IDX]
    pinky_mcp = landmarks[PINKY_MCP_IDX]

    v_index = index_mcp - wrist
    v_pinky = pinky_mcp - wrist
    palm_normal = _safe_unit(np.cross(v_index, v_pinky))
    palm_forward = _safe_unit(middle_mcp - wrist)

    palm_width = float(np.linalg.norm(index_mcp - pinky_mcp))
    outer_tip_span = float(np.linalg.norm(landmarks[8] - landmarks[20]))
    thumb_pinky_mcp_dist = float(np.linalg.norm(landmarks[4] - pinky_mcp))

    return np.concatenate(
        [
            palm_normal,
            palm_forward,
            np.array([palm_width, outer_tip_span, thumb_pinky_mcp_dist], dtype=np.float32),
        ]
    ).astype(np.float32)


def extract_static_geometry_features(normalized_landmarks: np.ndarray) -> np.ndarray:
    """Extract deterministic 97-dim feature vector from normalized (21, 3) landmarks.

    Layout (97 floats):
      [0:60]  Non-wrist landmarks 1..20 flattened (x, y, z)
      [60:75] 15 joint angles normalized to [0, 1]
      [75:80] 5 fingertip-to-wrist distances (thumb..pinky)
      [80:84] 4 adjacent fingertip distances
      [84:88] 4 thumb-to-fingertip distances
      [88:97] 9 palm orientation & span features
    """
    lm = validate_landmarks(normalized_landmarks)

    coords = lm[1:].reshape(-1).astype(np.float32)  # 60
    angles = compute_joint_angles(lm)  # 15
    tip_wrist_dists = np.array(
        [float(np.linalg.norm(lm[tip] - lm[WRIST_IDX])) for tip in FINGERTIP_INDICES],
        dtype=np.float32,
    )  # 5
    adjacent_dists = np.array(
        [float(np.linalg.norm(lm[a] - lm[b])) for a, b in ADJACENT_TIP_PAIRS],
        dtype=np.float32,
    )  # 4
    thumb_tip_dists = np.array(
        [float(np.linalg.norm(lm[a] - lm[b])) for a, b in THUMB_TO_TIP_PAIRS],
        dtype=np.float32,
    )  # 4
    palm_geom = compute_palm_geometry(lm)  # 9

    return np.concatenate(
        [coords, angles, tip_wrist_dists, adjacent_dists, thumb_tip_dists, palm_geom]
    ).astype(np.float32)
