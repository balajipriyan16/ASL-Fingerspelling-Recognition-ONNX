"""Unit tests for landmark normalization, geometric features, temporal features, and FeaturePipeline."""

from __future__ import annotations

import numpy as np
import pytest

from app.feature_extraction.feature_pipeline import (
    DYNAMIC_FEATURE_DIM,
    STATIC_FEATURE_DIM,
    FeaturePipeline,
)
from app.feature_extraction.landmark_normalizer import (
    InvalidLandmarkError,
    normalize_landmarks,
)
from app.feature_extraction.temporal_features import resample_sequence


def _make_sample_hand(scale: float = 0.2, offset: tuple[float, float, float] = (0.5, 0.5, 0.0)) -> np.ndarray:
    """Create a realistic non-degenerate synthetic 21-landmark right hand."""
    rng = np.random.default_rng(42)
    pts = np.zeros((21, 3), dtype=np.float32)
    # Wrist at origin before offset
    pts[0] = [0.0, 0.0, 0.0]
    # Metacarpal row
    pts[1] = [-0.25, -0.15, -0.02]
    pts[5] = [-0.20, -0.80, 0.0]
    pts[9] = [0.00, -1.00, 0.0]
    pts[13] = [0.20, -0.95, 0.0]
    pts[17] = [0.38, -0.80, 0.0]
    # Extend joints upward with slight deterministic spread
    for base, start in [(1, 2), (5, 6), (9, 10), (13, 14), (17, 18)]:
        for k in range(3):
            pts[start + k] = pts[base] + np.array([0.02 * k, -0.35 * (k + 1), -0.01 * k], dtype=np.float32)
    pts += rng.normal(0.0, 0.005, size=pts.shape).astype(np.float32)
    pts[0] = [0.0, 0.0, 0.0]
    return pts * scale + np.array(offset, dtype=np.float32)


def test_static_feature_dimensions_and_finiteness() -> None:
    pipeline = FeaturePipeline()
    hand = _make_sample_hand()
    feat = pipeline.extract_static(hand, handedness="Right")

    assert feat.shape == (STATIC_FEATURE_DIM,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))


def test_translation_and_scale_invariance() -> None:
    pipeline = FeaturePipeline()
    hand_small_near = _make_sample_hand(scale=0.12, offset=(0.2, 0.3, 0.1))
    hand_large_far = _make_sample_hand(scale=0.48, offset=(0.8, 0.7, -0.3))

    f1 = pipeline.extract_static(hand_small_near, handedness="Right")
    f2 = pipeline.extract_static(hand_large_far, handedness="Right")
    np.testing.assert_allclose(f1, f2, atol=1e-5)


def test_left_right_canonical_mirroring_symmetry() -> None:
    pipeline = FeaturePipeline()
    right_hand = _make_sample_hand(scale=0.25, offset=(0.5, 0.6, 0.0))
    # Mirror X around x=0.5 to create equivalent left hand
    left_hand = right_hand.copy()
    left_hand[:, 0] = 1.0 - left_hand[:, 0]

    f_right = pipeline.extract_static(right_hand, handedness="Right")
    f_left = pipeline.extract_static(left_hand, handedness="Left")

    # Coordinate landmarks and distances/angles match after canonical X mirroring.
    np.testing.assert_allclose(f_right[:88], f_left[:88], atol=1e-5)
    # Palm span metrics [94:97] also match.
    np.testing.assert_allclose(f_right[94:97], f_left[94:97], atol=1e-5)


def test_invalid_landmarks_raise_error() -> None:
    with pytest.raises(InvalidLandmarkError):
        normalize_landmarks(np.zeros((21, 3), dtype=np.float32))

    bad_shape = np.ones((20, 3), dtype=np.float32)
    with pytest.raises(InvalidLandmarkError):
        normalize_landmarks(bad_shape)

    nan_hand = _make_sample_hand()
    nan_hand[5, 1] = np.nan
    with pytest.raises(InvalidLandmarkError):
        normalize_landmarks(nan_hand)

    collapsed = np.ones((21, 3), dtype=np.float32) * 0.5
    with pytest.raises(InvalidLandmarkError):
        normalize_landmarks(collapsed)


def test_dynamic_sequence_features_and_resampling() -> None:
    pipeline = FeaturePipeline()
    base = _make_sample_hand(scale=0.2, offset=(0.5, 0.5, 0.0))
    seq_len_raw = 18
    raw_seq = np.stack(
        [base + np.array([0.01 * t, 0.005 * t, 0.0], dtype=np.float32) for t in range(seq_len_raw)],
        axis=0,
    )
    timestamps = np.linspace(0.0, 600.0, seq_len_raw)

    dyn = pipeline.extract_dynamic(raw_seq, handedness="Right", timestamps_ms=timestamps)
    assert dyn.shape == (pipeline.dynamic_seq_len, DYNAMIC_FEATURE_DIM)
    assert dyn.dtype == np.float32
    assert np.all(np.isfinite(dyn))
    # Wrist delta X should reflect positive motion after frame 0
    assert np.mean(dyn[2:, 60]) > 0.0

    with pytest.raises(InvalidLandmarkError):
        resample_sequence(np.zeros((1, 90), dtype=np.float32), target_length=25)
