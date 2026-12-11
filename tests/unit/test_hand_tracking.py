"""Unit tests for handedness resolution, non-signing hand isolation, and hand-loss grace period."""

from __future__ import annotations

import numpy as np

from app.hand_tracking.hand_detector import DetectedHand
from app.hand_tracking.hand_tracker import SigningHandTracker
from app.hand_tracking.handedness import HandednessConfig, resolve_physical_handedness


def _fake_hand(side: str, wrist_x: float = 0.5, score: float = 0.95) -> DetectedHand:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, 0] = wrist_x
    lm[9, 1] = -0.2
    return DetectedHand(landmarks=lm, handedness=side, handedness_score=score)


def test_handedness_mirror_inversion() -> None:
    # Unmirrored frame: MediaPipe Right == physical Right
    cfg_unmirrored = HandednessConfig(signing_hand="Right", mirror_preview=False, invert_mediapipe_handedness_for_mirrored=False)
    assert resolve_physical_handedness("Right", cfg_unmirrored) == "Right"
    assert resolve_physical_handedness("Left", cfg_unmirrored) == "Left"

    # Mirrored frame (cv2.flip): MediaPipe flips Right <-> Left, so physical Right reads as Left
    cfg_mirrored = HandednessConfig(signing_hand="Right", mirror_preview=True, invert_mediapipe_handedness_for_mirrored=False)
    assert resolve_physical_handedness("Left", cfg_mirrored) == "Right"
    assert resolve_physical_handedness("Right", cfg_mirrored) == "Left"

    # Manual override toggle reverses the mirrored mapping if a webcam driver pre-mirrors
    cfg_override = HandednessConfig(signing_hand="Right", mirror_preview=True, invert_mediapipe_handedness_for_mirrored=True)
    assert resolve_physical_handedness("Right", cfg_override) == "Right"
    assert resolve_physical_handedness("Left", cfg_override) == "Left"


def test_non_signing_hand_never_leaks_to_selected() -> None:
    tracker = SigningHandTracker(HandednessConfig(signing_hand="Left", mirror_preview=False), hand_loss_grace_ms=500.0)
    # Only Right hand visible -> WRONG_HAND_ONLY and selected_hand is None
    st = tracker.update([_fake_hand("Right", wrist_x=0.2)], timestamp_ms=100.0)
    assert st.status == "WRONG_HAND_ONLY"
    assert st.selected_hand is None
    assert st.num_hands_detected == 1


def test_both_hands_visible_picks_configured_signing_hand() -> None:
    tracker = SigningHandTracker(HandednessConfig(signing_hand="Left", mirror_preview=False), hand_loss_grace_ms=500.0)
    left = _fake_hand("Left", wrist_x=0.8)
    right = _fake_hand("Right", wrist_x=0.2)
    st = tracker.update([right, left], timestamp_ms=100.0)
    assert st.status == "TRACKING"
    assert st.selected_hand is not None
    assert st.selected_physical_handedness == "Left"
    assert np.isclose(st.selected_hand.landmarks[0, 0], 0.8)


def test_hand_loss_grace_period_and_prolonged_loss() -> None:
    tracker = SigningHandTracker(HandednessConfig(signing_hand="Right", mirror_preview=False), hand_loss_grace_ms=500.0)
    assert tracker.update([_fake_hand("Right")], timestamp_ms=1000.0).status == "TRACKING"

    # Lost for 300ms (with non-signing Left hand still visible) -> GRACE_LOST, no leak
    st1 = tracker.update([_fake_hand("Left")], timestamp_ms=1300.0)
    assert st1.status == "GRACE_LOST"
    assert st1.selected_hand is None
    assert np.isclose(st1.grace_remaining_ms, 200.0)

    # Lost for 600ms (> 500ms grace) -> PROLONGED_LOSS
    st2 = tracker.update([_fake_hand("Left")], timestamp_ms=1600.0)
    assert st2.status == "PROLONGED_LOSS"
    assert st2.selected_hand is None

    # Reappears later -> TRACKING again
    st3 = tracker.update([_fake_hand("Right")], timestamp_ms=1700.0)
    assert st3.status == "TRACKING"


def test_adaptive_landmark_smoother_dampens_jitter() -> None:
    from app.hand_tracking.landmark_smoother import AdaptiveLandmarkSmoother

    smoother = AdaptiveLandmarkSmoother(steady_alpha=0.4, moving_alpha=0.9, motion_cutoff=0.05)
    base = np.zeros((21, 3), dtype=np.float32)
    base[9, 1] = -0.2
    s0 = smoother.smooth(base)
    np.testing.assert_allclose(s0, base)

    jittered = base.copy()
    jittered[8, 0] += 0.004
    s1 = smoother.smooth(jittered)
    # Smoothed output moves less than full raw jitter
    assert 0.0 < s1[8, 0] < 0.004


def test_smoothed_hand_draws_green_signing_and_auto_mode() -> None:
    from app.utils.drawing import draw_hands_overlay

    cfg = HandednessConfig(signing_hand="Auto", mirror_preview=False)
    tracker = SigningHandTracker(cfg, hand_loss_grace_ms=500.0)
    h1 = _fake_hand("Left", wrist_x=0.5)
    tracker.update([h1], timestamp_ms=100.0)
    h2 = _fake_hand("Left", wrist_x=0.52)
    st2 = tracker.update([h2], timestamp_ms=133.0)
    assert st2.status == "TRACKING"
    assert st2.selected_index == 0
    assert st2.selected_hand is not None
    # Smoothed landmarks intentionally differ from raw detection
    assert not np.allclose(h2.landmarks, st2.selected_hand.landmarks)

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    out = draw_hands_overlay(frame, [h2], st2.selected_hand, cfg, selected_index=st2.selected_index)
    # Must draw bright green signing overlay (BGR: (46, 204, 113)), NOT grey ignored (149, 165, 166)
    assert int(out[:, :, 1].max()) == 204
    assert int(out[:, :, 2].max()) == 113
