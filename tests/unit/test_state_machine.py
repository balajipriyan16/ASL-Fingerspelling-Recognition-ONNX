"""State machine tests covering all 10 commitment, release, repeated-letter, and hand-loss rules."""

from __future__ import annotations

import numpy as np

from app.recognition.commitment_state_machine import CommitmentState, CommitmentStateMachine
from app.recognition.recognition_orchestrator import OrchestratorDecision


def _decision(
    label: str | None = None,
    conf: float = 0.95,
    source: str = "static",
    tracking: str = "TRACKING",
    feat_seed: int = 0,
) -> OrchestratorDecision:
    rng = np.random.default_rng(feat_seed)
    feats = rng.normal(0.0, 1.0, size=97).astype(np.float32) if tracking == "TRACKING" else None
    return OrchestratorDecision(
        tracking_status=tracking,
        candidate_label=label,
        confidence=conf,
        source=source,
        status_message=f"mock:{label or tracking}",
        static_features=feats,
        static_result=None,
        dynamic_result=None,
        motion_status=None,
        feature_ms=0.1,
        total_inference_ms=0.1,
    )


def _feed_static(sm: CommitmentStateMachine, label: str, start_ms: float, step_ms: float, count: int, feat_seed: int = 1) -> list[str]:
    committed: list[str] = []
    for i in range(count):
        step = sm.update(_decision(label=label, conf=0.95, feat_seed=feat_seed), start_ms + i * step_ms)
        if step.committed_letter:
            committed.append(step.committed_letter)
    return committed


def test_stable_letter_commits_once_and_held_pose_does_not_repeat() -> None:
    sm = CommitmentStateMachine(dwell_duration_ms=500.0, stability_window_frames=10, min_candidate_frames=3)
    # 15 frames at 100 ms = 1400 ms (> 500ms dwell) -> should commit 'A' EXACTLY ONCE
    committed = _feed_static(sm, "A", start_ms=0.0, step_ms=100.0, count=15, feat_seed=10)
    assert committed == ["A"]
    assert sm.state == CommitmentState.RELEASE_REQUIRED


def test_release_allows_repeated_letters_like_hello_and_book() -> None:
    sm = CommitmentStateMachine(dwell_duration_ms=300.0, stability_window_frames=6, min_candidate_frames=2, min_release_frames=2)
    committed = _feed_static(sm, "L", start_ms=0.0, step_ms=100.0, count=8, feat_seed=5)
    assert committed == ["L"]

    # Brief neutral release (2 frames)
    for k in range(3):
        sm.update(_decision(label=None, conf=0.2, source="uncertain", feat_seed=99), 800.0 + k * 100.0)
    assert sm.state == CommitmentState.WAITING_AGAIN

    # Second 'L'
    committed_2 = _feed_static(sm, "L", start_ms=1100.0, step_ms=100.0, count=8, feat_seed=5)
    assert committed_2 == ["L"]


def test_distinct_transition_commits_next_letter_without_full_drop() -> None:
    sm = CommitmentStateMachine(
        dwell_duration_ms=300.0,
        stability_window_frames=6,
        min_candidate_frames=2,
        transition_cosine_threshold=0.25,
    )
    assert _feed_static(sm, "H", start_ms=0.0, step_ms=100.0, count=8, feat_seed=1) == ["H"]
    assert sm.state == CommitmentState.RELEASE_REQUIRED

    # Immediately transition to distinct handshape 'E' (different feature seed -> large cosine distance)
    committed_e = _feed_static(sm, "E", start_ms=900.0, step_ms=100.0, count=10, feat_seed=2)
    assert committed_e == ["E"]


def test_low_confidence_rejected_and_hand_loss_handling() -> None:
    sm = CommitmentStateMachine(dwell_duration_ms=500.0, stability_window_frames=8, min_candidate_frames=2)
    # Uncertain / low confidence never commits
    for i in range(10):
        st = sm.update(_decision(label=None, conf=0.45, source="uncertain"), i * 100.0)
        assert st.committed_letter is None

    # Start dwelling on 'C', then temporary GRACE_LOST -> pauses without committing
    _feed_static(sm, "C", start_ms=1000.0, step_ms=100.0, count=4, feat_seed=7)
    assert sm.state == CommitmentState.DWELL
    st_grace = sm.update(_decision(tracking="GRACE_LOST"), 1450.0)
    assert st_grace.committed_letter is None
    assert sm.state == CommitmentState.DWELL

    # Prolonged loss resets incomplete dwell cleanly
    st_loss = sm.update(_decision(tracking="PROLONGED_LOSS"), 2000.0)
    assert st_loss.committed_letter is None
    assert sm.state == CommitmentState.WAITING


def test_dynamic_j_z_commits_and_incomplete_motion_does_not() -> None:
    sm = CommitmentStateMachine(dwell_duration_ms=500.0)
    # Incomplete dynamic motion (still uncertain) does not commit
    for i in range(6):
        st = sm.update(_decision(label=None, conf=0.5, source="uncertain"), i * 50.0)
        assert st.committed_letter is None

    # Complete dynamic stroke ('J') commits cleanly on stroke completion
    st_j = sm.update(_decision(label="J", conf=0.94, source="dynamic", feat_seed=3), 400.0)
    assert st_j.committed_letter == "J"
    assert st_j.committed_source == "dynamic"
    assert sm.state == CommitmentState.COMMITTED
