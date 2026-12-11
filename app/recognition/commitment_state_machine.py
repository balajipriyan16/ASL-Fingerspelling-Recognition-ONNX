"""Automatic letter commitment state machine with fast dwell, flicker tolerance, and release."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from app.recognition.recognition_orchestrator import OrchestratorDecision
from app.recognition.temporal_stabilizer import TemporalStabilizer, normalized_feature_distance


class CommitmentState(StrEnum):
    WAITING = "WAITING"
    CANDIDATE = "CANDIDATE"
    DWELL = "DWELL"
    COMMITTED = "COMMITTED"
    RELEASE_REQUIRED = "RELEASE_REQUIRED"
    WAITING_AGAIN = "WAITING_AGAIN"


@dataclass(frozen=True)
class StateMachineStep:
    """Result emitted for every processed frame."""

    state: CommitmentState
    candidate_label: str | None
    dwell_progress: float  # 0.0 .. 1.0
    committed_letter: str | None
    committed_source: str | None  # 'static' or 'dynamic'
    status_message: str


class CommitmentStateMachine:
    """Explicit 6-state automatic fingerspelling commitment state machine.

    States:
      WAITING -> CANDIDATE -> DWELL -> COMMITTED -> RELEASE_REQUIRED -> WAITING_AGAIN

    Supports:
      - Fast switching between distinct letters without exaggerated hand drops.
      - Repeated letters (HELLO, BOOK, APPLE) after brief neutral relaxation.
      - Brief 1-2 frame flicker tolerance during dwell so micro-jitter doesn't wipe progress.
    """

    def __init__(
        self,
        dwell_duration_ms: float = 350.0,
        stability_window_frames: int = 6,
        static_confidence_threshold: float = 0.80,
        release_threshold: float = 0.35,
        transition_cosine_threshold: float = 0.12,
        min_candidate_frames: int = 2,
        min_release_frames: int = 2,
        max_dwell_dropout_frames: int = 2,
    ) -> None:
        self.dwell_duration_ms = float(dwell_duration_ms)
        self.static_confidence_threshold = float(static_confidence_threshold)
        self.release_threshold = float(release_threshold)
        self.transition_cosine_threshold = float(transition_cosine_threshold)
        self.min_candidate_frames = int(min_candidate_frames)
        self.min_release_frames = int(min_release_frames)
        self.max_dwell_dropout_frames = int(max_dwell_dropout_frames)

        self.stabilizer = TemporalStabilizer(window_frames=stability_window_frames, min_agreement_ratio=0.55)
        self.state: CommitmentState = CommitmentState.WAITING

        self._candidate: str | None = None
        self._candidate_frames: int = 0
        self._dwell_start_ms: float | None = None
        self._paused_elapsed_ms: float = 0.0
        self._dwell_dropout_frames: int = 0

        self._last_committed_label: str | None = None
        self._last_committed_features: np.ndarray | None = None
        self._release_frames: int = 0
        self._distinct_transition_frames: int = 0
        self._distinct_transition_label: str | None = None

    def reset(self) -> None:
        self.state = CommitmentState.WAITING
        self.stabilizer.reset()
        self._candidate = None
        self._candidate_frames = 0
        self._dwell_start_ms = None
        self._paused_elapsed_ms = 0.0
        self._dwell_dropout_frames = 0
        self._release_frames = 0
        self._distinct_transition_frames = 0
        self._distinct_transition_label = None

    def update(self, decision: OrchestratorDecision, timestamp_ms: float) -> StateMachineStep:
        # 1. Handle temporary and prolonged hand loss cleanly
        if decision.tracking_status == "GRACE_LOST":
            if self.state == CommitmentState.DWELL and self._dwell_start_ms is not None:
                self._paused_elapsed_ms = max(self._paused_elapsed_ms, timestamp_ms - self._dwell_start_ms)
                self._dwell_start_ms = None
            return StateMachineStep(
                state=self.state,
                candidate_label=self._candidate,
                dwell_progress=min(1.0, self._paused_elapsed_ms / max(self.dwell_duration_ms, 1.0)),
                committed_letter=None,
                committed_source=None,
                status_message="Hand temporarily lost — recognition paused.",
            )

        if decision.tracking_status in {"PROLONGED_LOSS", "NO_HAND", "WRONG_HAND_ONLY"}:
            was_release = self.state in {CommitmentState.COMMITTED, CommitmentState.RELEASE_REQUIRED}
            self.reset()
            if was_release:
                self.state = CommitmentState.WAITING_AGAIN
                return StateMachineStep(
                    state=self.state,
                    candidate_label=None,
                    dwell_progress=0.0,
                    committed_letter=None,
                    committed_source=None,
                    status_message="Ready for next letter.",
                )
            return StateMachineStep(
                state=self.state,
                candidate_label=None,
                dwell_progress=0.0,
                committed_letter=None,
                committed_source=None,
                status_message=decision.status_message,
            )

        # 2. Immediate step out of single-tick COMMITTED state into RELEASE_REQUIRED
        if self.state == CommitmentState.COMMITTED:
            self.state = CommitmentState.RELEASE_REQUIRED
            self._release_frames = 0
            self._distinct_transition_frames = 0
            self._distinct_transition_label = None

        # 3. Release / transition detection before allowing another commit
        if self.state == CommitmentState.RELEASE_REQUIRED:
            released = self._check_release_or_transition(decision)
            if not released:
                return StateMachineStep(
                    state=CommitmentState.RELEASE_REQUIRED,
                    candidate_label=decision.candidate_label,
                    dwell_progress=1.0,
                    committed_letter=None,
                    committed_source=None,
                    status_message=f"Waiting for release or next letter after '{self._last_committed_label}'...",
                )
            self.state = CommitmentState.WAITING_AGAIN
            self.stabilizer.reset()
            self._candidate = None
            self._candidate_frames = 0
            self._dwell_start_ms = None
            self._paused_elapsed_ms = 0.0
            self._dwell_dropout_frames = 0

        # 4. Handle confident dynamic J/Z stroke completion directly
        if decision.source == "dynamic" and decision.candidate_label in {"J", "Z"}:
            self._last_committed_label = decision.candidate_label
            self._last_committed_features = (
                decision.static_features.copy() if decision.static_features is not None else None
            )
            self._candidate = decision.candidate_label
            self.state = CommitmentState.COMMITTED
            self.stabilizer.reset()
            self._dwell_start_ms = None
            self._paused_elapsed_ms = 0.0
            self._dwell_dropout_frames = 0
            self._release_frames = 0
            return StateMachineStep(
                state=CommitmentState.COMMITTED,
                candidate_label=decision.candidate_label,
                dwell_progress=1.0,
                committed_letter=decision.candidate_label,
                committed_source="dynamic",
                status_message=f"Committed dynamic '{decision.candidate_label}'",
            )

        # 5. Static pose stabilization, candidate selection, and fast dwell timing
        stable_lbl, _ = self.stabilizer.push(decision.candidate_label)
        active_lbl = decision.candidate_label or stable_lbl

        if active_lbl is None:
            # Tolerate brief 1-2 frame flicker while dwelling before resetting
            if self.state == CommitmentState.DWELL and self._dwell_dropout_frames < self.max_dwell_dropout_frames:
                self._dwell_dropout_frames += 1
                elapsed_ms = (
                    max(0.0, float(timestamp_ms) - self._dwell_start_ms)
                    if self._dwell_start_ms is not None
                    else self._paused_elapsed_ms
                )
                return StateMachineStep(
                    state=CommitmentState.DWELL,
                    candidate_label=self._candidate,
                    dwell_progress=min(1.0, elapsed_ms / max(self.dwell_duration_ms, 1.0)),
                    committed_letter=None,
                    committed_source=None,
                    status_message=f"Holding '{self._candidate}'...",
                )

            self._candidate = None
            self._candidate_frames = 0
            self._dwell_start_ms = None
            self._paused_elapsed_ms = 0.0
            self._dwell_dropout_frames = 0
            if self.state not in {CommitmentState.WAITING, CommitmentState.WAITING_AGAIN}:
                self.state = CommitmentState.WAITING
            return StateMachineStep(
                state=self.state,
                candidate_label=None,
                dwell_progress=0.0,
                committed_letter=None,
                committed_source=None,
                status_message=decision.status_message,
            )

        self._dwell_dropout_frames = 0
        if active_lbl != self._candidate:
            self._candidate = active_lbl
            self._candidate_frames = 1
            self._dwell_start_ms = None
            self._paused_elapsed_ms = 0.0
            self.state = CommitmentState.CANDIDATE
            return StateMachineStep(
                state=CommitmentState.CANDIDATE,
                candidate_label=self._candidate,
                dwell_progress=0.0,
                committed_letter=None,
                committed_source=None,
                status_message=f"Candidate '{self._candidate}' detected...",
            )

        self._candidate_frames += 1
        if self.state in {CommitmentState.WAITING, CommitmentState.WAITING_AGAIN, CommitmentState.CANDIDATE}:
            if self._candidate_frames < self.min_candidate_frames:
                self.state = CommitmentState.CANDIDATE
                return StateMachineStep(
                    state=CommitmentState.CANDIDATE,
                    candidate_label=self._candidate,
                    dwell_progress=0.0,
                    committed_letter=None,
                    committed_source=None,
                    status_message=f"Stabilizing '{self._candidate}'...",
                )
            self.state = CommitmentState.DWELL
            self._dwell_start_ms = float(timestamp_ms) - self._paused_elapsed_ms

        if self._dwell_start_ms is None:
            self._dwell_start_ms = float(timestamp_ms) - self._paused_elapsed_ms

        elapsed_ms = max(0.0, float(timestamp_ms) - self._dwell_start_ms)
        progress = min(1.0, elapsed_ms / max(self.dwell_duration_ms, 1.0))

        if elapsed_ms >= self.dwell_duration_ms:
            committed = self._candidate
            self._last_committed_label = committed
            self._last_committed_features = (
                decision.static_features.copy() if decision.static_features is not None else None
            )
            self.state = CommitmentState.COMMITTED
            self._dwell_start_ms = None
            self._paused_elapsed_ms = 0.0
            self._dwell_dropout_frames = 0
            self._release_frames = 0
            return StateMachineStep(
                state=CommitmentState.COMMITTED,
                candidate_label=committed,
                dwell_progress=1.0,
                committed_letter=committed,
                committed_source="static",
                status_message=f"Committed '{committed}'",
            )

        return StateMachineStep(
            state=CommitmentState.DWELL,
            candidate_label=self._candidate,
            dwell_progress=progress,
            committed_letter=None,
            committed_source=None,
            status_message=f"Holding '{self._candidate}' ({int(progress * 100)}%)",
        )

    def _check_release_or_transition(self, decision: OrchestratorDecision) -> bool:
        """Allow rapid distinct-letter transitions OR neutral release for repeated letters."""
        # Case A: Rapid transition to a DIFFERENT confident letter
        if (
            decision.candidate_label is not None
            and decision.candidate_label != self._last_committed_label
        ):
            if decision.candidate_label == self._distinct_transition_label:
                self._distinct_transition_frames += 1
            else:
                self._distinct_transition_label = decision.candidate_label
                self._distinct_transition_frames = 1

            # Allow after 2 consecutive frames of a distinct letter, or immediate if handshape clearly shifted
            if self._distinct_transition_frames >= 2:
                return True
            if decision.static_features is not None and self._last_committed_features is not None:
                dist = normalized_feature_distance(
                    decision.static_features, self._last_committed_features
                )
                if dist >= self.transition_cosine_threshold:
                    return True
            elif decision.source == "dynamic":
                return True
        else:
            self._distinct_transition_frames = 0
            self._distinct_transition_label = None

        # Case B: Neutral/relaxation release (enables repeated letters like L->L, O->O)
        release_cutoff = max(0.25, self.static_confidence_threshold - self.release_threshold)
        is_neutral = (
            decision.candidate_label is None
            or decision.confidence < release_cutoff
            or (
                decision.static_features is not None
                and self._last_committed_features is not None
                and normalized_feature_distance(
                    decision.static_features, self._last_committed_features
                )
                >= max(self.transition_cosine_threshold, 0.22)
            )
        )
        if is_neutral:
            self._release_frames += 1
        else:
            self._release_frames = 0

        return self._release_frames >= self.min_release_frames
