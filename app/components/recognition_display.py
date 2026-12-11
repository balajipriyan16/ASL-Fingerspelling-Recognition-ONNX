"""Reusable Streamlit recognition status & telemetry display."""

from __future__ import annotations

import streamlit as st

from app.camera.frame_buffer import RecognitionSnapshot
from app.services.config_manager import AppConfig
from app.services.model_manager import ModelAssets


def render_recognition_status(
    snap: RecognitionSnapshot,
    cfg: AppConfig,
    assets: ModelAssets | None,
) -> None:
    """Display candidate letter, confidence, dwell progress, hand tracking, and FPS."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate", snap.candidate_label or "—")
    c2.metric("Confidence", f"{snap.confidence:.0%}" if snap.worker_status == "RUNNING" else "—")
    c3.metric("Hands Detected", snap.num_hands_detected if snap.worker_status == "RUNNING" else 0)
    c4.metric("FPS", f"{snap.fps:.1f}" if snap.worker_status == "RUNNING" else "0.0")

    st.progress(float(max(0.0, min(1.0, snap.dwell_progress))), text=f"State: {snap.commitment_state}")

    st.caption(
        f"Signing Hand: **{cfg.hand_tracking.signing_hand}** | "
        f"Tracking: **{snap.tracking_status}** | "
        f"Camera: **{snap.worker_status}** | "
        f"Model: **{('v' + assets.model_version) if assets else 'Unavailable'}**"
    )

    if snap.worker_status != "RUNNING":
        return

    if snap.tracking_status == "NO_HAND":
        st.warning("No hand detected. Show your configured signing hand to the camera.")
    elif snap.tracking_status == "WRONG_HAND_ONLY":
        st.warning(
            f"Only non-signing hand visible. Switch to your **{cfg.hand_tracking.signing_hand}** hand "
            "or update Signing Hand in Settings."
        )
    elif snap.tracking_status in {"GRACE_LOST", "PROLONGED_LOSS"}:
        st.warning(snap.status_message)
    elif snap.commitment_state == "RELEASE_REQUIRED":
        st.info(snap.status_message)
    elif snap.candidate_label is None:
        st.info(snap.status_message)
    else:
        st.success(snap.status_message)

    st.caption(
        f"Timing (ms): landmark={snap.landmark_ms:.1f} | feature={snap.feature_ms:.2f} | "
        f"ONNX={snap.inference_ms:.2f} | e2e={snap.e2e_ms:.1f}"
    )
