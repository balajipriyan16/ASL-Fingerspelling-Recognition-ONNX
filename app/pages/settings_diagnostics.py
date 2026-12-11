"""Page 3: Settings & Diagnostics."""

from __future__ import annotations

import json
import platform

import streamlit as st

from app.camera.camera_manager import get_camera_manager
from app.services.config_manager import AppConfig, get_user_data_dir, save_user_config
from app.services.logging_manager import get_recent_logs
from app.speech.speech_worker import get_speech_worker


def render_settings_diagnostics_page() -> None:
    st.title("Settings & System Diagnostics")
    manager = get_camera_manager()
    speech = get_speech_worker()
    cfg = manager.config

    if manager.config_warnings:
        for w in manager.config_warnings:
            st.warning(w)

    st.subheader("Camera & Hand Tracking")
    c1, c2, c3 = st.columns(3)
    device_index = c1.number_input("Camera Device Index", min_value=0, max_value=10, value=int(cfg.camera.device_index))
    hand_options = ["Right", "Left", "Auto"]
    signing_hand = c2.selectbox(
        "Signing Hand",
        hand_options,
        index=hand_options.index(cfg.hand_tracking.signing_hand) if cfg.hand_tracking.signing_hand in hand_options else 0,
    )
    mirror_preview = c3.checkbox("Mirror Webcam Preview", value=bool(cfg.camera.mirror_preview))

    invert_handedness = st.checkbox(
        "Calibration: Invert MediaPipe Left/Right (use if your mirrored webcam swaps Left & Right)",
        value=bool(cfg.hand_tracking.invert_mediapipe_handedness_for_mirrored),
    )
    grace_ms = st.slider(
        "Hand-Loss Grace Period (ms)",
        min_value=100,
        max_value=2000,
        value=int(cfg.hand_tracking.hand_loss_grace_ms),
        step=50,
    )

    st.subheader("Recognition & State Machine Thresholds")
    r1, r2, r3 = st.columns(3)
    static_conf = r1.slider("Static Confidence Threshold", 0.50, 0.98, float(cfg.recognition.static_confidence_threshold), 0.01)
    dynamic_conf = r2.slider("Dynamic Confidence Threshold", 0.50, 0.98, float(cfg.recognition.dynamic_confidence_threshold), 0.01)
    dwell_ms = r3.slider("Dwell Duration (ms)", 120, 1500, int(cfg.recognition.dwell_duration_ms), 25)

    r4, r5, r6 = st.columns(3)
    stability_frames = r4.slider("Stability Window (frames)", 2, 30, int(cfg.recognition.stability_window_frames), 1)
    release_thresh = r5.slider("Release Threshold", 0.10, 0.70, float(cfg.recognition.release_threshold), 0.05)
    motion_thresh = r6.slider("Dynamic Motion Sensitivity", 0.010, 0.200, float(cfg.recognition.dynamic_motion_threshold), 0.005)

    st.subheader("Hybrid NLP Word Alignment & Speech (Online + Offline)")
    n1, n2, n3 = st.columns(3)
    nlp_modes = ["validate_and_suggest", "auto_align", "off"]
    nlp_mode = n1.selectbox(
        "NLP Alignment Mode",
        nlp_modes,
        index=nlp_modes.index(cfg.nlp_alignment.mode),
    )
    asl_aware = n2.checkbox("ASL-Confusion-Aware Ranking", value=bool(cfg.nlp_alignment.asl_confusion_aware))
    online_nlp = n3.checkbox(
        "Online NLP Check (LanguageTool + Datamuse)",
        value=bool(cfg.nlp_alignment.use_online_nlp),
    )

    voices = speech.list_voices()
    voice_options = [""] + [v.voice_id for v in voices]
    voice_labels = {"": "System Default Voice"} | {v.voice_id: v.name for v in voices}
    curr_voice_idx = voice_options.index(cfg.speech.voice_id) if cfg.speech.voice_id in voice_options else 0

    s1, s2 = st.columns(2)
    selected_voice = s1.selectbox(
        "Speech Voice",
        voice_options,
        index=curr_voice_idx,
        format_func=lambda vid: voice_labels.get(vid, vid),
    )
    speech_rate = s2.slider("Speech Rate (WPM)", 90, 300, int(cfg.speech.rate_wpm), 5)

    b1, b2 = st.columns(2)
    if b1.button("💾 Apply & Save Settings", type="primary", width="stretch"):
        updated = AppConfig(
            config_version=cfg.config_version,
            camera=cfg.camera.model_copy(
                update={"device_index": int(device_index), "mirror_preview": bool(mirror_preview)}
            ),
            hand_tracking=cfg.hand_tracking.model_copy(
                update={
                    "signing_hand": signing_hand,
                    "invert_mediapipe_handedness_for_mirrored": bool(invert_handedness),
                    "hand_loss_grace_ms": int(grace_ms),
                }
            ),
            recognition=cfg.recognition.model_copy(
                update={
                    "static_confidence_threshold": float(static_conf),
                    "dynamic_confidence_threshold": float(dynamic_conf),
                    "dwell_duration_ms": int(dwell_ms),
                    "stability_window_frames": int(stability_frames),
                    "release_threshold": float(release_thresh),
                    "dynamic_motion_threshold": float(motion_thresh),
                }
            ),
            nlp_alignment=cfg.nlp_alignment.model_copy(
                update={
                    "enabled": nlp_mode != "off",
                    "mode": nlp_mode,
                    "asl_confusion_aware": bool(asl_aware),
                    "use_online_nlp": bool(online_nlp),
                }
            ),
            speech=cfg.speech.model_copy(
                update={"voice_id": selected_voice, "rate_wpm": int(speech_rate)}
            ),
            paths=cfg.paths,
        )
        manager.apply_config(updated)
        saved_path = save_user_config(updated)
        st.success(f"Settings applied and saved to `{saved_path}`.")

    if b2.button("🔄 Reload & Verify Models", width="stretch"):
        ok = manager.reload_models()
        if ok:
            st.success("Models and manifest re-verified successfully.")
        else:
            st.error(manager.model_error or "Model reload failed.")

    st.divider()
    st.subheader("Runtime & Model Diagnostics")
    snap = manager.get_snapshot()
    diag_payload = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "user_data_dir": str(get_user_data_dir(cfg.paths.user_data_subdir)),
        "camera_worker_status": snap.worker_status,
        "model_version": manager.assets.model_version if manager.assets else "unavailable",
        "feature_pipeline_version": manager.assets.feature_pipeline_version if manager.assets else "unavailable",
        "model_error": manager.model_error,
        "speech_available": speech.status().available,
        "speech_last_error": speech.status().last_error,
        "recent_logs": get_recent_logs(100),
    }

    m1, m2, m3 = st.columns(3)
    m1.metric("Model Version", diag_payload["model_version"])
    m2.metric("Feature Pipeline", diag_payload["feature_pipeline_version"])
    m3.metric("Camera Worker", diag_payload["camera_worker_status"])

    st.download_button(
        "⬇ Download Diagnostic Report (.json)",
        data=json.dumps(diag_payload, indent=2),
        file_name="asl_diagnostic_report.json",
        mime="application/json",
    )

    with st.expander("Recent Application Logs", expanded=False):
        st.code("\n".join(diag_payload["recent_logs"]) or "(No logs recorded yet.)", language="text")
