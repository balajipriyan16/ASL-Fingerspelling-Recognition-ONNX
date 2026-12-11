"""Page 2: Dataset Collection (separate developer/data-collection facility)."""

from __future__ import annotations

import uuid

import numpy as np
import streamlit as st

from app.camera.camera_manager import get_camera_manager
from app.components.camera_view import render_camera_view, render_mjpeg_stream
from app.dataset_collection.dataset_exporter import export_custom_dataset
from app.dataset_collection.dynamic_recorder import DynamicSequenceRecorder
from app.dataset_collection.sample_review import SampleReviewStore
from app.dataset_collection.static_recorder import StaticSampleRecorder
from app.services.config_manager import get_user_data_dir

ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _get_collection_state() -> dict:
    if "dc_state" not in st.session_state:
        custom_root = get_user_data_dir() / "custom_dataset"
        st.session_state["dc_state"] = {
            "session_id": f"sess_{uuid.uuid4().hex[:8]}",
            "static_recorder": StaticSampleRecorder(dataset_root=custom_root),
            "dynamic_recorder": DynamicSequenceRecorder(dataset_root=custom_root),
            "review_store": SampleReviewStore(dataset_root=custom_root),
            "auto_capture": False,
            "prev_landmarks": None,
            "stable_frames": 0,
            "last_message": "",
            "last_error": "",
        }
    return st.session_state["dc_state"]


def render_dataset_collection_page() -> None:
    st.title("Dataset Collection & Sample Review")
    st.caption(
        "Record custom static poses (A–I, K–Y) or dynamic sequences (J, Z) into your writable user-data folder. "
        "Training remains a separate offline step in WSL2."
    )

    manager = get_camera_manager()
    dc = _get_collection_state()
    static_rec: StaticSampleRecorder = dc["static_recorder"]
    dyn_rec: DynamicSequenceRecorder = dc["dynamic_recorder"]
    store: SampleReviewStore = dc["review_store"]

    # Top controls
    col_a, col_b, col_c, col_d = st.columns([1, 1, 1, 2])
    selected_letter = col_a.selectbox("Letter (A–Z)", ALL_LETTERS, index=0)
    is_dynamic_letter = selected_letter in {"J", "Z"}
    mode_label = "Dynamic Sequence (J/Z)" if is_dynamic_letter else "Static Pose (A–I, K–Y)"
    col_b.text_input("Recording Mode", value=mode_label, disabled=True)

    hand_choice = col_c.selectbox(
        "Signing Hand",
        ["Right", "Left"],
        index=0 if manager.config.hand_tracking.signing_hand == "Right" else 1,
    )
    if hand_choice != manager.config.hand_tracking.signing_hand:
        updated = manager.config.model_copy(deep=True)
        updated.hand_tracking.signing_hand = hand_choice  # type: ignore[assignment]
        manager.apply_config(updated)

    dc["session_id"] = col_d.text_input("Session ID", value=dc["session_id"])
    capture_cond = st.text_input("Capture Conditions Note", value="webcam_standard")

    # Camera start/stop (recognition disabled during data collection)
    c1, c2 = st.columns(2)
    running = manager.is_running()
    if c1.button("▶ Start Collection Camera", disabled=running, width="stretch", type="primary"):
        ok, msg = manager.start_camera(recognition_enabled=False)
        if not ok:
            st.error(msg)
        st.rerun()
    if c2.button("⏹ Stop Camera", disabled=not running, width="stretch"):
        if dyn_rec.is_recording:
            dyn_rec.is_recording = False
        manager.stop_camera()
        st.rerun()

    if running:
        manager.set_recognition_enabled(False)

    col_cam, col_rec = st.columns([3, 2])

    with col_rec:
        st.subheader("Capture Controls")
        if not is_dynamic_letter:
            dc["auto_capture"] = st.checkbox(
                "Auto Stable-Pose Capture (requires pose shift between captures)",
                value=dc["auto_capture"],
            )
            if st.button("📸 Capture Static Sample", disabled=not running, width="stretch"):
                snap = manager.get_snapshot()
                if snap.raw_landmarks is None:
                    dc["last_error"] = "No valid signing hand detected."
                else:
                    try:
                        saved = static_rec.capture_sample(
                            label=selected_letter,
                            landmarks=snap.raw_landmarks,
                            handedness=snap.raw_handedness or hand_choice,
                            session_id=dc["session_id"],
                            capture_conditions=capture_cond,
                        )
                        dc["last_message"] = f"Saved {saved.sample_id} ({saved.label})"
                        dc["last_error"] = ""
                    except Exception as exc:
                        dc["last_error"] = str(exc)
        else:
            d1, d2 = st.columns(2)
            if d1.button("⏺ Start J/Z Recording", disabled=(not running or dyn_rec.is_recording), width="stretch"):
                dyn_rec.start(selected_letter, hand_choice, dc["session_id"])
                dc["last_message"] = f"Recording {selected_letter} trajectory..."
                dc["last_error"] = ""
                st.rerun()
            if d2.button("⏹ Stop & Save Sequence", disabled=not dyn_rec.is_recording, width="stretch"):
                try:
                    saved = dyn_rec.stop_and_save(capture_conditions=capture_cond)
                    dc["last_message"] = f"Saved {saved.sample_id} ({saved.valid_frame_count} frames)"
                    dc["last_error"] = ""
                except Exception as exc:
                    dc["last_error"] = str(exc)

    stream_url = manager.preview_stream_url if running else None
    if running and stream_url:
        with col_cam:
            render_mjpeg_stream(stream_url)
    else:
        with col_cam:
            render_camera_view(manager.get_snapshot(), model_error=manager.model_error)

    if dyn_rec.is_recording or (running and dc["auto_capture"]):
        run_interval: float | None = 0.16
    else:
        run_interval = None

    @st.fragment(run_every=run_interval)
    def _collection_preview_fragment() -> None:
        snap = manager.get_snapshot()

        if running:
            if not is_dynamic_letter and dc["auto_capture"] and snap.raw_landmarks is not None:
                prev = dc["prev_landmarks"]
                if prev is not None and float(np.linalg.norm(snap.raw_landmarks - prev)) < 0.04:
                    dc["stable_frames"] += 1
                else:
                    dc["stable_frames"] = 0
                dc["prev_landmarks"] = snap.raw_landmarks.copy()

                if dc["stable_frames"] >= 5:
                    try:
                        saved = static_rec.capture_sample(
                            label=selected_letter,
                            landmarks=snap.raw_landmarks,
                            handedness=snap.raw_handedness or hand_choice,
                            session_id=dc["session_id"],
                            capture_conditions=capture_cond,
                            enforce_novelty=True,
                        )
                        dc["last_message"] = f"Auto-captured {saved.sample_id}"
                        dc["last_error"] = ""
                        dc["stable_frames"] = 0
                    except ValueError:
                        dc["stable_frames"] = 0

            if dyn_rec.is_recording:
                cnt = dyn_rec.push_frame(snap.raw_landmarks, snap.timestamp_ms)
                st.info(f"Recording `{selected_letter}`... Valid frames captured: {cnt}")

        if dc["last_message"]:
            st.success(dc["last_message"])
        if dc["last_error"]:
            st.warning(dc["last_error"])

    _collection_preview_fragment()

    st.divider()
    st.subheader("Class-Wise Custom Sample Counts & Review")
    counts = store.class_counts()
    if counts:
        st.bar_chart(counts)
    else:
        st.caption("No custom samples recorded yet.")

    samples = store.list_samples()
    if samples:
        for item in samples[:15]:
            r1, r2, r3, r4, r5 = st.columns([2, 1, 1, 1, 1])
            r1.write(f"`{item.sample_id}` (**{item.label}** / {item.gesture_type}, frames={item.sequence_length})")
            r2.write(f"Status: `{item.status}`")
            if r3.button("Accept", key=f"acc_{item.sample_id}"):
                store.set_status(item.sample_id, "accepted")
                st.rerun()
            if r4.button("Reject", key=f"rej_{item.sample_id}"):
                store.set_status(item.sample_id, "rejected")
                st.rerun()
            if r5.button("Delete", key=f"del_{item.sample_id}"):
                store.delete_sample(item.sample_id)
                st.rerun()

    st.divider()
    if st.button("📦 Export Custom Dataset Bundle (.zip)"):
        res = export_custom_dataset(dataset_root=store.dataset_root)
        st.success(f"Exported {res.static_count} static + {res.dynamic_count} dynamic samples to `{res.zip_path}`")
        st.download_button(
            "Download Export Archive",
            data=res.zip_path.read_bytes(),
            file_name=res.zip_path.name,
            mime="application/zip",
        )
