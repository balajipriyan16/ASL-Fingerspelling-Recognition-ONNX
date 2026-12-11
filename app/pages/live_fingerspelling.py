"""Page 1: Live ASL Fingerspelling Recognition."""

from __future__ import annotations

import streamlit as st

from app.camera.camera_manager import get_camera_manager
from app.components.camera_view import render_camera_view, render_live_dashboard
from app.components.controls import render_live_controls
from app.components.recognition_display import render_recognition_status
from app.components.text_display import render_text_display
from app.speech.speech_worker import get_speech_worker


def render_live_fingerspelling_page() -> None:
    st.title("Live ASL Fingerspelling Recognition")
    manager = get_camera_manager()
    speech = get_speech_worker()

    running = manager.is_running()
    if running:
        manager.set_recognition_enabled(True)

    stream_url = manager.preview_stream_url if running else None
    render_live_controls(manager, speech, show_text_actions=not (running and bool(stream_url)))

    if manager.model_error:
        st.error(f"Models cannot be loaded: {manager.model_error}")

    if running and stream_url:
        # Zero Streamlit @st.fragment loops while signing: MJPEG video + 10Hz JSON HUD run natively in HTML.
        model_ver = manager.assets.model_version if manager.assets else "1.0.0"
        render_live_dashboard(stream_url, model_version=model_ver)
    else:
        snap = manager.get_snapshot()
        col_cam, col_state = st.columns([3, 2])
        with col_cam:
            render_camera_view(snap, model_error=manager.model_error)
        with col_state:
            render_recognition_status(snap, manager.config, manager.assets)
        st.divider()
        render_text_display(manager)
