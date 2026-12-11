"""Accessible Streamlit controls for camera, text editing, and async offline speech."""

from __future__ import annotations

import streamlit as st

from app.camera.camera_manager import CameraManager
from app.speech.speech_worker import SpeechWorker


def render_live_controls(
    manager: CameraManager,
    speech: SpeechWorker,
    *,
    show_text_actions: bool = True,
) -> None:
    """Render Start/Stop camera and (when camera is stopped) Streamlit text/speech buttons."""
    cam_cols = st.columns(2)
    running = manager.is_running()
    if cam_cols[0].button("▶ Start Camera", disabled=running, width="stretch", type="primary"):
        ok, msg = manager.start_camera(recognition_enabled=True)
        if not ok:
            st.error(msg)
        st.rerun()

    if cam_cols[1].button("⏹ Stop Camera", disabled=not running, width="stretch"):
        manager.stop_camera()
        st.rerun()

    if not show_text_actions:
        return

    edit_cols = st.columns(6)
    if edit_cols[0].button("Space", width="stretch"):
        manager.text_manager.insert_space()
        st.rerun()
    if edit_cols[1].button("Backspace", width="stretch"):
        manager.text_manager.backspace()
        st.rerun()
    if edit_cols[2].button("Finish Word", width="stretch"):
        manager.text_manager.finish_word()
        st.rerun()
    if edit_cols[3].button("Undo", width="stretch"):
        manager.text_manager.undo()
        st.rerun()
    if edit_cols[4].button("Clear", width="stretch"):
        manager.text_manager.clear()
        st.rerun()
    if edit_cols[5].button("🔊 Speak", width="stretch", type="secondary"):
        txt = manager.text_manager.snapshot().display_text.strip()
        if not txt:
            st.toast("No recognized text to speak yet.")
        else:
            scfg = manager.config.speech
            ok, msg = speech.speak_async(
                txt,
                voice_id=scfg.voice_id,
                rate_wpm=scfg.rate_wpm,
                volume=scfg.volume,
            )
            st.toast(msg if ok else f"Speech skipped: {msg}")

    s_status = speech.status()
    if s_status.last_error:
        st.caption(f"Speech warning: {s_status.last_error}")
    elif s_status.is_speaking:
        st.caption("Speech: Speaking asynchronously...")
