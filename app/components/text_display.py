"""Reusable Streamlit text builder & offline NLP alignment display."""

from __future__ import annotations

import streamlit as st

from app.camera.camera_manager import CameraManager
from app.text_builder.nlp_aligner import OfflineNLPAligner


def render_text_display(manager: CameraManager) -> None:
    """Display raw fingerspelled text, NLP alignment status, and one-click suggestions."""
    snap = manager.text_manager.snapshot()

    st.subheader("Recognized Text")
    display_val = snap.display_text if snap.display_text else "(Waiting for fingerspelled letters...)"
    st.code(display_val, language=None)

    if manager.config.nlp_alignment.enabled and manager.config.nlp_alignment.mode != "off":
        col_raw, col_nlp = st.columns([2, 3])
        with col_raw:
            st.caption(f"Raw Letters: `{snap.raw_text or '—'}` | Mode: `{manager.config.nlp_alignment.mode}`")
        with col_nlp:
            last = snap.last_word_alignment
            if last is None or last.status == "empty":
                st.caption("NLP Alignment: Waiting for word...")
            elif last.status == "aligned":
                st.success(f"NLP Aligned: `{last.raw_word}`", icon="✅")
            elif last.status == "suggestion":
                st.warning(f"Possible ASL typo in `{last.raw_word}` -> Suggestions below")
            else:
                st.info(f"Custom / Unlisted token: `{last.raw_word}`")

        if last is not None and last.status == "suggestion" and last.suggestions:
            btn_cols = st.columns(len(last.suggestions) + 1)
            for idx, sug in enumerate(last.suggestions):
                if btn_cols[idx].button(f"Use: {sug}", key=f"nlp_sug_{idx}_{sug}"):
                    manager.text_manager.apply_suggestion_to_last_word(sug)
                    st.rerun()
            if btn_cols[-1].button(f"Keep '{last.raw_word}'", key=f"nlp_keep_{last.raw_word}"):
                existing_nlp = manager.text_manager._nlp
                if existing_nlp is None:
                    existing_nlp = OfflineNLPAligner(
                        mode=manager.config.nlp_alignment.mode,
                        max_edit_distance=manager.config.nlp_alignment.max_edit_distance,
                        asl_confusion_aware=manager.config.nlp_alignment.asl_confusion_aware,
                        preserve_proper_nouns=manager.config.nlp_alignment.preserve_proper_nouns,
                        use_online_nlp=manager.config.nlp_alignment.use_online_nlp,
                    )
                existing_nlp.add_custom_word(last.raw_word)
                manager.text_manager.set_nlp_aligner(existing_nlp)
                st.rerun()
