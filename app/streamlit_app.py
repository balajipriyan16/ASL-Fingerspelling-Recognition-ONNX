"""Main Streamlit application entrypoint with 3-page navigation."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st  # noqa: E402

from app.camera.camera_manager import get_camera_manager  # noqa: E402
from app.pages.dataset_collection import render_dataset_collection_page  # noqa: E402
from app.pages.live_fingerspelling import render_live_fingerspelling_page  # noqa: E402
from app.pages.settings_diagnostics import render_settings_diagnostics_page  # noqa: E402
from app.services.logging_manager import setup_logging  # noqa: E402
from app.speech.speech_worker import get_speech_worker  # noqa: E402


@st.cache_resource
def _init_runtime_singletons():
    setup_logging()
    return get_camera_manager(), get_speech_worker()


def main() -> None:
    st.set_page_config(
        page_title="ASL Fingerspelling Recognition",
        page_icon="🤟",
        layout="wide",
    )
    manager, _ = _init_runtime_singletons()

    with st.sidebar:
        st.markdown("### System Status")
        st.write(f"Camera: `{manager.get_snapshot().worker_status}`")
        if manager.assets:
            st.write(f"Models: `v{manager.assets.model_version}` (CPU ONNX)")
            st.write(f"Features: `v{manager.assets.feature_pipeline_version}`")
        else:
            st.error("Models missing or incompatible")
        st.write(f"Signing Hand: `{manager.config.hand_tracking.signing_hand}`")
        st.write(f"NLP Mode: `{manager.config.nlp_alignment.mode}`")

    nav = st.navigation(
        [
            st.Page(render_live_fingerspelling_page, title="Live Fingerspelling", icon="📷", default=True),
            st.Page(render_dataset_collection_page, title="Dataset Collection", icon="🗂️"),
            st.Page(render_settings_diagnostics_page, title="Settings & Diagnostics", icon="⚙️"),
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()
