"""Tests for Desktop HUD rendering, JPEG preview encoding, and NLP snapshot caching."""

from __future__ import annotations

import time

import cv2
import numpy as np

from app.camera.camera_worker import CameraRecognitionWorker
from app.desktop_app import (
    _AsyncFrameGrabber,
    _AsyncRecognitionWorker,
    _prepare_detection_frame,
    render_desktop_hud,
)
from app.hand_tracking.hand_tracker import SigningHandTracker
from app.hand_tracking.handedness import HandednessConfig
from app.recognition.commitment_state_machine import CommitmentStateMachine
from app.recognition.recognition_orchestrator import calibrate_tn_fist_probabilities
from app.recognition.static_classifier import ClassificationResult
from app.services.config_manager import AppConfig
from app.text_builder.nlp_aligner import OfflineNLPAligner
from app.text_builder.text_manager import TextManager
from app.utils.timing import high_resolution_timer


def test_desktop_hud_renders_cleanly() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tm = TextManager(OfflineNLPAligner(mode="validate_and_suggest"))
    tm.append_letter("H", 1)
    tm.append_letter("E", 2)
    tm.append_letter("M", 3)
    tm.append_letter("L", 4)
    tm.append_letter("O", 5)

    hud = render_desktop_hud(
        annotated_bgr=frame,
        candidate="O",
        confidence=0.94,
        state_name="DWELL",
        dwell_progress=0.75,
        tracking_status="TRACKING",
        status_message="Holding 'O'",
        signing_hand="Right",
        mirror_on=True,
        fps=28.5,
        landmark_ms=14.2,
        onnx_ms=0.03,
        text_snap=tm.snapshot(),
    )
    assert hud.shape == (480 + 185, 640, 3)
    assert hud.dtype == np.uint8


def test_preview_jpeg_encoding_and_snapshot_caching() -> None:
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    jpg = CameraRecognitionWorker._encode_preview_jpeg(frame, max_width=480, quality=75)
    assert jpg is not None and len(jpg) < 50_000

    tm = TextManager(OfflineNLPAligner(mode="validate_and_suggest"))
    tm.append_letter("A", 1)
    s1 = tm.snapshot()
    s2 = tm.snapshot()
    # Cached TextSnapshot instance returned when text/NLP state unchanged
    assert s1 is s2


def test_desktop_downscale_and_tn_calibration() -> None:
    wide = np.zeros((480, 640, 3), dtype=np.uint8)
    small = _prepare_detection_frame(wide, max_width=640)
    assert small.shape == (480, 640, 3)
    hd = np.zeros((720, 1280, 3), dtype=np.uint8)
    hd_scaled = _prepare_detection_frame(hd, max_width=640)
    assert hd_scaled.shape == (360, 640, 3)

    # Construct synthetic canonical landmarks where thumb (4) sits index-side of middle PIP (10)
    feat = np.zeros(97, dtype=np.float32)
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[5] = [0.60, -0.70, 0.0]   # index MCP
    pts[6] = [0.60, -1.00, 0.0]   # index PIP
    pts[9] = [0.20, -1.00, 0.0]   # middle MCP (palm forward)
    pts[10] = [0.20, -1.10, 0.0]  # middle PIP
    pts[14] = [-0.15, -1.05, 0.0] # ring PIP
    pts[17] = [-0.40, -0.70, 0.0] # pinky MCP
    pts[4] = [0.48, -0.98, 0.0]   # thumb tip tucked between index PIP & middle PIP (ASL 'T')
    feat[:60] = pts[1:].reshape(-1)

    probs = {c: 0.01 for c in "ABCDEFGHIKLMNOPQRSTUVWXY"}
    probs["N"] = 0.56
    probs["T"] = 0.28
    res = ClassificationResult(label="N", confidence=0.56, probabilities=probs, inference_ms=0.1, source="static")
    cal = calibrate_tn_fist_probabilities(res, feat)
    assert cal.label == "T"
    assert cal.probabilities["T"] > cal.probabilities["N"]


def test_capture_property_order_and_decoupled_desktop_workers() -> None:
    calls: list[tuple[int, float]] = []

    class _RecordingCap:
        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, value: float) -> bool:
            calls.append((prop, value))
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.01)
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    cfg = AppConfig()
    cap = _RecordingCap()
    CameraRecognitionWorker._configure_capture(cap, cfg)  # type: ignore[arg-type]
    props = [p for p, _ in calls]
    assert props.index(cv2.CAP_PROP_FRAME_WIDTH) < props.index(cv2.CAP_PROP_FOURCC)
    assert props.index(cv2.CAP_PROP_FRAME_HEIGHT) < props.index(cv2.CAP_PROP_FOURCC)
    assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FPS)

    class _SlowDetector:
        def detect_bgr(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None):
            time.sleep(0.045)
            return []

    class _StubOrch:
        def process(self, tracked, timestamp_ms: float):
            from app.recognition.recognition_orchestrator import OrchestratorDecision

            return OrchestratorDecision(
                tracking_status=tracked.status,
                candidate_label=None,
                confidence=0.0,
                source="uncertain",
                status_message="No hand detected.",
                static_features=None,
                static_result=None,
                dynamic_result=None,
                motion_status=None,
                feature_ms=0.0,
                total_inference_ms=0.0,
            )

        def reset(self) -> None:
            pass

        def mark_dynamic_committed(self, timestamp_ms: float) -> None:
            pass

    grabber = _AsyncFrameGrabber(cap, mirror_on=True)  # type: ignore[arg-type]
    handed_cfg = HandednessConfig(signing_hand="Right", mirror_preview=True)
    ai = _AsyncRecognitionWorker(
        grabber=grabber,
        detector=_SlowDetector(),  # type: ignore[arg-type]
        tracker=SigningHandTracker(handed_cfg),
        orchestrator=_StubOrch(),  # type: ignore[arg-type]
        state_machine=CommitmentStateMachine(),
        text_manager=TextManager(),
        handed_cfg=handed_cfg,
        invert_mirrored_handedness=False,
    )
    try:
        with high_resolution_timer():
            seen_frames = 0
            last_seq = 0
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 0.25:
                seq, frame_ref, mirrored = grabber.wait_latest(last_seq, timeout=0.02)
                if frame_ref is not None:
                    last_seq = seq
                    seen_frames += 1
                    assert mirrored is True
            assert seen_frames >= 8
            ai.request_reset("Left", False)
            grabber.set_mirror(False)
            assert ai.latest_state() is None
    finally:
        ai.stop()
        grabber.stop()
