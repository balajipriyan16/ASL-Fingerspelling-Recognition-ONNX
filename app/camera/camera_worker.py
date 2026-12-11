"""Dedicated background camera capture & recognition worker thread."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import cv2

from app.camera.frame_buffer import LatestFrameBuffer, RecognitionSnapshot, empty_snapshot
from app.feature_extraction.feature_pipeline import FeatureConfig, FeaturePipeline
from app.hand_tracking.hand_detector import HandDetector
from app.hand_tracking.hand_tracker import SigningHandTracker
from app.hand_tracking.handedness import HandednessConfig
from app.recognition.commitment_state_machine import CommitmentStateMachine
from app.recognition.dynamic_classifier import DynamicONNXClassifier
from app.recognition.motion_detector import MotionDetector
from app.recognition.recognition_orchestrator import RecognitionOrchestrator
from app.recognition.static_classifier import StaticONNXClassifier
from app.services.config_manager import AppConfig
from app.services.logging_manager import get_logger
from app.services.model_manager import ModelAssets
from app.text_builder.text_manager import TextManager
from app.utils.drawing import draw_hands_overlay
from app.utils.timing import high_resolution_timer

logger = get_logger("camera_worker")


class CameraRecognitionWorker:
    """Runs OpenCV capture + MediaPipe VIDEO mode + ONNX inference on a background thread.

    Never manipulates Streamlit UI directly; publishes snapshots (including pre-encoded
    JPEG previews) into LatestFrameBuffer and commits letters into TextManager.
    """

    def __init__(
        self,
        config: AppConfig,
        assets: ModelAssets,
        text_manager: TextManager,
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> None:
        self.config = config
        self.assets = assets
        self.text_manager = text_manager
        self._capture_factory = capture_factory or self._default_capture_factory

        self.buffer = LatestFrameBuffer()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cfg_lock = threading.Lock()
        self._commit_seq = 0
        self._recognition_enabled = True

    @staticmethod
    def _default_capture_factory(device_index: int) -> cv2.VideoCapture:
        # Prefer CAP_DSHOW first on Windows 10/11 (~11x faster camera open & format setup than CAP_MSMF),
        # falling back cleanly to CAP_MSMF and CAP_ANY if needed.
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(device_index, backend)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(device_index)

    def set_recognition_enabled(self, enabled: bool) -> None:
        with self._cfg_lock:
            self._recognition_enabled = bool(enabled)

    def update_config(self, new_config: AppConfig) -> None:
        with self._cfg_lock:
            self.config = new_config

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self.buffer.publish(empty_snapshot(worker_status="STARTING"))
        self._thread = threading.Thread(target=self._run_loop, name="asl-camera-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
        self.buffer.clear(worker_status="STOPPED")

    def _build_runtime_components(self, cfg: AppConfig):
        feat_pipeline = FeaturePipeline(FeatureConfig.from_json(self.assets.models_dir / "feature_config.json"))
        detector = HandDetector(
            model_path=self.assets.hand_landmarker_path,
            num_hands=cfg.hand_tracking.max_num_hands,
            min_hand_detection_confidence=cfg.hand_tracking.min_hand_detection_confidence,
            min_hand_presence_confidence=cfg.hand_tracking.min_hand_presence_confidence,
            min_tracking_confidence=cfg.hand_tracking.min_tracking_confidence,
            running_mode="VIDEO",
        )
        handed_cfg = HandednessConfig(
            signing_hand=cfg.hand_tracking.signing_hand,
            mirror_preview=cfg.camera.mirror_preview,
            invert_mediapipe_handedness_for_mirrored=cfg.hand_tracking.invert_mediapipe_handedness_for_mirrored,
        )
        tracker = SigningHandTracker(
            handedness_cfg=handed_cfg,
            hand_loss_grace_ms=cfg.hand_tracking.hand_loss_grace_ms,
        )
        static_clf = StaticONNXClassifier(self.assets.static_onnx_path, self.assets.static_labels)
        dynamic_clf = DynamicONNXClassifier(
            self.assets.dynamic_onnx_path,
            self.assets.dynamic_labels,
            sequence_length=feat_pipeline.dynamic_seq_len,
            feature_dim=feat_pipeline.dynamic_dim,
        )
        motion_det = MotionDetector(
            window_size=cfg.recognition.dynamic_sequence_length,
            motion_threshold=cfg.recognition.dynamic_motion_threshold,
        )
        orchestrator = RecognitionOrchestrator(
            feature_pipeline=feat_pipeline,
            static_classifier=static_clf,
            dynamic_classifier=dynamic_clf,
            motion_detector=motion_det,
            static_confidence_threshold=cfg.recognition.static_confidence_threshold,
            dynamic_confidence_threshold=cfg.recognition.dynamic_confidence_threshold,
            dynamic_cooldown_ms=cfg.recognition.dynamic_cooldown_ms,
        )
        state_machine = CommitmentStateMachine(
            dwell_duration_ms=cfg.recognition.dwell_duration_ms,
            stability_window_frames=cfg.recognition.stability_window_frames,
            static_confidence_threshold=cfg.recognition.static_confidence_threshold,
            release_threshold=cfg.recognition.release_threshold,
            transition_cosine_threshold=cfg.recognition.transition_cosine_threshold,
        )
        return detector, handed_cfg, tracker, orchestrator, state_machine

    def _apply_live_settings(self, cfg: AppConfig, tracker, orchestrator, state_machine) -> HandednessConfig:
        new_handed = HandednessConfig(
            signing_hand=cfg.hand_tracking.signing_hand,
            mirror_preview=cfg.camera.mirror_preview,
            invert_mediapipe_handedness_for_mirrored=cfg.hand_tracking.invert_mediapipe_handedness_for_mirrored,
        )
        tracker.cfg = new_handed
        tracker.hand_loss_grace_ms = float(cfg.hand_tracking.hand_loss_grace_ms)
        orchestrator.static_confidence_threshold = float(cfg.recognition.static_confidence_threshold)
        orchestrator.dynamic_confidence_threshold = float(cfg.recognition.dynamic_confidence_threshold)
        orchestrator.dynamic_cooldown_ms = float(cfg.recognition.dynamic_cooldown_ms)
        orchestrator.motion_detector.motion_threshold = float(cfg.recognition.dynamic_motion_threshold)
        state_machine.dwell_duration_ms = float(cfg.recognition.dwell_duration_ms)
        state_machine.static_confidence_threshold = float(cfg.recognition.static_confidence_threshold)
        state_machine.release_threshold = float(cfg.recognition.release_threshold)
        state_machine.transition_cosine_threshold = float(cfg.recognition.transition_cosine_threshold)
        return new_handed

    @staticmethod
    def _configure_capture(cap: cv2.VideoCapture, cfg: AppConfig) -> None:
        # On Windows DirectShow, set dimensions BEFORE FOURCC so WIDTH/HEIGHT doesn't reset MJPG back to YUY2.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.frame_height)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, cfg.camera.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    @staticmethod
    def _encode_preview_jpeg(frame_bgr, max_width: int = 480, quality: int = 75) -> bytes | None:
        h, w = frame_bgr.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            resized = cv2.resize(frame_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    def _run_loop(self) -> None:
        with self._cfg_lock:
            cfg = self.config

        cap: cv2.VideoCapture | None = None
        detector: HandDetector | None = None
        try:
            detector, handed_cfg, tracker, orchestrator, state_machine = self._build_runtime_components(cfg)
            cap = self._capture_factory(cfg.camera.device_index)
            if not cap or not cap.isOpened():
                err = f"Unable to open webcam device index {cfg.camera.device_index}."
                logger.error(err)
                self.buffer.publish(empty_snapshot(worker_status="ERROR", worker_error=err))
                return

            self._configure_capture(cap, cfg)
            logger.info("Webcam opened (device=%s, %sx%s).", cfg.camera.device_index, cfg.camera.frame_width, cfg.camera.frame_height)

            fps_ema = 0.0
            prev_loop_t = time.perf_counter()
            last_mp_ts_ms = 0
            last_jpeg_t = 0.0
            cached_jpeg: bytes | None = None
            consecutive_failures = 0
            target_frame_sec = 1.0 / max(int(cfg.camera.target_fps), 15)

            with high_resolution_timer():
                while not self._stop_event.is_set():
                    cycle_start = time.perf_counter()
                    with self._cfg_lock:
                        cfg = self.config
                        recog_enabled = self._recognition_enabled

                    handed_cfg = self._apply_live_settings(cfg, tracker, orchestrator, state_machine)

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        consecutive_failures += 1
                        if consecutive_failures >= 15:
                            logger.warning("Camera read failed %d times; attempting reopen...", consecutive_failures)
                            self.buffer.publish(empty_snapshot(worker_status="RECONNECTING", worker_error="Reconnecting to webcam..."))
                            cap.release()
                            time.sleep(0.3)
                            cap = self._capture_factory(cfg.camera.device_index)
                            consecutive_failures = 0
                            if not cap or not cap.isOpened():
                                self.buffer.publish(empty_snapshot(worker_status="ERROR", worker_error="Webcam disconnected."))
                                break
                            self._configure_capture(cap, cfg)
                        else:
                            time.sleep(0.004)
                        continue

                    consecutive_failures = 0
                    t_start = time.perf_counter()
                    now_ms = t_start * 1000.0
                    mp_ts_ms = max(last_mp_ts_ms + 1, int(now_ms))
                    last_mp_ts_ms = mp_ts_ms

                    if cfg.camera.mirror_preview:
                        frame = cv2.flip(frame, 1)

                    det_frame = (
                        cv2.resize(
                            frame,
                            (640, int(round(frame.shape[0] * (640.0 / frame.shape[1])))),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        if frame.shape[1] > 640
                        else frame
                    )
                    t_lm0 = time.perf_counter()
                    detections = detector.detect_bgr(det_frame, timestamp_ms=mp_ts_ms)
                    landmark_ms = (time.perf_counter() - t_lm0) * 1000.0

                    tracked = tracker.update(detections, timestamp_ms=now_ms)

                    if recog_enabled:
                        decision = orchestrator.process(tracked, timestamp_ms=now_ms)
                        step = state_machine.update(decision, timestamp_ms=now_ms)
                        if step.committed_letter is not None:
                            self._commit_seq += 1
                            self.text_manager.append_letter(step.committed_letter, commit_token=self._commit_seq)
                            if step.committed_source == "dynamic":
                                orchestrator.mark_dynamic_committed(now_ms)
                    else:
                        decision = None
                        step = None

                    annotated_bgr = draw_hands_overlay(
                        frame,
                        detections,
                        tracked.selected_hand,
                        handed_cfg,
                        selected_index=tracked.selected_index,
                        fast_mode=True,
                    )
                    frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                    # Encode lightweight JPEG preview at ~25 Hz so Streamlit web preview stays smooth
                    if (t_start - last_jpeg_t) >= 0.038 or cached_jpeg is None:
                        cached_jpeg = self._encode_preview_jpeg(annotated_bgr)
                        last_jpeg_t = t_start

                    t_end = time.perf_counter()
                    e2e_ms = (t_end - t_start) * 1000.0
                    dt_loop = max(t_end - prev_loop_t, 1e-4)
                    prev_loop_t = t_end
                    inst_fps = 1.0 / dt_loop
                    fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                    snap = RecognitionSnapshot(
                        frame_rgb=frame_rgb,
                        preview_jpeg=cached_jpeg,
                        raw_landmarks=tracked.selected_hand.landmarks.copy() if tracked.selected_hand else None,
                        raw_handedness=tracked.selected_physical_handedness,
                        num_hands_detected=tracked.num_hands_detected,
                        tracking_status=tracked.status,
                        candidate_label=step.candidate_label if step else None,
                        confidence=decision.confidence if decision else 0.0,
                        prediction_source=decision.source if decision else "uncertain",
                        commitment_state=step.state.value if step else "PAUSED",
                        dwell_progress=step.dwell_progress if step else 0.0,
                        status_message=step.status_message if step else f"Tracking: {tracked.status}",
                        fps=fps_ema,
                        landmark_ms=landmark_ms,
                        feature_ms=decision.feature_ms if decision else 0.0,
                        inference_ms=decision.total_inference_ms if decision else 0.0,
                        e2e_ms=e2e_ms,
                        timestamp_ms=now_ms,
                        worker_status="RUNNING",
                        worker_error=None,
                    )
                    self.buffer.publish(snap, detections)

                    # Cooperative 1ms yield for Tornado; include cap.read() wait in cycle time to prevent double-sleeping
                    cycle_elapsed = time.perf_counter() - cycle_start
                    sleep_sec = max(0.001, target_frame_sec - cycle_elapsed - 0.002)
                    time.sleep(min(sleep_sec, 0.030))
        except Exception as exc:
            logger.exception("Unhandled camera worker error: %s", exc)
            self.buffer.publish(empty_snapshot(worker_status="ERROR", worker_error=str(exc)))
        finally:
            if cap is not None:
                cap.release()
            if detector is not None:
                detector.close()
            logger.info("Camera worker released webcam and MediaPipe resources.")
