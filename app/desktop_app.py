"""Native OpenCV desktop application for zero-lag real-time ASL fingerspelling."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.camera.camera_worker import CameraRecognitionWorker  # noqa: E402
from app.feature_extraction.feature_pipeline import FeatureConfig, FeaturePipeline  # noqa: E402
from app.hand_tracking.hand_detector import HandDetector  # noqa: E402
from app.hand_tracking.hand_tracker import SigningHandTracker  # noqa: E402
from app.hand_tracking.handedness import HandednessConfig  # noqa: E402
from app.recognition.commitment_state_machine import CommitmentStateMachine  # noqa: E402
from app.recognition.dynamic_classifier import DynamicONNXClassifier  # noqa: E402
from app.recognition.motion_detector import MotionDetector  # noqa: E402
from app.recognition.recognition_orchestrator import RecognitionOrchestrator  # noqa: E402
from app.recognition.static_classifier import StaticONNXClassifier  # noqa: E402
from app.services.config_manager import AppConfig, load_app_config, resolve_app_path  # noqa: E402
from app.services.logging_manager import get_logger, setup_logging  # noqa: E402
from app.services.model_manager import validate_and_load_model_assets  # noqa: E402
from app.speech.speech_worker import get_speech_worker  # noqa: E402
from app.text_builder.nlp_aligner import OfflineNLPAligner  # noqa: E402
from app.text_builder.text_manager import TextManager, TextSnapshot  # noqa: E402
from app.utils.drawing import draw_hands_overlay  # noqa: E402
from app.utils.timing import high_resolution_timer  # noqa: E402

WINDOW_NAME = "ASL Fingerspelling — Native Desktop"
HUD_HEIGHT = 185
DESKTOP_DETECT_MAX_WIDTH = 640


@dataclass(frozen=True)
class _DesktopOverlayState:
    """Latest asynchronous landmark & recognition output shared with the 30 FPS display loop."""

    mirrored: bool
    detections: tuple
    selected_hand: object | None
    selected_index: int | None
    handed_cfg: HandednessConfig
    candidate: str | None
    confidence: float
    state_name: str
    dwell_progress: float
    tracking_status: str
    status_message: str
    landmark_ms: float
    onnx_ms: float


class _AsyncFrameGrabber:
    """Continuously drains webcam frames and wakes consumers via Condition (zero sleep polling)."""

    def __init__(self, cap: cv2.VideoCapture, *, mirror_on: bool = True) -> None:
        self._cap = cap
        self._mirror = bool(mirror_on)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._frame: np.ndarray | None = None
        self._frame_mirrored: bool = bool(mirror_on)
        self._frame_seq: int = 0
        self._thread = threading.Thread(target=self._loop, name="asl-desktop-grabber", daemon=True)
        self._thread.start()

    def set_mirror(self, mirror_on: bool) -> None:
        with self._cond:
            self._mirror = bool(mirror_on)

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._cond:
                    mirror_now = self._mirror
                if mirror_now:
                    frame = cv2.flip(frame, 1)
                with self._cond:
                    self._frame = frame
                    self._frame_mirrored = mirror_now
                    self._frame_seq += 1
                    self._cond.notify_all()
            else:
                time.sleep(0.002)

    def wait_latest(self, last_seq: int, timeout: float = 0.008) -> tuple[int, np.ndarray | None, bool]:
        with self._cond:
            if (self._frame is None or self._frame_seq == last_seq) and not self._stop.is_set() and timeout > 0.0:
                self._cond.wait(timeout=timeout)
            if self._frame is None or self._frame_seq == last_seq:
                return last_seq, None, self._frame_mirrored
            return self._frame_seq, self._frame, self._frame_mirrored

    def read_latest(self, last_seq: int) -> tuple[int, np.ndarray | None]:
        seq, frame, _ = self.wait_latest(last_seq, timeout=0.0)
        return seq, (frame.copy() if frame is not None else None)

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class _AsyncRecognitionWorker:
    """Runs MediaPipe VIDEO tracking + ONNX inference asynchronously so video display never stalls."""

    def __init__(
        self,
        grabber: _AsyncFrameGrabber,
        detector: HandDetector,
        tracker: SigningHandTracker,
        orchestrator: RecognitionOrchestrator,
        state_machine: CommitmentStateMachine,
        text_manager: TextManager,
        handed_cfg: HandednessConfig,
        invert_mirrored_handedness: bool,
    ) -> None:
        self._grabber = grabber
        self._detector = detector
        self._tracker = tracker
        self._orchestrator = orchestrator
        self._state_machine = state_machine
        self._text_manager = text_manager
        self._handed_cfg = handed_cfg
        self._invert_mirrored = bool(invert_mirrored_handedness)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pending_reset: tuple[str, bool] | None = None
        self._expected_mirror = bool(handed_cfg.mirror_preview)
        self._state: _DesktopOverlayState | None = None
        self._commit_seq = 0
        self._last_seq = 0
        self._last_mp_ts = 0
        self._thread = threading.Thread(target=self._loop, name="asl-desktop-ai", daemon=True)
        self._thread.start()

    def request_reset(self, signing_hand: str, mirror_on: bool) -> None:
        with self._lock:
            self._pending_reset = (signing_hand, bool(mirror_on))
            self._expected_mirror = bool(mirror_on)
            self._state = None

    def latest_state(self) -> _DesktopOverlayState | None:
        with self._lock:
            return self._state

    def _apply_pending_reset(self) -> None:
        with self._lock:
            req = self._pending_reset
            self._pending_reset = None
        if req is None:
            return
        signing_hand, mirror_on = req
        self._handed_cfg = HandednessConfig(
            signing_hand=signing_hand,
            mirror_preview=mirror_on,
            invert_mediapipe_handedness_for_mirrored=self._invert_mirrored,
        )
        self._tracker.cfg = self._handed_cfg
        self._tracker.reset()
        self._orchestrator.reset()
        self._state_machine.reset()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._apply_pending_reset()
            seq, frame_ref, frame_mirrored = self._grabber.wait_latest(self._last_seq, timeout=0.05)
            if frame_ref is None:
                continue
            self._last_seq = seq

            with self._lock:
                expected_mirror = self._expected_mirror
            if frame_mirrored != expected_mirror:
                continue

            now_ms = time.perf_counter() * 1000.0
            mp_ts = max(self._last_mp_ts + 1, int(now_ms))
            self._last_mp_ts = mp_ts

            det_frame = _prepare_detection_frame(frame_ref)
            t_lm = time.perf_counter()
            detections = self._detector.detect_bgr(det_frame, timestamp_ms=mp_ts)
            landmark_ms = (time.perf_counter() - t_lm) * 1000.0

            tracked = self._tracker.update(detections, timestamp_ms=now_ms)
            decision = self._orchestrator.process(tracked, timestamp_ms=now_ms)
            step = self._state_machine.update(decision, timestamp_ms=now_ms)
            if step.committed_letter is not None:
                self._commit_seq += 1
                self._text_manager.append_letter(step.committed_letter, commit_token=self._commit_seq)
                if step.committed_source == "dynamic":
                    self._orchestrator.mark_dynamic_committed(now_ms)

            new_state = _DesktopOverlayState(
                mirrored=frame_mirrored,
                detections=tuple(detections),
                selected_hand=tracked.selected_hand,
                selected_index=tracked.selected_index,
                handed_cfg=self._handed_cfg,
                candidate=step.candidate_label,
                confidence=decision.confidence,
                state_name=step.state.value,
                dwell_progress=step.dwell_progress,
                tracking_status=tracked.status,
                status_message=step.status_message,
                landmark_ms=landmark_ms,
                onnx_ms=decision.total_inference_ms,
            )
            with self._lock:
                if self._pending_reset is None and self._expected_mirror == frame_mirrored:
                    self._state = new_state

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def render_desktop_hud(
    annotated_bgr: np.ndarray,
    candidate: str | None,
    confidence: float,
    state_name: str,
    dwell_progress: float,
    tracking_status: str,
    status_message: str,
    signing_hand: str,
    mirror_on: bool,
    fps: float,
    landmark_ms: float,
    onnx_ms: float,
    text_snap: TextSnapshot,
    *,
    out_canvas: np.ndarray | None = None,
    fast_mode: bool = False,
) -> np.ndarray:
    """Compose webcam frame + clean dark telemetry/text HUD panel."""
    h, w = annotated_bgr.shape[:2]
    if out_canvas is not None and out_canvas.shape == (h + HUD_HEIGHT, w, 3):
        canvas = out_canvas
    else:
        canvas = np.empty((h + HUD_HEIGHT, w, 3), dtype=np.uint8)
    canvas[:h, :w] = annotated_bgr
    canvas[h:, :] = (24, 27, 34)
    lt = cv2.LINE_8 if fast_mode else cv2.LINE_AA

    # Top status bar inside HUD
    y0 = h + 28
    cand_txt = f"Candidate: {candidate or '--'} ({confidence:.0%})"
    cv2.putText(canvas, cand_txt, (14, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 230, 140), 2, lt)
    cv2.putText(
        canvas,
        f"State: {state_name} | Hand: {signing_hand} | Mirror: {'ON' if mirror_on else 'OFF'} | FPS: {fps:.1f}",
        (14, y0 + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (205, 214, 224),
        1,
        lt,
    )

    # Dwell progress bar
    bar_x, bar_y, bar_w, bar_h = 14, y0 + 38, max(200, w - 28), 12
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 62, 75), -1)
    fill_w = int(bar_w * max(0.0, min(1.0, dwell_progress)))
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (46, 204, 113), -1)

    # Status + timing line
    cv2.putText(
        canvas,
        f"[{tracking_status}] {status_message} (MP={landmark_ms:.1f}ms, ONNX={onnx_ms:.2f}ms)",
        (14, y0 + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (165, 180, 200),
        1,
        lt,
    )

    # Recognized text & NLP suggestion line
    disp_txt = text_snap.display_text[-48:] if text_snap.display_text else "(waiting for letters...)"
    cv2.putText(
        canvas,
        f"Text: {disp_txt}",
        (14, y0 + 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        lt,
    )

    nlp_msg = ""
    if text_snap.last_word_alignment:
        lw = text_snap.last_word_alignment
        if lw.status == "aligned":
            nlp_msg = f"NLP: '{lw.raw_word}' aligned"
        elif lw.status == "suggestion" and lw.suggestions:
            nlp_msg = f"NLP Suggestion [Tab]: '{lw.raw_word}' -> {lw.suggestions[0]}  ([N] Keep Name)"
        elif lw.status == "unknown":
            nlp_msg = f"NLP: '{lw.raw_word}' (name / custom kept)"

    if nlp_msg:
        cv2.putText(canvas, nlp_msg, (14, y0 + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 210, 90), 1, lt)

    controls_hint = "[Space] Space  [Bksp] Del  [Enter] Finish  [Tab] NLP  [N] Name  [U] Undo  [C] Clear  [S] Speak  [H] Hand  [M] Mirror  [Esc] Quit"
    cv2.putText(canvas, controls_hint, (14, y0 + 152), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 150, 165), 1, lt)
    return canvas


def _show_loading_splash(frame_w: int, frame_h: int, status_text: str) -> None:
    """Display immediate loading feedback before camera & background modules finish initializing."""
    splash = np.full((frame_h + HUD_HEIGHT, frame_w, 3), 24, dtype=np.uint8)
    splash[:frame_h, :] = (16, 19, 25)
    cv2.putText(
        splash,
        "ASL Fingerspelling - Native Desktop",
        (max(20, frame_w // 2 - 220), frame_h // 2 - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (80, 230, 140),
        2,
        cv2.LINE_8,
    )
    cv2.putText(
        splash,
        status_text,
        (max(20, frame_w // 2 - 185), frame_h // 2 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (205, 214, 224),
        1,
        cv2.LINE_8,
    )
    cv2.imshow(WINDOW_NAME, splash)
    cv2.waitKey(1)


def _prepare_detection_frame(frame_bgr: np.ndarray, max_width: int = DESKTOP_DETECT_MAX_WIDTH) -> np.ndarray:
    """Downscale wide frames before MediaPipe RGB conversion & palm detection (normalized coords unchanged)."""
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr
    scale = max_width / float(w)
    return cv2.resize(frame_bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_LINEAR)


def run_desktop_app(device_index: int | None = None) -> int:
    setup_logging()
    logger = get_logger("desktop_app")
    cfg, _ = load_app_config()
    if device_index is not None:
        cfg = AppConfig(**{**cfg.model_dump(), "camera": {**cfg.camera.model_dump(), "device_index": device_index}})

    assets = validate_and_load_model_assets(resolve_app_path(cfg.paths.models_dir))
    _show_loading_splash(cfg.camera.frame_width, cfg.camera.frame_height, "Opening webcam & loading models...")

    feat_pipeline = FeaturePipeline(FeatureConfig.from_json(assets.models_dir / "feature_config.json"))
    text_manager = TextManager(nlp_aligner=None)

    # Initialize slow components (camera DSHOW open, SymSpell NLP, SAPI5 TTS) in parallel
    nlp_holder: dict[str, OfflineNLPAligner | None] = {"nlp": None}
    speech_holder: dict[str, object | None] = {"worker": None}
    cam_holder: dict[str, object | None] = {"cap": None, "done": False}

    def _open_camera_worker() -> None:
        c = CameraRecognitionWorker._default_capture_factory(cfg.camera.device_index)
        if c.isOpened():
            CameraRecognitionWorker._configure_capture(c, cfg)
        cam_holder["cap"] = c
        cam_holder["done"] = True

    def _init_nlp_and_speech_worker() -> None:
        if cfg.nlp_alignment.enabled and cfg.nlp_alignment.mode != "off":
            nlp_obj = OfflineNLPAligner(
                mode=cfg.nlp_alignment.mode,
                max_edit_distance=cfg.nlp_alignment.max_edit_distance,
                asl_confusion_aware=cfg.nlp_alignment.asl_confusion_aware,
                preserve_proper_nouns=cfg.nlp_alignment.preserve_proper_nouns,
                use_online_nlp=cfg.nlp_alignment.use_online_nlp,
            )
            nlp_holder["nlp"] = nlp_obj
            text_manager.set_nlp_aligner(nlp_obj)
        speech_holder["worker"] = get_speech_worker()

    cam_thread = threading.Thread(target=_open_camera_worker, name="asl-cam-opener", daemon=True)
    aux_thread = threading.Thread(target=_init_nlp_and_speech_worker, name="asl-nlp-tts-init", daemon=True)
    cam_thread.start()
    aux_thread.start()

    detector = HandDetector(
        model_path=assets.hand_landmarker_path,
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
    tracker = SigningHandTracker(handed_cfg, hand_loss_grace_ms=cfg.hand_tracking.hand_loss_grace_ms)
    static_clf = StaticONNXClassifier(assets.static_onnx_path, assets.static_labels)
    dynamic_clf = DynamicONNXClassifier(
        assets.dynamic_onnx_path,
        assets.dynamic_labels,
        sequence_length=feat_pipeline.dynamic_seq_len,
        feature_dim=feat_pipeline.dynamic_dim,
    )
    motion_det = MotionDetector(
        window_size=cfg.recognition.dynamic_sequence_length,
        motion_threshold=cfg.recognition.dynamic_motion_threshold,
    )
    orchestrator = RecognitionOrchestrator(
        feat_pipeline,
        static_clf,
        dynamic_clf,
        motion_det,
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

    # Keep splash responsive while waiting for background camera open
    aborted = False
    while not cam_holder["done"]:
        key = cv2.waitKey(15) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            aborted = True
            break

    cap = cam_holder["cap"]  # type: ignore[assignment]
    if aborted or cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        if not aborted:
            logger.error("Desktop app could not open webcam %s.", cfg.camera.device_index)
        detector.close()
        cv2.destroyAllWindows()
        return 0 if aborted else 1

    mirror_on = cfg.camera.mirror_preview
    signing_hand = cfg.hand_tracking.signing_hand
    grabber = _AsyncFrameGrabber(cap, mirror_on=mirror_on)
    recog_worker = _AsyncRecognitionWorker(
        grabber=grabber,
        detector=detector,
        tracker=tracker,
        orchestrator=orchestrator,
        state_machine=state_machine,
        text_manager=text_manager,
        handed_cfg=handed_cfg,
        invert_mirrored_handedness=cfg.hand_tracking.invert_mediapipe_handedness_for_mirrored,
    )
    fps_ema = 0.0
    prev_t = time.perf_counter()
    last_frame_seq = 0
    hud_canvas: np.ndarray | None = None
    last_hud_kwargs: dict | None = None

    def _handle_key(key_code: int) -> bool:
        """Process every OpenCV keypress (even on idle polls) so Space/Backspace/S never drop.

        Returns True when the user requested quit.
        """
        nonlocal signing_hand, mirror_on
        if key_code in (27, ord("q"), ord("Q")):
            return True

        dirty = False
        if key_code == 32:
            dirty = text_manager.insert_space()
        elif key_code in (8, 127):
            dirty = text_manager.backspace()
        elif key_code == 13:
            dirty = text_manager.finish_word() is not None
        elif key_code == 9:
            snap = text_manager.snapshot()
            if snap.last_word_alignment and snap.last_word_alignment.suggestions:
                dirty = text_manager.apply_suggestion_to_last_word(snap.last_word_alignment.suggestions[0])
        elif key_code in (ord("n"), ord("N")):
            snap = text_manager.snapshot()
            active_nlp = nlp_holder.get("nlp")
            if active_nlp is not None and snap.last_word_alignment and snap.last_word_alignment.raw_word:
                active_nlp.add_custom_word(snap.last_word_alignment.raw_word)
                text_manager.set_nlp_aligner(active_nlp)
                dirty = True
        elif key_code in (ord("u"), ord("U")):
            dirty = text_manager.undo()
        elif key_code in (ord("c"), ord("C")):
            text_manager.clear()
            dirty = True
        elif key_code in (ord("s"), ord("S")):
            txt = text_manager.snapshot().display_text.strip()
            sp = speech_holder.get("worker") or get_speech_worker()
            speech_holder["worker"] = sp
            if txt:
                sp.speak_async(
                    txt,
                    voice_id=cfg.speech.voice_id,
                    rate_wpm=cfg.speech.rate_wpm,
                    volume=cfg.speech.volume,
                )
        elif key_code in (ord("h"), ord("H")):
            order = ("Right", "Left", "Auto")
            signing_hand = order[(order.index(signing_hand) + 1) % len(order)] if signing_hand in order else "Auto"
            recog_worker.request_reset(signing_hand=signing_hand, mirror_on=mirror_on)
            dirty = True
        elif key_code in (ord("m"), ord("M")):
            mirror_on = not mirror_on
            grabber.set_mirror(mirror_on)
            recog_worker.request_reset(signing_hand=signing_hand, mirror_on=mirror_on)
            dirty = True

        if dirty and last_hud_kwargs is not None:
            hud_now = render_desktop_hud(
                **{
                    **last_hud_kwargs,
                    "signing_hand": signing_hand,
                    "mirror_on": mirror_on,
                    "text_snap": text_manager.snapshot(),
                },
                out_canvas=hud_canvas,
                fast_mode=True,
            )
            cv2.imshow(WINDOW_NAME, hud_now)
        return False

    try:
        with high_resolution_timer():
            while True:
                new_seq, frame_ref, frame_mirrored = grabber.wait_latest(last_frame_seq, timeout=0.006)
                if frame_ref is None:
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and _handle_key(key):
                        break
                    continue
                last_frame_seq = new_seq

                render_frame = frame_ref.copy()
                ov = recog_worker.latest_state()
                if ov is not None and ov.mirrored == frame_mirrored:
                    annotated = draw_hands_overlay(
                        render_frame,
                        list(ov.detections),
                        ov.selected_hand,  # type: ignore[arg-type]
                        ov.handed_cfg,
                        selected_index=ov.selected_index,
                        copy=False,
                        fast_mode=True,
                    )
                    cand = ov.candidate
                    conf = ov.confidence
                    st_name = ov.state_name
                    dwell = ov.dwell_progress
                    tr_status = ov.tracking_status
                    st_msg = ov.status_message
                    lm_ms = ov.landmark_ms
                    onx_ms = ov.onnx_ms
                else:
                    annotated = render_frame
                    cand = None
                    conf = 0.0
                    st_name = "WAITING"
                    dwell = 0.0
                    tr_status = "NO_HAND"
                    st_msg = "Initializing hand tracking..."
                    lm_ms = 0.0
                    onx_ms = 0.0

                t1 = time.perf_counter()
                dt_loop = max(t1 - prev_t, 1e-4)
                prev_t = t1
                inst_fps = min(1.0 / dt_loop, 120.0)
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                fh, fw = annotated.shape[:2]
                if hud_canvas is None or hud_canvas.shape != (fh + HUD_HEIGHT, fw, 3):
                    hud_canvas = np.empty((fh + HUD_HEIGHT, fw, 3), dtype=np.uint8)

                last_hud_kwargs = {
                    "annotated_bgr": annotated,
                    "candidate": cand,
                    "confidence": conf,
                    "state_name": st_name,
                    "dwell_progress": dwell,
                    "tracking_status": tr_status,
                    "status_message": st_msg,
                    "signing_hand": signing_hand,
                    "mirror_on": mirror_on,
                    "fps": fps_ema,
                    "landmark_ms": lm_ms,
                    "onnx_ms": onx_ms,
                }
                hud = render_desktop_hud(
                    **last_hud_kwargs,
                    text_snap=text_manager.snapshot(),
                    out_canvas=hud_canvas,
                    fast_mode=True,
                )
                cv2.imshow(WINDOW_NAME, hud)

                key = cv2.waitKey(1) & 0xFF
                if key != 255 and _handle_key(key):
                    break
    finally:
        recog_worker.stop()
        grabber.stop()
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
        sp = speech_holder.get("worker")
        if sp is not None:
            sp.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_desktop_app())
