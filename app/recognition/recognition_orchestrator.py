"""Orchestrates static MLP and motion-gated dynamic GRU recognition per frame."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from app.feature_extraction.feature_pipeline import FeaturePipeline
from app.feature_extraction.landmark_normalizer import InvalidLandmarkError
from app.hand_tracking.hand_tracker import TrackedHandState
from app.recognition.dynamic_classifier import DynamicONNXClassifier
from app.recognition.motion_detector import MotionDetector, MotionStatus
from app.recognition.static_classifier import ClassificationResult, StaticONNXClassifier
from app.recognition.temporal_stabilizer import ProbabilitySmoother


@dataclass(frozen=True)
class OrchestratorDecision:
    """Single-frame recognition output fed into the commitment state machine."""

    tracking_status: str
    candidate_label: str | None
    confidence: float
    source: str  # 'static', 'dynamic', or 'uncertain'
    status_message: str
    static_features: np.ndarray | None
    static_result: ClassificationResult | None
    dynamic_result: ClassificationResult | None
    motion_status: MotionStatus | None
    feature_ms: float
    total_inference_ms: float


def _has_dynamic_handshape_clue(landmarks: np.ndarray, label: str) -> bool:
    """Sanity check ASL handshape for dynamic J (pinky extended) and Z (index extended)."""
    lm = np.asarray(landmarks, dtype=np.float32)
    wrist = lm[0]
    palm = max(float(np.linalg.norm(lm[9] - wrist)), 1e-4)
    index_ext = float(np.linalg.norm(lm[8] - wrist)) / palm
    middle_ext = float(np.linalg.norm(lm[12] - wrist)) / palm
    pinky_ext = float(np.linalg.norm(lm[20] - wrist)) / palm

    if label == "J":
        # Pinky should be meaningfully extended relative to middle finger
        return pinky_ext >= 1.10 and pinky_ext > (middle_ext + 0.10)
    if label == "Z":
        # Index finger should be extended relative to middle/pinky
        return index_ext >= 1.25 and index_ext > (middle_ext + 0.15)
    return False


def calibrate_tn_fist_probabilities(
    static_res: ClassificationResult,
    static_features: np.ndarray,
) -> ClassificationResult:
    """Resolve close 'T' vs 'N' ties without overriding confident 'N' predictions."""
    if static_res.label not in {"N", "T"}:
        return static_res
    probs = dict(static_res.probabilities)
    p_t = probs.get("T", 0.0)
    p_n = probs.get("N", 0.0)
    if (p_t + p_n) < 0.45 or static_features.shape[0] < 60:
        return static_res

    pts = np.zeros((21, 3), dtype=np.float32)
    pts[1:, :] = static_features[:60].reshape(20, 3)
    tt, im, ip, mp, rp, pm = pts[4], pts[5], pts[6], pts[10], pts[14], pts[17]

    pf_raw = pts[9]
    pf_norm = float(np.linalg.norm(pf_raw))
    if pf_norm < 1e-6:
        return static_res
    pf = pf_raw / pf_norm

    across_raw = pm - im
    across_orth = across_raw - float(np.dot(across_raw, pf)) * pf
    ac_norm = float(np.linalg.norm(across_orth))
    if ac_norm < 1e-6:
        return static_res
    au = across_orth / ac_norm

    rel_mid = float(np.dot(tt - mp, au))
    diff_idx_ring = float(np.linalg.norm(tt - ip) - np.linalg.norm(tt - rp))
    elev_idx = float(np.dot(tt - ip, pf))

    # Only adjust borderline N/T ties so real N signs are never hijacked
    if static_res.label == "N" and rel_mid < -0.10 and diff_idx_ring < -0.14 and elev_idx > -0.20 and p_n < 0.80:
        shift = p_n * 0.65
        probs["T"] = p_t + shift
        probs["N"] = p_n - shift
    elif static_res.label == "T" and rel_mid > 0.12 and diff_idx_ring > 0.10 and p_t < 0.80:
        shift = p_t * 0.55
        probs["N"] = p_n + shift
        probs["T"] = p_t - shift
    else:
        return static_res

    best_lbl = max(probs.items(), key=lambda kv: kv[1])[0]
    return ClassificationResult(
        label=best_lbl,
        confidence=float(probs[best_lbl]),
        probabilities=probs,
        inference_ms=static_res.inference_ms,
        source=static_res.source,
    )


class RecognitionOrchestrator:
    """Coordinates feature extraction, static MLP, motion gating, and dynamic GRU."""

    def __init__(
        self,
        feature_pipeline: FeaturePipeline,
        static_classifier: StaticONNXClassifier,
        dynamic_classifier: DynamicONNXClassifier,
        motion_detector: MotionDetector | None = None,
        static_confidence_threshold: float = 0.68,
        dynamic_confidence_threshold: float = 0.88,
        dynamic_cooldown_ms: float = 850.0,
    ) -> None:
        self.feature_pipeline = feature_pipeline
        self.static_classifier = static_classifier
        self.dynamic_classifier = dynamic_classifier
        self.motion_detector = motion_detector or MotionDetector(
            window_size=feature_pipeline.dynamic_seq_len
        )
        self.static_confidence_threshold = float(static_confidence_threshold)
        self.dynamic_confidence_threshold = float(dynamic_confidence_threshold)
        self.dynamic_cooldown_ms = float(dynamic_cooldown_ms)
        self._last_dynamic_trigger_ms: float = -1e9
        self._prob_smoother = ProbabilitySmoother(alpha=0.55)

    def reset(self) -> None:
        self.motion_detector.reset()
        self._prob_smoother.reset()

    def mark_dynamic_committed(self, timestamp_ms: float) -> None:
        self._last_dynamic_trigger_ms = float(timestamp_ms)
        self.motion_detector.reset()
        self._prob_smoother.reset()

    def process(self, tracked: TrackedHandState, timestamp_ms: float) -> OrchestratorDecision:
        if tracked.status != "TRACKING" or tracked.selected_hand is None:
            if tracked.status in {"PROLONGED_LOSS", "NO_HAND", "WRONG_HAND_ONLY"}:
                self.motion_detector.reset()
                self._prob_smoother.reset()
            msg_map = {
                "GRACE_LOST": "Selected hand temporarily lost (grace period)...",
                "PROLONGED_LOSS": "Selected hand lost; recognition paused.",
                "WRONG_HAND_ONLY": "Non-signing hand detected; switch to configured signing hand.",
                "NO_HAND": "No hand detected.",
            }
            return OrchestratorDecision(
                tracking_status=tracked.status,
                candidate_label=None,
                confidence=0.0,
                source="uncertain",
                status_message=msg_map.get(tracked.status, "Waiting for signing hand..."),
                static_features=None,
                static_result=None,
                dynamic_result=None,
                motion_status=None,
                feature_ms=0.0,
                total_inference_ms=0.0,
            )

        hand = tracked.selected_hand
        t_feat_start = time.perf_counter()
        try:
            static_feat = self.feature_pipeline.extract_static(hand.landmarks, handedness=hand.handedness)
        except InvalidLandmarkError as exc:
            return OrchestratorDecision(
                tracking_status="TRACKING",
                candidate_label=None,
                confidence=0.0,
                source="uncertain",
                status_message=f"Invalid landmarks ignored: {exc}",
                static_features=None,
                static_result=None,
                dynamic_result=None,
                motion_status=None,
                feature_ms=0.0,
                total_inference_ms=0.0,
            )

        motion_status = self.motion_detector.push(
            hand.landmarks,
            handedness=hand.handedness,
            timestamp_ms=timestamp_ms,
        )
        feature_ms = (time.perf_counter() - t_feat_start) * 1000.0

        raw_static_res = self.static_classifier.predict(static_feat)
        cal_static_res = calibrate_tn_fist_probabilities(raw_static_res, static_feat)
        smooth_lbl, smooth_conf, smooth_probs = self._prob_smoother.update(cal_static_res.probabilities)
        static_res = ClassificationResult(
            label=smooth_lbl,
            confidence=smooth_conf,
            probabilities=smooth_probs,
            inference_ms=raw_static_res.inference_ms,
            source="static",
        )
        total_inf_ms = static_res.inference_ms
        dynamic_res: ClassificationResult | None = None

        in_cooldown = (timestamp_ms - self._last_dynamic_trigger_ms) < self.dynamic_cooldown_ms
        if motion_status.has_completed_stroke and not in_cooldown:
            seq_raw, ts_arr, dom_hand = self.motion_detector.get_sequence()
            try:
                dyn_feat = self.feature_pipeline.extract_dynamic(
                    seq_raw, handedness=dom_hand, timestamps_ms=ts_arr
                )
                dynamic_res = self.dynamic_classifier.predict(dyn_feat)
                total_inf_ms += dynamic_res.inference_ms
            except InvalidLandmarkError:
                dynamic_res = None

        # 1. Dynamic J / Z only if GRU predicts J or Z (not NONE) above threshold + handshape clue
        if (
            dynamic_res is not None
            and dynamic_res.label in {"J", "Z"}
            and dynamic_res.confidence >= self.dynamic_confidence_threshold
            and _has_dynamic_handshape_clue(hand.landmarks, dynamic_res.label)
        ):
            return OrchestratorDecision(
                tracking_status="TRACKING",
                candidate_label=dynamic_res.label,
                confidence=dynamic_res.confidence,
                source="dynamic",
                status_message=f"Dynamic gesture: {dynamic_res.label} ({dynamic_res.confidence:.0%})",
                static_features=static_feat,
                static_result=static_res,
                dynamic_result=dynamic_res,
                motion_status=motion_status,
                feature_ms=feature_ms,
                total_inference_ms=total_inf_ms,
            )

        # 2. Rapid sweeping transition: pause static prediction briefly until hand settles
        if motion_status.is_moving:
            return OrchestratorDecision(
                tracking_status="TRACKING",
                candidate_label=None,
                confidence=0.0,
                source="uncertain",
                status_message="Hand moving — settle hand to sign static letter...",
                static_features=static_feat,
                static_result=static_res,
                dynamic_result=dynamic_res,
                motion_status=motion_status,
                feature_ms=feature_ms,
                total_inference_ms=total_inf_ms,
            )

        # 3. Static pose candidate
        if static_res.confidence >= self.static_confidence_threshold:
            return OrchestratorDecision(
                tracking_status="TRACKING",
                candidate_label=static_res.label,
                confidence=static_res.confidence,
                source="static",
                status_message=f"Static pose: {static_res.label} ({static_res.confidence:.0%})",
                static_features=static_feat,
                static_result=static_res,
                dynamic_result=dynamic_res,
                motion_status=motion_status,
                feature_ms=feature_ms,
                total_inference_ms=total_inf_ms,
            )

        return OrchestratorDecision(
            tracking_status="TRACKING",
            candidate_label=None,
            confidence=static_res.confidence,
            source="uncertain",
            status_message=f"Low confidence ({static_res.label} {static_res.confidence:.0%})",
            static_features=static_feat,
            static_result=static_res,
            dynamic_result=dynamic_res,
            motion_status=motion_status,
            feature_ms=feature_ms,
            total_inference_ms=total_inf_ms,
        )
