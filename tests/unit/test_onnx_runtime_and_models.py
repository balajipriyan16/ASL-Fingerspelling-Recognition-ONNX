"""Tests for ONNX Runtime CPU models, manifest validation, and motion-gated orchestrator."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from app.feature_extraction.feature_pipeline import FeaturePipeline
from app.hand_tracking.hand_detector import DetectedHand
from app.hand_tracking.hand_tracker import TrackedHandState
from app.recognition.dynamic_classifier import DynamicONNXClassifier
from app.recognition.motion_detector import MotionDetector
from app.recognition.recognition_orchestrator import RecognitionOrchestrator
from app.recognition.static_classifier import StaticONNXClassifier
from app.services.model_manager import ModelCompatibilityError, validate_and_load_model_assets

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"


def test_model_manifest_validation_and_mismatch_rejection(tmp_path: Path) -> None:
    assets = validate_and_load_model_assets(MODELS_DIR)
    assert assets.model_version == "1.0.0"
    assert assets.feature_pipeline_version == "1.0.0"
    assert len(assets.static_labels) == 24
    assert {"J", "Z"}.issubset(set(assets.dynamic_labels))

    # Missing file fails explicitly
    with pytest.raises(ModelCompatibilityError):
        validate_and_load_model_assets(tmp_path)

    # Mismatched feature_pipeline_version fails explicitly
    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir()
    for f in (
        "hand_landmarker.task",
        "static_classifier.onnx",
        "dynamic_classifier.onnx",
        "labels.json",
        "feature_config.json",
        "model_config.json",
        "model_manifest.json",
    ):
        shutil.copy2(MODELS_DIR / f, bad_dir / f)

    manifest = json.loads((bad_dir / "model_manifest.json").read_text(encoding="utf-8"))
    manifest["feature_pipeline_version"] = "99.0.0"
    (bad_dir / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ModelCompatibilityError):
        validate_and_load_model_assets(bad_dir)


def test_onnx_classifiers_inference_and_shape_validation() -> None:
    assets = validate_and_load_model_assets(MODELS_DIR)
    static_clf = StaticONNXClassifier(assets.static_onnx_path, assets.static_labels)
    dynamic_clf = DynamicONNXClassifier(assets.dynamic_onnx_path, assets.dynamic_labels)

    s_res = static_clf.predict(np.zeros(97, dtype=np.float32))
    assert s_res.label in assets.static_labels
    assert np.isclose(sum(s_res.probabilities.values()), 1.0, atol=1e-4)

    d_res = dynamic_clf.predict(np.zeros((25, 90), dtype=np.float32))
    assert d_res.label in assets.dynamic_labels
    assert np.isclose(sum(d_res.probabilities.values()), 1.0, atol=1e-4)

    with pytest.raises(ValueError):
        static_clf.predict(np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError):
        dynamic_clf.predict(np.zeros((10, 90), dtype=np.float32))


def test_orchestrator_uses_actual_test_samples_and_gates_motion() -> None:
    assets = validate_and_load_model_assets(MODELS_DIR)
    pipeline = FeaturePipeline()
    static_clf = StaticONNXClassifier(assets.static_onnx_path, assets.static_labels)
    dynamic_clf = DynamicONNXClassifier(assets.dynamic_onnx_path, assets.dynamic_labels)
    motion_det = MotionDetector(window_size=25, motion_threshold=0.035)
    orch = RecognitionOrchestrator(pipeline, static_clf, dynamic_clf, motion_det)

    # Real synthetic hand held steady -> dynamic GRU should NOT fire
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[5] = [-0.05, -0.15, 0.0]
    pts[9] = [0.0, -0.2, 0.0]
    pts[17] = [0.06, -0.15, 0.0]
    for i in range(1, 21):
        if i not in {5, 9, 17}:
            pts[i] = [0.01 * i, -0.02 * i, 0.0]
    pts += 0.5
    pts[0] = [0.5, 0.5, 0.0]

    tracked = TrackedHandState(
        status="TRACKING",
        selected_hand=DetectedHand(landmarks=pts, handedness="Right", handedness_score=0.99),
        selected_physical_handedness="Right",
        num_hands_detected=1,
        grace_remaining_ms=500.0,
    )

    for k in range(15):
        dec = orch.process(tracked, timestamp_ms=k * 33.0)
        assert dec.dynamic_result is None
        assert dec.source != "dynamic"
