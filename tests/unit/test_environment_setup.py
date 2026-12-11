"""Phase 1 smoke tests verifying configuration files and runtime environment."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_labels_config_valid() -> None:
    labels_path = CONFIGS_DIR / "labels.json"
    assert labels_path.is_file(), "configs/labels.json is missing"
    data = json.loads(labels_path.read_text(encoding="utf-8"))

    assert len(data["all_letters"]) == 26
    assert len(data["static_labels"]) == 24
    assert data["dynamic_labels"] == ["J", "Z"]
    assert set(data["static_labels"]) | set(data["dynamic_labels"]) == set(data["all_letters"])
    assert not (set(data["static_labels"]) & set(data["dynamic_labels"]))


def test_feature_config_valid() -> None:
    feature_path = CONFIGS_DIR / "feature_config.json"
    assert feature_path.is_file(), "configs/feature_config.json is missing"
    data = json.loads(feature_path.read_text(encoding="utf-8"))

    assert data["num_landmarks"] == 21
    assert data["landmark_dims"] == 3
    assert data["dynamic_sequence_length"] >= 20
    assert data["feature_pipeline_version"]


def test_default_config_valid() -> None:
    config_path = CONFIGS_DIR / "default_config.json"
    assert config_path.is_file(), "configs/default_config.json is missing"
    data = json.loads(config_path.read_text(encoding="utf-8"))

    assert data["hand_tracking"]["signing_hand"] in {"Left", "Right"}
    assert data["hand_tracking"]["hand_loss_grace_ms"] >= 200
    assert 0.5 <= data["recognition"]["static_confidence_threshold"] <= 0.99
    assert data["nlp_alignment"]["mode"] in {"off", "validate_and_suggest", "auto_align"}


def test_runtime_packages_importable() -> None:
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import pydantic  # noqa: F401
    import rapidfuzz  # noqa: F401
    import streamlit  # noqa: F401
    import symspellpy  # noqa: F401
