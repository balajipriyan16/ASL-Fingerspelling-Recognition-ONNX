"""Versioned feature pipeline enforcing strict training/inference parity."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.feature_extraction.geometry_features import extract_static_geometry_features
from app.feature_extraction.landmark_normalizer import normalize_landmarks
from app.feature_extraction.temporal_features import extract_dynamic_sequence_features

DEFAULT_FEATURE_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "feature_config.json"
STATIC_FEATURE_DIM = 97
DYNAMIC_FEATURE_DIM = 90


@dataclass(frozen=True)
class FeatureConfig:
    """Loaded versioned feature configuration."""

    feature_pipeline_version: str
    num_landmarks: int
    landmark_dims: int
    mirror_left_hand_to_canonical: bool
    min_scale_epsilon: float
    dynamic_sequence_length: int

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_FEATURE_CONFIG_PATH) -> FeatureConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_pipeline_version=str(data["feature_pipeline_version"]),
            num_landmarks=int(data["num_landmarks"]),
            landmark_dims=int(data["landmark_dims"]),
            mirror_left_hand_to_canonical=bool(data["mirror_left_hand_to_canonical"]),
            min_scale_epsilon=float(data["min_scale_epsilon"]),
            dynamic_sequence_length=int(data["dynamic_sequence_length"]),
        )


class FeaturePipeline:
    """Shared feature extraction interface used identically in training and live inference."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig.from_json()

    @property
    def version(self) -> str:
        return self.config.feature_pipeline_version

    @property
    def static_dim(self) -> int:
        return STATIC_FEATURE_DIM

    @property
    def dynamic_dim(self) -> int:
        return DYNAMIC_FEATURE_DIM

    @property
    def dynamic_seq_len(self) -> int:
        return self.config.dynamic_sequence_length

    def extract_static(self, landmarks: np.ndarray, handedness: str = "Right") -> np.ndarray:
        """Return (97,) float32 static feature vector."""
        norm_hand = normalize_landmarks(
            landmarks,
            handedness=handedness,
            mirror_left_to_right=self.config.mirror_left_hand_to_canonical,
            min_scale_epsilon=self.config.min_scale_epsilon,
        )
        feat = extract_static_geometry_features(norm_hand.landmarks)
        if feat.shape != (STATIC_FEATURE_DIM,):
            raise AssertionError(f"Expected {STATIC_FEATURE_DIM} features, got {feat.shape}")
        return feat

    def extract_dynamic(
        self,
        landmarks_seq: np.ndarray,
        handedness: str = "Right",
        timestamps_ms: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return (dynamic_seq_len, 90) float32 temporal feature matrix."""
        seq = extract_dynamic_sequence_features(
            landmarks_seq,
            handedness=handedness,
            mirror_left_to_right=self.config.mirror_left_hand_to_canonical,
            target_length=self.config.dynamic_sequence_length,
            timestamps_ms=timestamps_ms,
            min_scale_epsilon=self.config.min_scale_epsilon,
        )
        expected = (self.config.dynamic_sequence_length, DYNAMIC_FEATURE_DIM)
        if seq.shape != expected:
            raise AssertionError(f"Expected {expected}, got {seq.shape}")
        return seq

    def schema_summary(self) -> dict[str, Any]:
        """Return metadata for manifest compatibility checks."""
        return {
            "feature_pipeline_version": self.version,
            "static_feature_dim": self.static_dim,
            "dynamic_sequence_length": self.dynamic_seq_len,
            "dynamic_feature_dim": self.dynamic_dim,
            "mirror_left_hand_to_canonical": self.config.mirror_left_hand_to_canonical,
        }
