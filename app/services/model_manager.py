"""Model asset discovery, manifest validation, and feature-compatibility checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.feature_extraction.feature_pipeline import FeatureConfig, FeaturePipeline


class ModelCompatibilityError(RuntimeError):
    """Raised when required ONNX/MediaPipe assets are missing or incompatible."""


@dataclass(frozen=True)
class ModelAssets:
    """Validated paths and metadata for runtime inference."""

    models_dir: Path
    hand_landmarker_path: Path
    static_onnx_path: Path
    dynamic_onnx_path: Path
    static_labels: list[str]
    dynamic_labels: list[str]
    model_version: str
    feature_pipeline_version: str
    manifest: dict[str, Any]


def validate_and_load_model_assets(
    models_dir: Path,
    runtime_feature_config_path: Path | None = None,
) -> ModelAssets:
    """Verify required runtime model files and enforce strict feature_pipeline_version parity."""
    models_dir = Path(models_dir)
    required_files = [
        "hand_landmarker.task",
        "static_classifier.onnx",
        "dynamic_classifier.onnx",
        "labels.json",
        "feature_config.json",
        "model_config.json",
        "model_manifest.json",
    ]
    missing = [name for name in required_files if not (models_dir / name).is_file()]
    if missing:
        raise ModelCompatibilityError(
            f"Missing required model asset(s) in {models_dir}: {', '.join(missing)}"
        )

    manifest = json.loads((models_dir / "model_manifest.json").read_text(encoding="utf-8"))
    labels_data = json.loads((models_dir / "labels.json").read_text(encoding="utf-8"))
    model_feat_cfg = FeatureConfig.from_json(models_dir / "feature_config.json")
    runtime_pipeline = FeaturePipeline(
        FeatureConfig.from_json(runtime_feature_config_path)
        if runtime_feature_config_path
        else None
    )

    manifest_feat_ver = str(manifest.get("feature_pipeline_version", ""))
    if (
        manifest_feat_ver != model_feat_cfg.feature_pipeline_version
        or manifest_feat_ver != runtime_pipeline.version
    ):
        raise ModelCompatibilityError(
            "Incompatible feature pipeline version: "
            f"manifest={manifest_feat_ver!r}, "
            f"model_feature_config={model_feat_cfg.feature_pipeline_version!r}, "
            f"runtime={runtime_pipeline.version!r}."
        )

    static_labels = list(manifest.get("static_labels") or labels_data.get("static_labels", []))
    dynamic_labels = list(manifest.get("dynamic_labels") or labels_data.get("dynamic_labels", []))
    if len(static_labels) != 24 or not {"J", "Z"}.issubset(set(dynamic_labels)):
        raise ModelCompatibilityError(
            f"Unexpected label sets: static={len(static_labels)}, dynamic={dynamic_labels}."
        )

    return ModelAssets(
        models_dir=models_dir,
        hand_landmarker_path=models_dir / "hand_landmarker.task",
        static_onnx_path=models_dir / "static_classifier.onnx",
        dynamic_onnx_path=models_dir / "dynamic_classifier.onnx",
        static_labels=static_labels,
        dynamic_labels=dynamic_labels,
        model_version=str(manifest.get("model_version", "unknown")),
        feature_pipeline_version=manifest_feat_ver,
        manifest=manifest,
    )
