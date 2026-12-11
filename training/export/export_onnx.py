"""Export validated PyTorch Static MLP and Dynamic GRU checkpoints to ONNX with parity checks."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from training.dynamic_model.gru import DynamicModelConfig, build_dynamic_model
from training.static_model.mlp import StaticMLP, StaticMLPConfig


def _backup_if_exists(target: Path, backup_dir: Path) -> None:
    if target.is_file():
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup_dir / target.name)


def export_and_verify_onnx(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    input_name: str,
    output_name: str,
    dynamic_axes: dict[str, dict[int, str]],
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export PyTorch model to ONNX, validate graph, and check PyTorch vs ONNX Runtime parity."""
    model = model.cpu().eval()
    tmp_path = onnx_path.with_suffix(".onnx.tmp")

    torch.onnx.export(
        model,
        dummy_input,
        str(tmp_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    onnx_model = onnx.load(str(tmp_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(tmp_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    test_np = rng.normal(0.0, 0.5, size=tuple(dummy_input.shape)).astype(np.float32)

    with torch.no_grad():
        torch_out = model(torch.from_numpy(test_np)).numpy()
    ort_out = session.run([output_name], {input_name: test_np})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_abs_diff > atol:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ONNX numerical parity check failed for {onnx_path.name}: max_abs_diff={max_abs_diff} > atol={atol}."
        )

    tmp_path.replace(onnx_path)
    return {
        "onnx_file": onnx_path.name,
        "input_name": input_name,
        "output_name": output_name,
        "input_shape": list(dummy_input.shape),
        "max_abs_diff_vs_pytorch": max_abs_diff,
        "tolerance": atol,
        "ort_providers_tested": ["CPUExecutionProvider"],
        "verified": True,
    }


def export_models(
    static_ckpt_path: Path,
    dynamic_ckpt_path: Path,
    models_dir: Path,
    feature_config_path: Path,
    labels_path: Path,
    model_version: str = "1.0.0",
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = models_dir / "rollback_backup"

    static_ckpt = torch.load(static_ckpt_path, map_location="cpu", weights_only=False)
    dynamic_ckpt = torch.load(dynamic_ckpt_path, map_location="cpu", weights_only=False)

    static_feat_ver = static_ckpt["feature_pipeline_version"]
    dynamic_feat_ver = dynamic_ckpt["feature_pipeline_version"]
    feature_cfg = json.loads(feature_config_path.read_text(encoding="utf-8"))
    if static_feat_ver != feature_cfg["feature_pipeline_version"] or dynamic_feat_ver != feature_cfg["feature_pipeline_version"]:
        raise ValueError(
            f"Feature version mismatch between checkpoints ({static_feat_ver}, {dynamic_feat_ver}) "
            f"and {feature_config_path} ({feature_cfg['feature_pipeline_version']})."
        )

    s_raw = static_ckpt["model_config"]
    static_cfg = StaticMLPConfig(
        input_dim=int(s_raw["input_dim"]),
        num_classes=int(s_raw["num_classes"]),
        hidden_dims=tuple(int(x) for x in s_raw["hidden_dims"]),
        dropout=float(s_raw["dropout"]),
        use_batchnorm=bool(s_raw["use_batchnorm"]),
    )
    static_model = StaticMLP(static_cfg)
    static_model.load_state_dict(static_ckpt["model_state_dict"])

    d_cfg = DynamicModelConfig(**dynamic_ckpt["model_config"])
    dynamic_model = build_dynamic_model(d_cfg)
    dynamic_model.load_state_dict(dynamic_ckpt["model_state_dict"])

    static_onnx = models_dir / "static_classifier.onnx"
    dynamic_onnx = models_dir / "dynamic_classifier.onnx"
    _backup_if_exists(static_onnx, backup_dir)
    _backup_if_exists(dynamic_onnx, backup_dir)

    static_report = export_and_verify_onnx(
        static_model,
        torch.randn(1, static_cfg.input_dim, dtype=torch.float32),
        static_onnx,
        input_name="static_features",
        output_name="logits",
        dynamic_axes={"static_features": {0: "batch"}, "logits": {0: "batch"}},
    )
    dynamic_report = export_and_verify_onnx(
        dynamic_model,
        torch.randn(1, d_cfg.sequence_length, d_cfg.input_dim, dtype=torch.float32),
        dynamic_onnx,
        input_name="dynamic_sequence",
        output_name="logits",
        dynamic_axes={"dynamic_sequence": {0: "batch"}, "logits": {0: "batch"}},
    )

    shutil.copy2(feature_config_path, models_dir / "feature_config.json")
    shutil.copy2(labels_path, models_dir / "labels.json")

    model_config_payload = {
        "static_model": static_cfg.to_dict(),
        "dynamic_model": d_cfg.to_dict(),
    }
    (models_dir / "model_config.json").write_text(
        json.dumps(model_config_payload, indent=2), encoding="utf-8"
    )

    manifest = {
        "model_version": model_version,
        "export_date_utc": dt.datetime.now(dt.UTC).isoformat(),
        "feature_pipeline_version": feature_cfg["feature_pipeline_version"],
        "static_labels": static_ckpt["labels"],
        "dynamic_labels": dynamic_ckpt["labels"],
        "static_dataset_version": static_ckpt.get("dataset_version", "1.0.0"),
        "dynamic_dataset_version": dynamic_ckpt.get("dataset_version", "1.0.0"),
        "validation_metrics": {
            "static_val_acc": static_ckpt.get("best_val_acc"),
            "dynamic_val_acc": dynamic_ckpt.get("best_val_acc"),
        },
        "export_verification": {
            "static": static_report,
            "dynamic": dynamic_report,
        },
        "runtime_requirements": {
            "onnxruntime_provider": "CPUExecutionProvider",
            "requires_pytorch": False,
        },
    }
    manifest_path = models_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained PyTorch models to ONNX.")
    parser.add_argument("--static-ckpt", type=Path, default=Path("training/checkpoints/static/best_static_mlp.pt"))
    parser.add_argument("--dynamic-ckpt", type=Path, default=Path("training/checkpoints/dynamic/best_dynamic_gru.pt"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--feature-config", type=Path, default=Path("configs/feature_config.json"))
    parser.add_argument("--labels", type=Path, default=Path("configs/labels.json"))
    parser.add_argument("--model-version", type=str, default="1.0.0")
    args = parser.parse_args()

    manifest = export_models(
        args.static_ckpt,
        args.dynamic_ckpt,
        args.models_dir,
        args.feature_config,
        args.labels,
        args.model_version,
    )
    print(f"ONNX export verified and manifest written to {manifest}")


if __name__ == "__main__":
    main()
