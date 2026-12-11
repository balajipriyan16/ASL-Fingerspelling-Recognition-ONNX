"""Model architecture and PyTorch-to-ONNX parity tests (skips PyTorch checks if running in runtime-only venv)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_static_mlp_forward_and_onnx_export(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from training.export.export_onnx import export_and_verify_onnx
    from training.static_model.mlp import StaticMLP, StaticMLPConfig

    cfg = StaticMLPConfig(input_dim=97, num_classes=24, hidden_dims=(64, 32), dropout=0.0)
    model = StaticMLP(cfg).eval()
    x = torch.randn(4, 97)
    out = model(x)
    assert out.shape == (4, 24)

    report = export_and_verify_onnx(
        model,
        torch.randn(1, 97),
        tmp_path / "static.onnx",
        input_name="static_features",
        output_name="logits",
        dynamic_axes={"static_features": {0: "batch"}, "logits": {0: "batch"}},
    )
    assert report["verified"] is True
    assert onnx.load(str(tmp_path / "static.onnx")) is not None
    sess = ort.InferenceSession(str(tmp_path / "static.onnx"), providers=["CPUExecutionProvider"])
    y = sess.run(["logits"], {"static_features": np.random.randn(2, 97).astype(np.float32)})[0]
    assert y.shape == (2, 24)


def test_dynamic_gru_forward_and_onnx_export(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    from training.dynamic_model.gru import DynamicModelConfig, build_dynamic_model
    from training.export.export_onnx import export_and_verify_onnx

    for arch in ("gru", "lstm", "tcn1d"):
        cfg = DynamicModelConfig(architecture=arch, input_dim=90, sequence_length=25, num_classes=2, hidden_dim=32, num_layers=1, dropout=0.0)
        model = build_dynamic_model(cfg).eval()
        x = torch.randn(3, 25, 90)
        out = model(x)
        assert out.shape == (3, 2)

    gru_cfg = DynamicModelConfig(architecture="gru", input_dim=90, sequence_length=25, num_classes=2, hidden_dim=48, num_layers=2, dropout=0.0)
    gru = build_dynamic_model(gru_cfg).eval()
    report = export_and_verify_onnx(
        gru,
        torch.randn(1, 25, 90),
        tmp_path / "dynamic.onnx",
        input_name="dynamic_sequence",
        output_name="logits",
        dynamic_axes={"dynamic_sequence": {0: "batch"}, "logits": {0: "batch"}},
    )
    assert report["verified"] is True
    sess = ort.InferenceSession(str(tmp_path / "dynamic.onnx"), providers=["CPUExecutionProvider"])
    y = sess.run(["logits"], {"dynamic_sequence": np.random.randn(2, 25, 90).astype(np.float32)})[0]
    assert y.shape == (2, 2)
