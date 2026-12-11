"""Validation tests for prepared static and dynamic datasets and dataset_manifest.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dataset_manifest_and_npz_integrity() -> None:
    manifest_path = REPO_ROOT / "dataset" / "metadata" / "dataset_manifest.json"
    assert manifest_path.is_file(), "dataset_manifest.json is missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["feature_pipeline_version"] == "1.0.0"

    # Static 24-class arrays
    static_dir = REPO_ROOT / "dataset" / "processed" / "static_landmarks"
    for split in ("train", "val", "test", "controlled_eval"):
        arr = np.load(static_dir / f"{split}.npz")
        X, y = arr["X"], arr["y"]
        assert X.ndim == 2 and X.shape[1] == 97
        assert X.dtype == np.float32
        assert np.all(np.isfinite(X))
        assert y.ndim == 1 and len(y) == len(X)
        assert int(y.min()) >= 0 and int(y.max()) < 24
        assert len(np.unique(y)) == 24

    # Dynamic 2-class sequences (J, Z)
    dynamic_dir = REPO_ROOT / "dataset" / "processed" / "dynamic_sequences"
    for split in ("train", "val", "test"):
        arr = np.load(dynamic_dir / f"{split}.npz")
        X, y = arr["X"], arr["y"]
        assert X.ndim == 3 and X.shape[1:] == (25, 90)
        assert X.dtype == np.float32
        assert np.all(np.isfinite(X))
        assert y.ndim == 1 and len(y) == len(X)
        assert set(np.unique(y).tolist()) == {0, 1}
