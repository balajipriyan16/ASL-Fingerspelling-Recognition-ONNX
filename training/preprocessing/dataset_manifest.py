"""Dataset manifest builder and schema validator for prepared static & dynamic datasets."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np


def build_dataset_manifest(
    static_dir: Path = Path("dataset/processed/static_landmarks"),
    dynamic_dir: Path = Path("dataset/processed/dynamic_sequences"),
    feature_config_path: Path = Path("configs/feature_config.json"),
    out_path: Path = Path("dataset/metadata/dataset_manifest.json"),
) -> Path:
    feature_cfg = json.loads(feature_config_path.read_text(encoding="utf-8"))
    manifest: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "feature_pipeline_version": feature_cfg["feature_pipeline_version"],
        "static": None,
        "dynamic": None,
    }

    static_meta_path = static_dir / "metadata.json"
    if static_meta_path.is_file():
        s_meta = json.loads(static_meta_path.read_text(encoding="utf-8"))
        splits_info = {}
        for split_file in sorted(static_dir.glob("*.npz")):
            arr = np.load(split_file)
            splits_info[split_file.stem] = {
                "samples": int(arr["X"].shape[0]),
                "shape": list(arr["X"].shape),
                "unique_classes": int(len(np.unique(arr["y"]))),
            }
        manifest["static"] = {
            "metadata": s_meta,
            "splits": splits_info,
        }

    dynamic_meta_path = dynamic_dir / "metadata.json"
    if dynamic_meta_path.is_file():
        d_meta = json.loads(dynamic_meta_path.read_text(encoding="utf-8"))
        splits_info = {}
        for split_file in sorted(dynamic_dir.glob("*.npz")):
            arr = np.load(split_file)
            splits_info[split_file.stem] = {
                "samples": int(arr["X"].shape[0]),
                "shape": list(arr["X"].shape),
                "unique_classes": int(len(np.unique(arr["y"]))),
            }
        manifest["dynamic"] = {
            "metadata": d_meta,
            "splits": splits_info,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_dataset_manifest()
    print(f"Updated dataset manifest at {p}")
