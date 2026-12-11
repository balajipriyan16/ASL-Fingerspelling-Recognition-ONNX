"""Exports accepted custom webcam samples into WSL2-ready training bundles."""

from __future__ import annotations

import datetime as dt
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.dataset_collection.sample_review import SampleReviewStore
from app.services.config_manager import get_user_data_dir


@dataclass(frozen=True)
class ExportResult:
    zip_path: Path
    static_count: int
    dynamic_count: int


def export_custom_dataset(
    dataset_root: Path | None = None,
    export_dir: Path | None = None,
    include_pending: bool = True,
) -> ExportResult:
    """Package accepted (and optionally pending) custom samples for offline WSL2 retraining.

    Never automatically triggers retraining or replaces production ONNX models.
    """
    root = Path(dataset_root) if dataset_root else (get_user_data_dir() / "custom_dataset")
    out_dir = Path(export_dir) if export_dir else (root / "exports")
    out_dir.mkdir(parents=True, exist_ok=True)

    store = SampleReviewStore(root)
    allowed_statuses = {"accepted", "pending_review"} if include_pending else {"accepted"}
    samples = [s for s in store.list_samples() if s.status in allowed_statuses]

    static_X, static_labels, static_sessions = [], [], []
    dyn_X, dyn_labels, dyn_sessions = [], [], []

    for s in samples:
        arr = np.load(s.npz_path)
        if s.gesture_type == "static":
            static_X.append(arr["features"].astype(np.float32))
            static_labels.append(s.label)
            static_sessions.append(s.session_id)
        else:
            dyn_X.append(arr["features"].astype(np.float32))
            dyn_labels.append(s.label)
            dyn_sessions.append(s.session_id)

    ts_tag = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    zip_path = out_dir / f"custom_asl_export_{ts_tag}.zip"

    manifest = {
        "exported_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "static_samples": len(static_X),
        "dynamic_samples": len(dyn_X),
        "included_statuses": sorted(allowed_statuses),
    }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("custom_manifest.json", json.dumps(manifest, indent=2))
        if static_X:
            tmp_s = out_dir / f"_tmp_static_{ts_tag}.npz"
            np.savez_compressed(
                tmp_s,
                X=np.stack(static_X, axis=0),
                labels=np.array(static_labels),
                session_ids=np.array(static_sessions),
            )
            zf.write(tmp_s, arcname="custom_static.npz")
            tmp_s.unlink(missing_ok=True)

        if dyn_X:
            tmp_d = out_dir / f"_tmp_dynamic_{ts_tag}.npz"
            np.savez_compressed(
                tmp_d,
                X=np.stack(dyn_X, axis=0),
                labels=np.array(dyn_labels),
                session_ids=np.array(dyn_sessions),
            )
            zf.write(tmp_d, arcname="custom_dynamic.npz")
            tmp_d.unlink(missing_ok=True)

        csv_path = root / "metadata" / "recording_sessions.csv"
        if csv_path.is_file():
            zf.write(csv_path, arcname="recording_sessions.csv")

    return ExportResult(
        zip_path=zip_path,
        static_count=len(static_X),
        dynamic_count=len(dyn_X),
    )
