"""Static pose landmark recorder with duplicate-frame and stability guards."""

from __future__ import annotations

import csv
import datetime as dt
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.feature_extraction.feature_pipeline import FeaturePipeline
from app.feature_extraction.landmark_normalizer import InvalidLandmarkError
from app.services.config_manager import get_user_data_dir
from app.services.logging_manager import get_logger

logger = get_logger("static_recorder")


@dataclass(frozen=True)
class SavedStaticSample:
    sample_id: str
    label: str
    file_path: Path
    handedness: str
    session_id: str
    timestamp_utc: str


class StaticSampleRecorder:
    """Captures and persists individual static ASL landmark samples with metadata."""

    def __init__(
        self,
        dataset_root: Path | None = None,
        feature_pipeline: FeaturePipeline | None = None,
        min_novelty_l2: float = 0.015,
    ) -> None:
        self.dataset_root = Path(dataset_root) if dataset_root else (get_user_data_dir() / "custom_dataset")
        self.pipeline = feature_pipeline or FeaturePipeline()
        self.min_novelty_l2 = float(min_novelty_l2)
        self._last_saved_features_by_label: dict[str, np.ndarray] = {}

    def _sessions_csv_path(self) -> Path:
        meta_dir = self.dataset_root / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        return meta_dir / "recording_sessions.csv"

    def _append_session_row(self, row: dict[str, str | int]) -> None:
        csv_path = self._sessions_csv_path()
        fieldnames = [
            "sample_id",
            "label",
            "gesture_type",
            "handedness",
            "session_id",
            "source",
            "timestamp_utc",
            "feature_pipeline_version",
            "sequence_length",
            "status",
            "capture_conditions",
            "file_path",
        ]
        write_header = not csv_path.is_file()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def capture_sample(
        self,
        label: str,
        landmarks: np.ndarray,
        handedness: str,
        session_id: str,
        capture_conditions: str = "webcam_standard",
        enforce_novelty: bool = True,
    ) -> SavedStaticSample:
        clean_lbl = label.strip().upper()
        if len(clean_lbl) != 1 or not clean_lbl.isalpha() or clean_lbl in {"J", "Z"}:
            raise ValueError(f"Static recorder accepts A-I, K-Y only; got {label!r}.")

        try:
            features = self.pipeline.extract_static(landmarks, handedness=handedness)
        except InvalidLandmarkError as exc:
            raise ValueError(f"Cannot save invalid hand landmarks: {exc}") from exc

        if enforce_novelty and clean_lbl in self._last_saved_features_by_label:
            diff = float(np.linalg.norm(features - self._last_saved_features_by_label[clean_lbl]))
            if diff < self.min_novelty_l2:
                raise ValueError(
                    "Hand pose is nearly identical to the previous saved sample. "
                    "Vary hand angle, position, or distance slightly before capturing again."
                )

        sample_id = f"static_{clean_lbl}_{uuid.uuid4().hex[:10]}"
        ts_utc = dt.datetime.now(dt.UTC).isoformat()

        out_dir = self.dataset_root / "static" / clean_lbl
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{sample_id}.npz"
        meta_path = out_dir / f"{sample_id}.json"

        np.savez_compressed(
            npz_path,
            raw_landmarks=np.asarray(landmarks, dtype=np.float32),
            features=features,
        )
        metadata = {
            "sample_id": sample_id,
            "label": clean_lbl,
            "gesture_type": "static",
            "handedness": handedness,
            "session_id": session_id,
            "source": "webcam",
            "timestamp_utc": ts_utc,
            "feature_pipeline_version": self.pipeline.version,
            "capture_conditions": capture_conditions,
            "status": "pending_review",
            "consent": "local_user_recorded",
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        self._append_session_row(
            {
                "sample_id": sample_id,
                "label": clean_lbl,
                "gesture_type": "static",
                "handedness": handedness,
                "session_id": session_id,
                "source": "webcam",
                "timestamp_utc": ts_utc,
                "feature_pipeline_version": self.pipeline.version,
                "sequence_length": 1,
                "status": "pending_review",
                "capture_conditions": capture_conditions,
                "file_path": str(npz_path.relative_to(self.dataset_root)),
            }
        )
        self._last_saved_features_by_label[clean_lbl] = features
        logger.info("Saved static sample %s (%s, hand=%s)", sample_id, clean_lbl, handedness)
        return SavedStaticSample(
            sample_id=sample_id,
            label=clean_lbl,
            file_path=npz_path,
            handedness=handedness,
            session_id=session_id,
            timestamp_utc=ts_utc,
        )
