"""Dynamic landmark sequence recorder for J and Z with tracking-loss validation."""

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

logger = get_logger("dynamic_recorder")


@dataclass(frozen=True)
class SavedDynamicSample:
    sample_id: str
    label: str
    file_path: Path
    raw_frame_count: int
    valid_frame_count: int
    handedness: str
    session_id: str
    timestamp_utc: str


class DynamicSequenceRecorder:
    """Buffers time-ordered hand landmarks during recording and validates sequence quality."""

    def __init__(
        self,
        dataset_root: Path | None = None,
        feature_pipeline: FeaturePipeline | None = None,
        min_valid_frames: int = 10,
        max_missing_ratio: float = 0.35,
    ) -> None:
        self.dataset_root = Path(dataset_root) if dataset_root else (get_user_data_dir() / "custom_dataset")
        self.pipeline = feature_pipeline or FeaturePipeline()
        self.min_valid_frames = int(min_valid_frames)
        self.max_missing_ratio = float(max_missing_ratio)

        self.is_recording = False
        self._label: str = "J"
        self._handedness: str = "Right"
        self._session_id: str = ""
        self._total_frames = 0
        self._frames: list[np.ndarray] = []
        self._timestamps_ms: list[float] = []

    def start(self, label: str, handedness: str, session_id: str) -> None:
        clean_lbl = label.strip().upper()
        if clean_lbl not in {"J", "Z"}:
            raise ValueError(f"Dynamic recorder accepts 'J' or 'Z' only; got {label!r}.")
        self.is_recording = True
        self._label = clean_lbl
        self._handedness = handedness
        self._session_id = session_id
        self._total_frames = 0
        self._frames.clear()
        self._timestamps_ms.clear()

    def push_frame(self, landmarks: np.ndarray | None, timestamp_ms: float) -> int:
        """Append frame to active recording (None marks tracking loss on that frame)."""
        if not self.is_recording:
            return 0
        self._total_frames += 1
        if landmarks is not None:
            self._frames.append(np.asarray(landmarks, dtype=np.float32).copy())
            self._timestamps_ms.append(float(timestamp_ms))
        return len(self._frames)

    def stop_and_save(self, capture_conditions: str = "webcam_standard") -> SavedDynamicSample:
        """Stop recording, validate tracking completeness, extract features, and persist."""
        if not self.is_recording:
            raise RuntimeError("DynamicSequenceRecorder is not currently recording.")
        self.is_recording = False

        valid_count = len(self._frames)
        total_count = max(self._total_frames, valid_count, 1)
        missing_ratio = (total_count - valid_count) / total_count

        if valid_count < self.min_valid_frames:
            raise ValueError(
                f"Incomplete dynamic sequence: only {valid_count} valid frames "
                f"(minimum {self.min_valid_frames} required)."
            )
        if missing_ratio > self.max_missing_ratio:
            raise ValueError(
                f"Too much hand-tracking loss during recording ({missing_ratio:.0%} missing > "
                f"{self.max_missing_ratio:.0%} limit). Please re-record smoothly."
            )

        raw_seq = np.stack(self._frames, axis=0)
        ts_arr = np.array(self._timestamps_ms, dtype=np.float64)
        try:
            dyn_features = self.pipeline.extract_dynamic(
                raw_seq, handedness=self._handedness, timestamps_ms=ts_arr
            )
        except InvalidLandmarkError as exc:
            raise ValueError(f"Invalid dynamic landmarks: {exc}") from exc

        sample_id = f"dyn_{self._label}_{uuid.uuid4().hex[:10]}"
        ts_utc = dt.datetime.now(dt.UTC).isoformat()

        out_dir = self.dataset_root / "dynamic" / self._label
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{sample_id}.npz"
        meta_path = out_dir / f"{sample_id}.json"

        np.savez_compressed(
            npz_path,
            raw_sequence=raw_seq,
            timestamps_ms=ts_arr,
            features=dyn_features,
        )
        metadata = {
            "sample_id": sample_id,
            "label": self._label,
            "gesture_type": "dynamic",
            "handedness": self._handedness,
            "session_id": self._session_id,
            "source": "webcam",
            "timestamp_utc": ts_utc,
            "feature_pipeline_version": self.pipeline.version,
            "sequence_length": int(dyn_features.shape[0]),
            "raw_valid_frames": valid_count,
            "raw_total_frames": total_count,
            "capture_conditions": capture_conditions,
            "status": "pending_review",
            "consent": "local_user_recorded",
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        self._append_session_row(metadata, npz_path)
        logger.info("Saved dynamic sequence %s (%s, %d valid frames)", sample_id, self._label, valid_count)
        return SavedDynamicSample(
            sample_id=sample_id,
            label=self._label,
            file_path=npz_path,
            raw_frame_count=total_count,
            valid_frame_count=valid_count,
            handedness=self._handedness,
            session_id=self._session_id,
            timestamp_utc=ts_utc,
        )

    def _append_session_row(self, metadata: dict, npz_path: Path) -> None:
        meta_dir = self.dataset_root / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        csv_path = meta_dir / "recording_sessions.csv"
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
            writer.writerow(
                {
                    "sample_id": metadata["sample_id"],
                    "label": metadata["label"],
                    "gesture_type": "dynamic",
                    "handedness": metadata["handedness"],
                    "session_id": metadata["session_id"],
                    "source": "webcam",
                    "timestamp_utc": metadata["timestamp_utc"],
                    "feature_pipeline_version": metadata["feature_pipeline_version"],
                    "sequence_length": metadata["sequence_length"],
                    "status": metadata["status"],
                    "capture_conditions": metadata["capture_conditions"],
                    "file_path": str(npz_path.relative_to(self.dataset_root)),
                }
            )
