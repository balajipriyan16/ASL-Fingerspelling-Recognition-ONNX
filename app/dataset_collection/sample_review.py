"""Sample review, class-wise counts, and accept/reject controls for custom recordings."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.services.config_manager import get_user_data_dir


@dataclass(frozen=True)
class RecordedSampleInfo:
    sample_id: str
    label: str
    gesture_type: str
    handedness: str
    session_id: str
    timestamp_utc: str
    status: str  # 'pending_review', 'accepted', 'rejected'
    sequence_length: int
    npz_path: Path
    meta_path: Path


class SampleReviewStore:
    """Queries and updates status of custom static and dynamic recorded samples."""

    def __init__(self, dataset_root: Path | None = None) -> None:
        self.dataset_root = Path(dataset_root) if dataset_root else (get_user_data_dir() / "custom_dataset")

    def list_samples(
        self,
        gesture_type: str | None = None,
        label: str | None = None,
        status: str | None = None,
    ) -> list[RecordedSampleInfo]:
        samples: list[RecordedSampleInfo] = []
        for gtype in ("static", "dynamic"):
            if gesture_type and gtype != gesture_type:
                continue
            base = self.dataset_root / gtype
            if not base.is_dir():
                continue
            for meta_file in sorted(base.rglob("*.json"), reverse=True):
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    continue
                npz_file = meta_file.with_suffix(".npz")
                if not npz_file.is_file():
                    continue
                lbl = str(data.get("label", ""))
                st = str(data.get("status", "pending_review"))
                if label and lbl != label.upper():
                    continue
                if status and st != status:
                    continue
                samples.append(
                    RecordedSampleInfo(
                        sample_id=str(data.get("sample_id", meta_file.stem)),
                        label=lbl,
                        gesture_type=str(data.get("gesture_type", gtype)),
                        handedness=str(data.get("handedness", "Right")),
                        session_id=str(data.get("session_id", "")),
                        timestamp_utc=str(data.get("timestamp_utc", "")),
                        status=st,
                        sequence_length=int(data.get("sequence_length", 1)),
                        npz_path=npz_file,
                        meta_path=meta_file,
                    )
                )
        return samples

    def set_status(self, sample_id: str, new_status: str) -> bool:
        if new_status not in {"pending_review", "accepted", "rejected"}:
            raise ValueError(f"Invalid status {new_status!r}.")
        for item in self.list_samples():
            if item.sample_id == sample_id:
                data = json.loads(item.meta_path.read_text(encoding="utf-8"))
                data["status"] = new_status
                item.meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                return True
        return False

    def delete_sample(self, sample_id: str) -> bool:
        for item in self.list_samples():
            if item.sample_id == sample_id:
                item.npz_path.unlink(missing_ok=True)
                item.meta_path.unlink(missing_ok=True)
                return True
        return False

    def class_counts(self, include_rejected: bool = False) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for item in self.list_samples():
            if not include_rejected and item.status == "rejected":
                continue
            counts[item.label] += 1
        return dict(sorted(counts.items()))
