"""Extract MediaPipe static landmarks & engineered features into leak-free train/val/test/eval splits."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from app.feature_extraction.feature_pipeline import FeaturePipeline
from app.feature_extraction.landmark_normalizer import InvalidLandmarkError
from app.hand_tracking.hand_detector import HandDetector

_WORKER_DETECTOR: HandDetector | None = None
_WORKER_PIPELINE: FeaturePipeline | None = None


def _init_worker(model_path: str, feature_config_path: str) -> None:
    global _WORKER_DETECTOR, _WORKER_PIPELINE
    from app.feature_extraction.feature_pipeline import FeatureConfig

    _WORKER_DETECTOR = HandDetector(
        model_path=model_path,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        running_mode="IMAGE",
    )
    _WORKER_PIPELINE = FeaturePipeline(FeatureConfig.from_json(feature_config_path))


def _process_image_task(task: tuple[str, int, str]) -> tuple[str, int, np.ndarray | None, str]:
    split_name, label_idx, img_path = task
    assert _WORKER_DETECTOR is not None and _WORKER_PIPELINE is not None

    img = cv2.imread(img_path)
    if img is None:
        return split_name, label_idx, None, "unreadable"

    detections = _WORKER_DETECTOR.detect_bgr(img)
    if not detections:
        return split_name, label_idx, None, "no_hand"

    hand = detections[0]
    try:
        feat = _WORKER_PIPELINE.extract_static(hand.landmarks, handedness=hand.handedness)
    except InvalidLandmarkError:
        return split_name, label_idx, None, "invalid_landmarks"

    return split_name, label_idx, feat, "ok"


def _parse_group_and_frame(filename: str) -> tuple[str, int]:
    """Extract recording clip prefix and numeric frame index for temporal-block splitting."""
    m = re.match(r"^(.*?)-img-(\d+)", filename)
    if m:
        return m.group(1), int(m.group(2))
    nums = re.findall(r"(\d+)", filename)
    return filename.split(".")[0], int(nums[-1]) if nums else 0


def _collect_static_tasks(
    source_root: Path,
    static_labels: list[str],
    val_ratio: float = 0.2,
    gap_frames: int = 20,
    train_stride: int = 1,
    eval_stride: int = 1,
) -> list[tuple[str, int, str]]:
    label_to_idx = {lbl: idx for idx, lbl in enumerate(static_labels)}
    tasks: list[tuple[str, int, str]] = []

    # 1. Dataset_Original/Train -> split each recording clip by contiguous temporal blocks + buffer gap
    train_dir = source_root / "Dataset_Original" / "Train"
    if train_dir.is_dir():
        for lbl in static_labels:
            cls_dir = train_dir / lbl
            if not cls_dir.is_dir():
                continue
            groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
            for p in cls_dir.iterdir():
                if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or p.name.startswith("."):
                    continue
                grp, frame_idx = _parse_group_and_frame(p.name)
                groups[grp].append((frame_idx, p))

            for grp_items in groups.values():
                grp_items.sort(key=lambda t: (t[0], t[1].name))
                n = len(grp_items)
                if n < 20:
                    for _, p in grp_items[::train_stride]:
                        tasks.append(("train", label_to_idx[lbl], str(p)))
                    continue
                split_idx = int(n * (1.0 - val_ratio))
                train_end = max(1, split_idx - gap_frames // 2)
                val_start = min(n - 1, split_idx + gap_frames // 2)

                for _, p in grp_items[:train_end:train_stride]:
                    tasks.append(("train", label_to_idx[lbl], str(p)))
                for _, p in grp_items[val_start::train_stride]:
                    tasks.append(("val", label_to_idx[lbl], str(p)))

    # 2. Dataset_Original/Test -> held-out test split
    test_dir = source_root / "Dataset_Original" / "Test"
    if test_dir.is_dir():
        for lbl in static_labels:
            cls_dir = test_dir / lbl
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("."):
                    tasks.append(("test", label_to_idx[lbl], str(p)))

    # 3. Controlled Evaluation Dataset -> independent evaluation split
    ctrl_dir = source_root / "Controlled Evaluation Dataset"
    if ctrl_dir.is_dir():
        for lbl in static_labels:
            cls_dir = ctrl_dir / lbl
            if not cls_dir.is_dir():
                continue
            imgs = sorted(
                p for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith(".")
            )
            for p in imgs[::eval_stride]:
                tasks.append(("controlled_eval", label_to_idx[lbl], str(p)))

    return tasks


def prepare_static_dataset(
    source_root: Path,
    output_dir: Path,
    labels_path: Path,
    feature_config_path: Path,
    model_path: Path,
    workers: int | None = None,
    train_stride: int = 1,
    eval_stride: int = 1,
) -> Path:
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    static_labels: list[str] = labels_data["static_labels"]
    pipeline = FeaturePipeline()

    tasks = _collect_static_tasks(
        source_root,
        static_labels=static_labels,
        train_stride=train_stride,
        eval_stride=eval_stride,
    )
    if not tasks:
        raise FileNotFoundError(f"No static dataset images found under {source_root}")

    num_workers = workers or min(8, max(1, (os.cpu_count() or 4) - 1))
    print(f"Preparing {len(tasks)} static images across {num_workers} worker processes...")

    split_features: dict[str, list[np.ndarray]] = defaultdict(list)
    split_labels: dict[str, list[int]] = defaultdict(list)
    status_counts: Counter[str] = Counter()
    per_split_class_counts: dict[str, Counter[str]] = defaultdict(Counter)

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(str(model_path), str(feature_config_path)),
    ) as executor:
        for idx, (split_name, label_idx, feat, status) in enumerate(
            executor.map(_process_image_task, tasks, chunksize=64), start=1
        ):
            status_counts[status] += 1
            if feat is not None:
                split_features[split_name].append(feat)
                split_labels[split_name].append(label_idx)
                per_split_class_counts[split_name][static_labels[label_idx]] += 1
            if idx % 5000 == 0 or idx == len(tasks):
                print(f"Static progress: {idx}/{len(tasks)} ({100.0 * idx / len(tasks):.1f}%)")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_splits: dict[str, int] = {}
    for split_name, feats in split_features.items():
        X = np.stack(feats, axis=0).astype(np.float32)
        y = np.array(split_labels[split_name], dtype=np.int64)
        np.savez_compressed(output_dir / f"{split_name}.npz", X=X, y=y)
        saved_splits[split_name] = int(len(y))

    metadata = {
        "dataset_version": "1.0.0",
        "source_root": str(source_root),
        "feature_pipeline_version": pipeline.version,
        "feature_dim": pipeline.static_dim,
        "labels": static_labels,
        "split_strategy": "temporal_block_with_20_frame_buffer_plus_heldout_test_and_controlled_eval",
        "train_stride": train_stride,
        "eval_stride": eval_stride,
        "status_counts": dict(status_counts),
        "saved_split_counts": saved_splits,
        "per_split_class_counts": {k: dict(sorted(v.items())) for k, v in per_split_class_counts.items()},
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Static dataset prepared: {saved_splits} -> {output_dir}")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare static ASL landmark dataset.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/processed/static_landmarks"))
    parser.add_argument("--labels-path", type=Path, default=Path("configs/labels.json"))
    parser.add_argument("--feature-config", type=Path, default=Path("configs/feature_config.json"))
    parser.add_argument("--model-path", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--eval-stride", type=int, default=1)
    args = parser.parse_args()

    prepare_static_dataset(
        source_root=args.source_root,
        output_dir=args.output_dir,
        labels_path=args.labels_path,
        feature_config_path=args.feature_config,
        model_path=args.model_path,
        workers=args.workers,
        train_stride=args.train_stride,
        eval_stride=args.eval_stride,
    )


if __name__ == "__main__":
    main()
