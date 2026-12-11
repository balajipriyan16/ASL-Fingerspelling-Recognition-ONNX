"""Extract MediaPipe dynamic landmark sequences from J & Z videos into clip-level train/val/test splits."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from app.feature_extraction.feature_pipeline import FeatureConfig, FeaturePipeline
from app.feature_extraction.landmark_normalizer import InvalidLandmarkError
from app.hand_tracking.hand_detector import HandDetector

_WORKER_MODEL_PATH: str | None = None
_WORKER_PIPELINE: FeaturePipeline | None = None
_MIN_VALID_FRAMES: int = 8


def _init_worker(model_path: str, feature_config_path: str, min_valid_frames: int) -> None:
    global _WORKER_MODEL_PATH, _WORKER_PIPELINE, _MIN_VALID_FRAMES
    _WORKER_MODEL_PATH = model_path
    _WORKER_PIPELINE = FeaturePipeline(FeatureConfig.from_json(feature_config_path))
    _MIN_VALID_FRAMES = min_valid_frames


def _process_video_task(task: tuple[str, int, str]) -> tuple[str, int, np.ndarray | None, str]:
    split_name, label_idx, video_path = task
    assert _WORKER_MODEL_PATH is not None and _WORKER_PIPELINE is not None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return split_name, label_idx, None, "unreadable_video"

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 20.0
    step_ms = int(round(1000.0 / fps))

    detector = HandDetector(
        model_path=_WORKER_MODEL_PATH,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode="VIDEO",
    )

    landmarks_list: list[np.ndarray] = []
    timestamps_list: list[float] = []
    handedness_votes: Counter[str] = Counter()
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = frame_idx * step_ms
            frame_idx += 1
            detections = detector.detect_bgr(frame, timestamp_ms=ts_ms)
            if not detections:
                continue
            hand = detections[0]
            landmarks_list.append(hand.landmarks)
            timestamps_list.append(float(ts_ms))
            handedness_votes[hand.handedness] += 1
    finally:
        cap.release()
        detector.close()

    if len(landmarks_list) < _MIN_VALID_FRAMES:
        return split_name, label_idx, None, "too_few_detected_frames"

    dominant_hand = handedness_votes.most_common(1)[0][0]
    seq_raw = np.stack(landmarks_list, axis=0)
    ts_arr = np.array(timestamps_list, dtype=np.float64)

    try:
        seq_features = _WORKER_PIPELINE.extract_dynamic(
            seq_raw, handedness=dominant_hand, timestamps_ms=ts_arr
        )
    except InvalidLandmarkError:
        return split_name, label_idx, None, "invalid_landmarks"

    return split_name, label_idx, seq_features, "ok"


def _collect_dynamic_tasks(
    source_root: Path,
    dynamic_labels: list[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> list[tuple[str, int, str]]:
    rng = np.random.default_rng(seed)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(dynamic_labels)}
    tasks: list[tuple[str, int, str]] = []

    video_exts = {".avi", ".mp4", ".mov", ".mkv"}
    for lbl in dynamic_labels:
        cls_dir = source_root / lbl
        if not cls_dir.is_dir():
            continue
        videos = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in video_exts and not p.name.startswith(".")
        )
        perm = rng.permutation(len(videos))
        n = len(videos)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        n_train = max(1, n - n_val - n_test)

        for idx in perm[:n_train]:
            tasks.append(("train", label_to_idx[lbl], str(videos[idx])))
        for idx in perm[n_train : n_train + n_val]:
            tasks.append(("val", label_to_idx[lbl], str(videos[idx])))
        for idx in perm[n_train + n_val :]:
            tasks.append(("test", label_to_idx[lbl], str(videos[idx])))

    return tasks


def prepare_dynamic_dataset(
    source_root: Path,
    output_dir: Path,
    labels_path: Path,
    feature_config_path: Path,
    model_path: Path,
    workers: int | None = None,
    min_valid_frames: int = 8,
    seed: int = 42,
) -> Path:
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    dynamic_labels: list[str] = labels_data["dynamic_labels"]
    pipeline = FeaturePipeline()

    tasks = _collect_dynamic_tasks(source_root, dynamic_labels=dynamic_labels, seed=seed)
    if not tasks:
        raise FileNotFoundError(f"No dynamic J/Z videos found under {source_root}")

    num_workers = workers or min(8, max(1, (os.cpu_count() or 4) - 1))
    print(f"Preparing {len(tasks)} dynamic J/Z video clips across {num_workers} worker processes...")

    split_seqs: dict[str, list[np.ndarray]] = defaultdict(list)
    split_labels: dict[str, list[int]] = defaultdict(list)
    status_counts: Counter[str] = Counter()
    per_split_class_counts: dict[str, Counter[str]] = defaultdict(Counter)

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(str(model_path), str(feature_config_path), min_valid_frames),
    ) as executor:
        for idx, (split_name, label_idx, seq_feat, status) in enumerate(
            executor.map(_process_video_task, tasks, chunksize=4), start=1
        ):
            status_counts[status] += 1
            if seq_feat is not None:
                split_seqs[split_name].append(seq_feat)
                split_labels[split_name].append(label_idx)
                per_split_class_counts[split_name][dynamic_labels[label_idx]] += 1
            if idx % 100 == 0 or idx == len(tasks):
                print(f"Dynamic progress: {idx}/{len(tasks)} ({100.0 * idx / len(tasks):.1f}%)")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_splits: dict[str, int] = {}
    for split_name, seqs in split_seqs.items():
        X = np.stack(seqs, axis=0).astype(np.float32)
        y = np.array(split_labels[split_name], dtype=np.int64)
        np.savez_compressed(output_dir / f"{split_name}.npz", X=X, y=y)
        saved_splits[split_name] = int(len(y))

    metadata = {
        "dataset_version": "1.0.0",
        "source_root": str(source_root),
        "feature_pipeline_version": pipeline.version,
        "sequence_length": pipeline.dynamic_seq_len,
        "feature_dim": pipeline.dynamic_dim,
        "labels": dynamic_labels,
        "split_strategy": "clip_level_75_15_10_seed_42",
        "min_valid_frames": min_valid_frames,
        "status_counts": dict(status_counts),
        "saved_split_counts": saved_splits,
        "per_split_class_counts": {k: dict(sorted(v.items())) for k, v in per_split_class_counts.items()},
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Dynamic dataset prepared: {saved_splits} -> {output_dir}")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dynamic J/Z ASL sequence dataset.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/processed/dynamic_sequences"))
    parser.add_argument("--labels-path", type=Path, default=Path("configs/labels.json"))
    parser.add_argument("--feature-config", type=Path, default=Path("configs/feature_config.json"))
    parser.add_argument("--model-path", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--min-valid-frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dynamic_dataset(
        source_root=args.source_root,
        output_dir=args.output_dir,
        labels_path=args.labels_path,
        feature_config_path=args.feature_config,
        model_path=args.model_path,
        workers=args.workers,
        min_valid_frames=args.min_valid_frames,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
