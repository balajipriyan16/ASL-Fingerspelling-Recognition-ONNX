"""Split Controlled Evaluation Dataset strictly by .MOV clip (<L>.MOV vs <L>2.MOV) without leakage."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from training.landmark_extraction.prepare_static import _init_worker, _process_image_task


def _collect_ctrl_clip_tasks(ctrl_root: Path, static_labels: list[str]) -> list[tuple[str, int, str]]:
    label_to_idx = {lbl: idx for idx, lbl in enumerate(static_labels)}
    tasks: list[tuple[str, int, str]] = []
    for lbl in static_labels:
        cls_dir = ctrl_root / lbl
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or p.name.startswith("."):
                continue
            prefix = re.split(r"-img-|_", p.name)[0]
            # Clip 1 (<L>.MOV) -> multi-signer train/val; Clip 2 (<L>2.MOV) -> held-out eval
            split = "ctrl_eval_clip2" if prefix.endswith("2.MOV") else "ctrl_train_clip1"
            tasks.append((split, label_to_idx[lbl], str(p)))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract clip-split Controlled Evaluation landmarks.")
    parser.add_argument(
        "--ctrl-root",
        type=Path,
        default=Path(r"C:\Users\balaj\Downloads\American Sign Language Image Dataset (figerspelling original + keypoints + evaluation)\Controlled Evaluation Dataset"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("dataset/processed/static_landmarks"))
    parser.add_argument("--labels-path", type=Path, default=Path("configs/labels.json"))
    parser.add_argument("--feature-config", type=Path, default=Path("configs/feature_config.json"))
    parser.add_argument("--model-path", type=Path, default=Path("models/hand_landmarker.task"))
    args = parser.parse_args()

    labels = json.loads(args.labels_path.read_text(encoding="utf-8"))["static_labels"]
    tasks = _collect_ctrl_clip_tasks(args.ctrl_root, labels)
    workers = min(8, max(1, (os.cpu_count() or 4) - 1))
    print(f"Extracting {len(tasks)} Controlled Evaluation images across {workers} workers (clip 1 vs clip 2)...")

    split_X: dict[str, list[np.ndarray]] = defaultdict(list)
    split_y: dict[str, list[int]] = defaultdict(list)
    counts: dict[str, Counter[str]] = defaultdict(Counter)

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(args.model_path), str(args.feature_config)),
    ) as ex:
        for idx, (split_name, label_idx, feat, _status) in enumerate(
            ex.map(_process_image_task, tasks, chunksize=64), start=1
        ):
            if feat is not None:
                split_X[split_name].append(feat)
                split_y[split_name].append(label_idx)
                counts[split_name][labels[label_idx]] += 1
            if idx % 3000 == 0 or idx == len(tasks):
                print(f"Progress: {idx}/{len(tasks)} ({100.0 * idx / len(tasks):.1f}%)", flush=True)

    # Save clip 1 for multi-signer training and clip 2 as strictly held-out controlled_eval.npz
    for split_name, out_name in [("ctrl_train_clip1", "ctrl_train_clip1.npz"), ("ctrl_eval_clip2", "controlled_eval.npz")]:
        if split_X[split_name]:
            X = np.stack(split_X[split_name], axis=0).astype(np.float32)
            y = np.array(split_y[split_name], dtype=np.int64)
            np.savez_compressed(args.out_dir / out_name, X=X, y=y)
            print(f"Saved {out_name}: {X.shape}")

    summary = {k: dict(sorted(v.items())) for k, v in counts.items()}
    (args.out_dir / "ctrl_clip_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
