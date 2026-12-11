"""Evaluation script for trained Static MLP and Dynamic GRU PyTorch checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from training.dynamic_model.gru import DynamicModelConfig, build_dynamic_model  # noqa: E402
from training.static_model.mlp import StaticMLP, StaticMLPConfig  # noqa: E402


def _save_confusion_matrix(cm: np.ndarray, labels: list[str], title: str, out_path: Path) -> None:
    fig_size = (12, 10) if len(labels) > 5 else (5, 4)
    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
    split_name: str,
    out_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    logits_list = []
    batch_size = 512
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size].astype(np.float32)).to(device)
            logits_list.append(model(xb).cpu())
    logits = torch.cat(logits_list, dim=0)
    probs = torch.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    max_confs = probs.max(axis=1)

    acc = float(np.mean(preds == y))
    report = classification_report(
        y,
        preds,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y, preds, labels=list(range(len(labels))))
    _save_confusion_matrix(
        cm,
        labels,
        title=f"{prefix} ({split_name}) — Acc: {acc:.4f}",
        out_path=out_dir / f"{prefix}_{split_name}_confusion_matrix.png",
    )

    high_conf_mask = max_confs >= 0.85
    high_conf_acc = (
        float(np.mean(preds[high_conf_mask] == y[high_conf_mask])) if np.any(high_conf_mask) else None
    )

    return {
        "split": split_name,
        "num_samples": int(len(y)),
        "accuracy": acc,
        "mean_max_confidence": float(np.mean(max_confs)),
        "coverage_at_0_85": float(np.mean(high_conf_mask)),
        "accuracy_at_0_85": high_conf_acc,
        "per_class": {lbl: report[lbl] for lbl in labels if lbl in report},
        "macro_avg": report.get("macro avg", {}),
        "weighted_avg": report.get("weighted avg", {}),
    }


def evaluate_static(ckpt_path: Path, dataset_dir: Path, out_dir: Path, splits: tuple[str, ...]) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg_dict = ckpt["model_config"]
    mcfg = StaticMLPConfig(
        input_dim=int(mcfg_dict["input_dim"]),
        num_classes=int(mcfg_dict["num_classes"]),
        hidden_dims=tuple(int(x) for x in mcfg_dict["hidden_dims"]),
        dropout=float(mcfg_dict["dropout"]),
        use_batchnorm=bool(mcfg_dict["use_batchnorm"]),
    )
    model = StaticMLP(mcfg)
    model.load_state_dict(ckpt["model_state_dict"])
    labels: list[str] = ckpt["labels"]

    results: dict[str, Any] = {"checkpoint": str(ckpt_path), "splits": {}}
    for split in splits:
        npz_path = dataset_dir / f"{split}.npz"
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        results["splits"][split] = evaluate_checkpoint(
            model, data["X"], data["y"], labels, split, out_dir, "static"
        )
    return results


def evaluate_dynamic(ckpt_path: Path, dataset_dir: Path, out_dir: Path, splits: tuple[str, ...]) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = DynamicModelConfig(**ckpt["model_config"])
    model = build_dynamic_model(mcfg)
    model.load_state_dict(ckpt["model_state_dict"])
    labels: list[str] = ckpt["labels"]

    results: dict[str, Any] = {"checkpoint": str(ckpt_path), "splits": {}}
    for split in splits:
        npz_path = dataset_dir / f"{split}.npz"
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        results["splits"][split] = evaluate_checkpoint(
            model, data["X"], data["y"], labels, split, out_dir, "dynamic"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Static and Dynamic ASL models.")
    parser.add_argument("--static-ckpt", type=Path, default=Path("training/checkpoints/static/best_static_mlp.pt"))
    parser.add_argument("--dynamic-ckpt", type=Path, default=Path("training/checkpoints/dynamic/best_dynamic_gru.pt"))
    parser.add_argument("--static-data", type=Path, default=Path("dataset/processed/static_landmarks"))
    parser.add_argument("--dynamic-data", type=Path, default=Path("dataset/processed/dynamic_sequences"))
    parser.add_argument("--out-dir", type=Path, default=Path("training/evaluation/reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    if args.static_ckpt.is_file():
        summary["static"] = evaluate_static(
            args.static_ckpt, args.static_data, args.out_dir, ("val", "test", "controlled_eval")
        )
    if args.dynamic_ckpt.is_file():
        summary["dynamic"] = evaluate_dynamic(
            args.dynamic_ckpt, args.dynamic_data, args.out_dir, ("val", "test")
        )

    out_json = args.out_dir / "evaluation_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {out_json}")


if __name__ == "__main__":
    main()
