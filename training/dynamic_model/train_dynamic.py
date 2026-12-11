"""PyTorch training pipeline for the Dynamic ASL Sequence classifier (GRU primary)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.feature_extraction.temporal_features import extract_dynamic_sequence_features  # noqa: E402
from training.dynamic_model.gru import DynamicModelConfig, build_dynamic_model  # noqa: E402


def build_non_jz_negative_sequences(
    static_npz_path: Path,
    num_sequences: int,
    sequence_length: int = 25,
    seed: int = 42,
) -> np.ndarray:
    """Create negative ('NONE') motion sequences from real static hand landmarks.

    Combines:
      1) Static holds with realistic hand tremor & slight linear drift (e.g. waving 'I', 'D', 'A', 'B')
      2) Smooth transitions between two different real static letters (e.g. A->B, I->L)
    Does NOT generate fake J or Z; exclusively teaches the GRU what non-J/Z motion looks like.
    """
    rng = np.random.default_rng(seed)
    arr = np.load(static_npz_path)
    X_s = arr["X"].astype(np.float32)
    n_static = len(X_s)

    neg_seqs = np.empty((num_sequences, sequence_length, 90), dtype=np.float32)
    for k in range(num_sequences):
        idx_a = int(rng.integers(0, n_static))
        lm_a = np.zeros((21, 3), dtype=np.float32)
        lm_a[1:, :] = X_s[idx_a, :60].reshape(20, 3)

        if k % 2 == 0:
            # Type 1: Holding a static handshape while drifting/waving linearly
            raw_seq = np.repeat(lm_a[None, :, :], sequence_length, axis=0)
            vel = rng.normal(0.0, 0.04, size=3).astype(np.float32)
            t = np.linspace(0.0, 1.0, sequence_length, dtype=np.float32)[:, None, None]
            raw_seq += vel[None, None, :] * t
            raw_seq += rng.normal(0.0, 0.008, size=raw_seq.shape).astype(np.float32)
        else:
            # Type 2: Transitioning between two distinct static poses with wrist shift
            idx_b = int(rng.integers(0, n_static))
            lm_b = np.zeros((21, 3), dtype=np.float32)
            lm_b[1:, :] = X_s[idx_b, :60].reshape(20, 3)
            t = np.linspace(0.0, 1.0, sequence_length, dtype=np.float32)[:, None, None]
            raw_seq = (1.0 - t) * lm_a[None, :, :] + t * lm_b[None, :, :]
            shift = rng.normal(0.0, 0.05, size=3).astype(np.float32)
            raw_seq += shift[None, None, :] * t

        # Ensure non-zero palm scale at wrist-to-middle-mcp
        raw_seq[:, 0, :] += 0.5
        raw_seq[:, 1:, :] += 0.5
        neg_seqs[k] = extract_dynamic_sequence_features(
            raw_seq,
            handedness="Right",
            mirror_left_to_right=False,
            target_length=sequence_length,
        )
    return neg_seqs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_dynamic_sequences(
    X: np.ndarray,
    y: np.ndarray,
    copies_per_sample: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply trajectory-preserving augmentations strictly to real training sequences.

    Augmentations applied per sequence:
      - Temporal speed warping (resampling stretched/compressed trajectory)
      - Small spatial scale & Gaussian landmark jitter on coordinate channels
      - Corresponding delta rescaling
    """
    rng = np.random.default_rng(seed)
    num_samples, seq_len, feat_dim = X.shape
    aug_X = [X]
    aug_y = [y]

    src_t = np.linspace(0.0, 1.0, seq_len)
    for _ in range(copies_per_sample):
        batch_copy = np.empty_like(X)
        for i in range(num_samples):
            seq = X[i].copy()
            # 1. Mild non-linear time warp (alpha in [0.75, 1.25])
            alpha = float(rng.uniform(0.75, 1.25))
            warped_t = np.clip(src_t**alpha, 0.0, 1.0)
            warped = np.empty_like(seq)
            for d in range(feat_dim):
                warped[:, d] = np.interp(src_t, warped_t, seq[:, d])

            # 2. Small scale jitter on normalized coordinates & velocities [0:69]
            scale = float(rng.uniform(0.92, 1.08))
            warped[:, :69] *= scale
            warped[:, :60] += rng.normal(0.0, 0.01, size=(seq_len, 60)).astype(np.float32)
            batch_copy[i] = warped
        aug_X.append(batch_copy)
        aug_y.append(y.copy())

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(xb.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Dynamic GRU Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.set_title("Dynamic GRU Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_dynamic_model(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dataset_dir = Path(cfg["dataset_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_npz = np.load(dataset_dir / "train.npz")
    val_npz = np.load(dataset_dir / "val.npz")
    data_meta = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))

    X_train = train_npz["X"].astype(np.float32)
    y_train = train_npz["y"].astype(np.int64)
    X_val = val_npz["X"].astype(np.float32)
    y_val = val_npz["y"].astype(np.int64)

    train_cfg = cfg["training"]
    if bool(train_cfg.get("augment_train", True)):
        X_train, y_train = augment_dynamic_sequences(
            X_train,
            y_train,
            copies_per_sample=int(train_cfg.get("aug_copies_per_sample", 4)),
            seed=seed,
        )

    labels = list(data_meta["labels"])
    m_raw = cfg["model"]
    if bool(train_cfg.get("include_none_negatives", False)) and int(m_raw["num_classes"]) == 3:
        static_dir = Path(train_cfg.get("static_dataset_dir", "dataset/processed/static_landmarks"))
        neg_train = build_non_jz_negative_sequences(
            static_dir / "train.npz",
            num_sequences=max(len(X_train) // 2, 400),
            sequence_length=int(m_raw["sequence_length"]),
            seed=seed + 101,
        )
        neg_val = build_non_jz_negative_sequences(
            static_dir / "val.npz",
            num_sequences=max(len(X_val) // 2, 60),
            sequence_length=int(m_raw["sequence_length"]),
            seed=seed + 202,
        )
        X_train = np.concatenate([X_train, neg_train], axis=0)
        y_train = np.concatenate([y_train, np.full(len(neg_train), 2, dtype=np.int64)], axis=0)
        X_val = np.concatenate([X_val, neg_val], axis=0)
        y_val = np.concatenate([y_val, np.full(len(neg_val), 2, dtype=np.int64)], axis=0)
        if "NONE" not in labels:
            labels = labels + ["NONE"]

    model_cfg = DynamicModelConfig(
        architecture=str(m_raw.get("architecture", "gru")),
        input_dim=int(m_raw["input_dim"]),
        sequence_length=int(m_raw["sequence_length"]),
        num_classes=int(m_raw["num_classes"]),
        hidden_dim=int(m_raw["hidden_dim"]),
        num_layers=int(m_raw["num_layers"]),
        dropout=float(m_raw["dropout"]),
        bidirectional=bool(m_raw.get("bidirectional", False)),
    )

    if X_train.shape[1:] != (model_cfg.sequence_length, model_cfg.input_dim):
        raise ValueError(
            f"Sequence shape mismatch: data has {X_train.shape[1:]}, "
            f"config expects {(model_cfg.sequence_length, model_cfg.input_dim)}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_dynamic_model(model_cfg).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
    )

    class_weights = None
    if bool(train_cfg.get("use_class_weights", True)):
        class_weights = compute_class_weights(y_train, model_cfg.num_classes).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=6
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    patience = int(train_cfg["early_stopping_patience"])
    best_ckpt_path = output_dir / f"best_dynamic_{model_cfg.architecture}.pt"

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(xb.size(0))

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[Dynamic Epoch {epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg.to_dict(),
                    "feature_pipeline_version": data_meta["feature_pipeline_version"],
                    "labels": labels,
                    "dataset_version": data_meta.get("dataset_version", "1.0.0"),
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                    "seed": seed,
                },
                best_ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_curves(history, output_dir / "dynamic_training_curves.png")
    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dynamic ASL Sequence Classifier.")
    parser.add_argument("--config", type=Path, default=Path("training/configs/dynamic_train.yaml"))
    args = parser.parse_args()
    ckpt = train_dynamic_model(args.config)
    print(f"Saved best Dynamic checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
