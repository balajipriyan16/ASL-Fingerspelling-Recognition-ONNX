"""PyTorch training pipeline for the 24-class Static ASL MLP classifier."""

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

from app.feature_extraction.geometry_features import extract_static_geometry_features  # noqa: E402
from training.static_model.mlp import StaticMLP, StaticMLPConfig  # noqa: E402


def augment_static_3d_viewpoints(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Perturb normalized 3D landmarks with small camera pitch/yaw/roll & re-extract features.

    Helps StaticMLP generalize across unseen webcam tilt and hand angles.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    aug_X = [X]
    aug_y = [y]

    for _ in range(copies):
        out = np.empty_like(X)
        # Reconstruct (N, 21, 3) normalized landmarks from X[:, :60]
        lm_all = np.zeros((n, 21, 3), dtype=np.float32)
        lm_all[:, 1:, :] = X[:, :60].reshape(n, 20, 3)

        angles = rng.uniform(-0.34, 0.34, size=(n, 3))  # ~ +-19 deg rx, ry, rz
        scales = rng.uniform(0.95, 1.05, size=(n, 1, 1)).astype(np.float32)

        for i in range(n):
            ax, ay, az = angles[i]
            cx, sx = np.cos(ax), np.sin(ax)
            cy, sy = np.cos(ay), np.sin(ay)
            cz, sz = np.cos(az), np.sin(az)
            rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
            ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
            rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
            rot = rz @ ry @ rx
            pts = (lm_all[i] @ rot.T) * scales[i]
            pts += rng.normal(0.0, 0.008, size=pts.shape).astype(np.float32)
            pts[0] = 0.0
            out[i] = extract_static_geometry_features(pts)

        aug_X.append(out)
        aug_y.append(y.copy())

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def load_static_splits(
    dataset_dir: Path,
    include_ctrl_clip1: bool = True,
    ctrl_repeat: int = 3,
    custom_t_path: Path = Path("dataset/custom/static/letter_t_custom.npz"),
    custom_t_repeat: int = 2,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], dict]:
    train_npz = np.load(dataset_dir / "train.npz")
    val_npz = np.load(dataset_dir / "val.npz")
    meta = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))

    X_train = train_npz["X"].astype(np.float32)
    y_train = train_npz["y"].astype(np.int64)

    ctrl_path = dataset_dir / "ctrl_train_clip1.npz"
    if include_ctrl_clip1 and ctrl_path.is_file():
        ctrl_npz = np.load(ctrl_path)
        X_ctrl = np.repeat(ctrl_npz["X"].astype(np.float32), ctrl_repeat, axis=0)
        y_ctrl = np.repeat(ctrl_npz["y"].astype(np.int64), ctrl_repeat, axis=0)
        X_train = np.concatenate([X_train, X_ctrl], axis=0)
        y_train = np.concatenate([y_train, y_ctrl], axis=0)
        print(f"Merged ctrl_train_clip1 ({len(ctrl_npz['X'])} x {ctrl_repeat}) -> total base train: {len(X_train)}")

    if custom_t_path.is_file() and custom_t_repeat > 0:
        ct_npz = np.load(custom_t_path)
        X_ct = np.repeat(ct_npz["X_train"].astype(np.float32), custom_t_repeat, axis=0)
        y_ct = np.repeat(ct_npz["y_train"].astype(np.int64), custom_t_repeat, axis=0)
        X_train = np.concatenate([X_train, X_ct], axis=0)
        y_train = np.concatenate([y_train, y_ct], axis=0)
        print(f"Merged {custom_t_path} ({len(ct_npz['X_train'])} x {custom_t_repeat}) -> total base train: {len(X_train)}")

    return (
        (X_train, y_train),
        (val_npz["X"].astype(np.float32), val_npz["y"].astype(np.int64)),
        meta,
    )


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
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += int(xb.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Static MLP Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.set_title("Static MLP Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_static_model(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dataset_dir = Path(cfg["dataset_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    (X_train, y_train), (X_val, y_val), data_meta = load_static_splits(dataset_dir)
    if bool(cfg["training"].get("augment_3d_viewpoints", True)):
        print("Applying 3D viewpoint landmark augmentation to training split...")
        X_train, y_train = augment_static_3d_viewpoints(
            X_train,
            y_train,
            copies=int(cfg["training"].get("aug_copies", 2)),
            seed=seed,
        )
        print(f"Augmented static train size: {len(X_train)} samples")

    model_cfg_raw = cfg["model"]
    model_cfg = StaticMLPConfig(
        input_dim=int(model_cfg_raw["input_dim"]),
        num_classes=int(model_cfg_raw["num_classes"]),
        hidden_dims=tuple(int(h) for h in model_cfg_raw["hidden_dims"]),
        dropout=float(model_cfg_raw["dropout"]),
        use_batchnorm=bool(model_cfg_raw["use_batchnorm"]),
    )

    if X_train.shape[1] != model_cfg.input_dim:
        raise ValueError(f"Feature dim mismatch: data has {X_train.shape[1]}, config expects {model_cfg.input_dim}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StaticMLP(model_cfg).to(device)

    train_cfg = cfg["training"]
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        drop_last=len(X_train) > int(train_cfg["batch_size"]),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
    )

    class_weights = None
    if bool(train_cfg.get("use_class_weights", True)):
        class_weights = compute_class_weights(y_train, model_cfg.num_classes).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    patience = int(train_cfg["early_stopping_patience"])
    best_ckpt_path = output_dir / "best_static_mlp.pt"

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
            f"[Static Epoch {epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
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
                    "labels": data_meta["labels"],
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
    save_training_curves(history, output_dir / "static_training_curves.png")
    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Static ASL MLP Classifier.")
    parser.add_argument("--config", type=Path, default=Path("training/configs/static_train.yaml"))
    args = parser.parse_args()
    ckpt = train_static_model(args.config)
    print(f"Saved best Static MLP checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
