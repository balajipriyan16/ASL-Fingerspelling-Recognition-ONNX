"""Generate the 10 comprehensive model evaluation charts in analytics/ from real checkpoints, ONNX, and data splits."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.recognition.recognition_orchestrator import calibrate_tn_fist_probabilities  # noqa: E402
from app.recognition.static_classifier import ClassificationResult, softmax  # noqa: E402
from training.dynamic_model.gru import DynamicModelConfig, build_dynamic_model  # noqa: E402
from training.static_model.mlp import StaticMLP, StaticMLPConfig  # noqa: E402

ANALYTICS_DIR = REPO_ROOT / "analytics"


def _load_pt_static(ckpt_path: Path) -> StaticMLP:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = StaticMLPConfig(**ckpt["model_config"])
    model = StaticMLP(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _load_pt_dynamic(ckpt_path: Path) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = DynamicModelConfig(**ckpt["model_config"])
    model = build_dynamic_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _onnx_probs(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    logits = session.run([out_name], {in_name: X.astype(np.float32)})[0]
    return np.stack([softmax(row) for row in logits], axis=0)


def _resample_seq_len(X: np.ndarray, target_len: int) -> np.ndarray:
    """Subsample/resample (N, 25, D) dynamic sequences uniformly to `target_len` frames."""
    if target_len == X.shape[1]:
        return X.astype(np.float32)
    idx = np.linspace(0, X.shape[1] - 1, target_len)
    idx_int = np.round(idx).astype(int)
    return X[:, idx_int, :].astype(np.float32)


def _bench_pytorch_cpu(model: torch.nn.Module, x_np: np.ndarray, runs: int = 300, warmup: int = 30) -> np.ndarray:
    xt = torch.from_numpy(x_np.astype(np.float32))
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(xt)
        times = np.empty(runs, dtype=np.float64)
        for i in range(runs):
            t0 = time.perf_counter()
            _ = model(xt)
            times[i] = (time.perf_counter() - t0) * 1000.0
    return times


def _bench_onnx_cpu(session: ort.InferenceSession, x_np: np.ndarray, runs: int = 300, warmup: int = 30) -> np.ndarray:
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    x_f = x_np.astype(np.float32)
    for _ in range(warmup):
        session.run([out_name], {in_name: x_f})
    times = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        session.run([out_name], {in_name: x_f})
        times[i] = (time.perf_counter() - t0) * 1000.0
    return times


def generate_all_analytics() -> list[Path]:
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.titlesize": 12, "axes.labelsize": 10})

    s_hist = json.loads((REPO_ROOT / "training/checkpoints/static/training_history.json").read_text(encoding="utf-8"))
    d_hist = json.loads((REPO_ROOT / "training/checkpoints/dynamic/training_history.json").read_text(encoding="utf-8"))
    labels_data = json.loads((REPO_ROOT / "models/labels.json").read_text(encoding="utf-8"))
    static_labels: list[str] = labels_data["static_labels"]

    # 1. Training and Validation Accuracy vs. Epochs — Line Graph
    p1 = ANALYTICS_DIR / "01_training_validation_accuracy_vs_epochs.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    se = range(1, len(s_hist["train_acc"]) + 1)
    de = range(1, len(d_hist["train_acc"]) + 1)
    ax1.plot(se, [v * 100 for v in s_hist["train_acc"]], marker="o", ms=3.5, lw=2, label="Train Accuracy (%)")
    ax1.plot(se, [v * 100 for v in s_hist["val_acc"]], marker="s", ms=3.5, lw=2, label="Validation Accuracy (%)")
    ax1.set_title("Static MLP (24 Classes) — Accuracy vs. Epochs", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(de, [v * 100 for v in d_hist["train_acc"]], marker="o", ms=4, lw=2, label="Train Accuracy (%)")
    ax2.plot(de, [v * 100 for v in d_hist["val_acc"]], marker="s", ms=4, lw=2, label="Validation Accuracy (%)")
    ax2.set_title("Dynamic GRU (J, Z, NONE) — Accuracy vs. Epochs", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.suptitle("Training and Validation Accuracy vs. Epochs", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Training and Validation Loss vs. Epochs — Line Graph
    p2 = ANALYTICS_DIR / "02_training_validation_loss_vs_epochs.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(se, s_hist["train_loss"], marker="o", ms=3.5, lw=2, label="Train Loss")
    ax1.plot(se, s_hist["val_loss"], marker="s", ms=3.5, lw=2, label="Validation Loss")
    ax1.set_title("Static MLP (24 Classes) — Loss vs. Epochs", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(de, d_hist["train_loss"], marker="o", ms=4, lw=2, label="Train Loss")
    ax2.plot(de, d_hist["val_loss"], marker="s", ms=4, lw=2, label="Validation Loss")
    ax2.set_title("Dynamic GRU (J, Z, NONE) — Loss vs. Epochs", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.suptitle("Training and Validation Loss vs. Epochs", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # Load ONNX sessions & evaluation splits
    s_sess = ort.InferenceSession(str(REPO_ROOT / "models/static_classifier.onnx"), providers=["CPUExecutionProvider"])
    d_sess = ort.InferenceSession(str(REPO_ROOT / "models/dynamic_classifier.onnx"), providers=["CPUExecutionProvider"])

    static_dir = REPO_ROOT / "dataset/processed/static_landmarks"
    dyn_dir = REPO_ROOT / "dataset/processed/dynamic_sequences"

    te_np = np.load(static_dir / "test.npz")
    ce_np = np.load(static_dir / "controlled_eval.npz")
    d_te_np = np.load(dyn_dir / "test.npz")

    X_te, y_te = te_np["X"].astype(np.float32), te_np["y"].astype(np.int64)
    X_ce, y_ce = ce_np["X"].astype(np.float32), ce_np["y"].astype(np.int64)
    Xd_te, yd_te = d_te_np["X"].astype(np.float32), d_te_np["y"].astype(np.int64)

    p_te = _onnx_probs(s_sess, X_te)
    p_ce = _onnx_probs(s_sess, X_ce)
    pd_te = _onnx_probs(d_sess, Xd_te)

    # 3. Confusion Matrix — Normalized Heatmap (Test + Unseen Signer Controlled Eval)
    p3 = ANALYTICS_DIR / "03_confusion_matrix_normalized_heatmap.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(21, 9))
    for ax, yy, probs, title_sub in [
        (ax1, y_te, p_te, "Held-Out Test Split"),
        (ax2, y_ce, p_ce, "Unseen Signer Controlled Eval"),
    ]:
        preds = probs.argmax(axis=1)
        acc = float(np.mean(preds == yy))
        cm = confusion_matrix(yy, preds, labels=list(range(len(static_labels))))
        norm_cm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(norm_cm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(static_labels)))
        ax.set_yticks(range(len(static_labels)))
        ax.set_xticklabels(static_labels, fontsize=8)
        ax.set_yticklabels(static_labels, fontsize=8)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(f"{title_sub} — Acc: {acc:.2%} (n={len(yy)})", fontweight="bold")
        for i in range(len(static_labels)):
            for j in range(len(static_labels)):
                v = norm_cm[i, j]
                if v < 0.01:
                    continue
                ax.text(
                    j,
                    i,
                    f"{v:.2f}" if v < 0.995 else "1.0",
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color="white" if v > 0.55 else "black",
                )
    fig.colorbar(im, ax=[ax1, ax2], fraction=0.02, pad=0.02, label="Row-Normalized Recall")
    fig.suptitle("Normalized Confusion Matrix Heatmaps (Static 24-Class ONNX Model)", fontsize=14, fontweight="bold")
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Class-wise Precision, Recall, F1-Score — Grouped Bar Chart
    p4 = ANALYTICS_DIR / "04_classwise_precision_recall_f1_bar.png"
    rep_te = classification_report(
        y_te, p_te.argmax(axis=1), labels=list(range(len(static_labels))), target_names=static_labels, output_dict=True, zero_division=0
    )
    rep_dyn = classification_report(
        yd_te, pd_te.argmax(axis=1), labels=[0, 1], target_names=["J", "Z"], output_dict=True, zero_division=0
    )
    all_c = static_labels + ["J", "Z"]
    prec = [rep_te[c]["precision"] for c in static_labels] + [rep_dyn[c]["precision"] for c in ["J", "Z"]]
    rec = [rep_te[c]["recall"] for c in static_labels] + [rep_dyn[c]["recall"] for c in ["J", "Z"]]
    f1s = [rep_te[c]["f1-score"] for c in static_labels] + [rep_dyn[c]["f1-score"] for c in ["J", "Z"]]

    fig, ax = plt.subplots(figsize=(16, 5.4))
    x = np.arange(len(all_c))
    w = 0.27
    ax.bar(x - w, prec, width=w, color="#2980b9", label="Precision")
    ax.bar(x, rec, width=w, color="#27ae60", label="Recall")
    ax.bar(x + w, f1s, width=w, color="#8e44ad", label="F1-Score")
    ax.axvline(23.5, color="#7f8c8d", linestyle="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(all_c, fontweight="bold")
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Class-Wise Precision, Recall, and F1-Score Across All 26 ASL Letters (Held-Out Test)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4)

    # Combine Test + Controlled Eval for broad multi-class ROC / PR curves
    y_all_eval = np.concatenate([y_te, y_ce], axis=0)
    p_all_eval = np.concatenate([p_te, p_ce], axis=0)
    n_cls = len(static_labels)
    y_bin = label_binarize(y_all_eval, classes=list(range(n_cls)))

    # 5. ROC Curves with AUC — Multi-class Line Graph
    p5 = ANALYTICS_DIR / "05_roc_curves_with_auc.png"
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_cls):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], p_all_eval[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), p_all_eval.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_cls)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_cls):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_cls
    auc_macro = auc(all_fpr, mean_tpr)

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.plot(fpr_micro, tpr_micro, color="#111111", lw=2.6, label=f"Micro-Average ROC (AUC = {auc_micro:.4f})")
    ax.plot(all_fpr, mean_tpr, color="#e67e22", linestyle="--", lw=2.4, label=f"Macro-Average ROC (AUC = {auc_macro:.4f})")
    focus_letters = ["A", "D", "M", "N", "Q", "S", "T", "R", "V"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(focus_letters)))
    for col, ch in zip(colors, focus_letters, strict=True):
        idx = static_labels.index(ch)
        ax.plot(fpr[idx], tpr[idx], color=col, lw=1.6, alpha=0.88, label=f"Class '{ch}' (AUC = {roc_auc[idx]:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.1, alpha=0.6)
    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Multi-Class ROC Curves with AUC (Combined Test + Unseen Signer Eval, n=5,117)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5)

    # 6. Precision–Recall Curves — Multi-class Line Graph
    p6 = ANALYTICS_DIR / "06_precision_recall_curves.png"
    pr_prec, pr_rec, pr_ap = {}, {}, {}
    for i in range(n_cls):
        pr_prec[i], pr_rec[i], _ = precision_recall_curve(y_bin[:, i], p_all_eval[:, i])
        pr_ap[i] = average_precision_score(y_bin[:, i], p_all_eval[:, i])
    micro_p, micro_r, _ = precision_recall_curve(y_bin.ravel(), p_all_eval.ravel())
    micro_ap = average_precision_score(y_bin, p_all_eval, average="micro")
    macro_ap = float(np.mean(list(pr_ap.values())))

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.plot(micro_r, micro_p, color="#111111", lw=2.6, label=f"Micro-Average PR (AP = {micro_ap:.4f} | Macro AP = {macro_ap:.4f})")
    for col, ch in zip(colors, focus_letters, strict=True):
        idx = static_labels.index(ch)
        ax.plot(pr_rec[idx], pr_prec[idx], color=col, lw=1.7, alpha=0.9, label=f"Class '{ch}' (AP = {pr_ap[idx]:.3f})")
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.04])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Multi-Class Precision–Recall Curves (Combined Test + Unseen Signer Eval, n=5,117)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    saved.append(p6)

    # 7. GRU Sequence Length vs. Model Performance — Line Graph (real PyTorch GRU eval across sequence lengths)
    p7 = ANALYTICS_DIR / "07_gru_sequence_length_vs_performance.png"
    pt_static = _load_pt_static(REPO_ROOT / "training/checkpoints/static/best_static_mlp.pt")
    pt_dynamic = _load_pt_dynamic(REPO_ROOT / "training/checkpoints/dynamic/best_dynamic_gru.pt")
    d_va_np = np.load(dyn_dir / "val.npz")
    Xd_va, yd_va = d_va_np["X"].astype(np.float32), d_va_np["y"].astype(np.int64)

    seq_lengths = [4, 8, 12, 16, 20, 25]
    val_accs_seq, test_accs_seq, test_f1s_seq = [], [], []
    with torch.no_grad():
        for L in seq_lengths:
            pv = pt_dynamic(torch.from_numpy(_resample_seq_len(Xd_va, L))).argmax(dim=1).numpy()
            pte = pt_dynamic(torch.from_numpy(_resample_seq_len(Xd_te, L))).argmax(dim=1).numpy()
            val_accs_seq.append(float(np.mean(pv == yd_va)) * 100.0)
            test_accs_seq.append(float(np.mean(pte == yd_te)) * 100.0)
            test_f1s_seq.append(float(f1_score(yd_te, pte, labels=[0, 1], average="macro")) * 100.0)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.plot(seq_lengths, val_accs_seq, marker="o", lw=2.2, label="Validation Accuracy (%)")
    ax.plot(seq_lengths, test_accs_seq, marker="s", lw=2.2, label="Held-Out Test Accuracy (%)")
    ax.plot(seq_lengths, test_f1s_seq, marker="^", linestyle="--", lw=2.0, label="Held-Out Test Macro F1 (%)")
    for L, ta in zip(seq_lengths, test_accs_seq, strict=True):
        ax.annotate(f"{ta:.1f}%", (L, ta), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.axvline(25, color="#27ae60", linestyle=":", lw=1.6, label="Deployed Length (25 frames)")
    ax.set_xticks(seq_lengths)
    ax.set_ylim(50, 106)
    ax.set_xlabel("Input Sequence Length (Frames Resampled Across Gesture)")
    ax.set_ylabel("Performance (%)")
    ax.set_title("Dynamic GRU Sequence Length vs. Classification Performance (Real J & Z Clips)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    saved.append(p7)

    # 8 & 9. Real PyTorch CPU vs ONNX Runtime CPU Latency Benchmark + Distribution Box Plot
    torch.set_num_threads(1)
    x1_s = X_te[:1]
    x1_d = Xd_te[:1]
    t_pt_s = _bench_pytorch_cpu(pt_static, x1_s, runs=350, warmup=40)
    t_ox_s = _bench_onnx_cpu(s_sess, x1_s, runs=350, warmup=40)
    t_pt_d = _bench_pytorch_cpu(pt_dynamic, x1_d, runs=350, warmup=40)
    t_ox_d = _bench_onnx_cpu(d_sess, x1_d, runs=350, warmup=40)

    # 8. ONNX vs. Original Model Inference Latency — Grouped Bar Chart
    p8 = ANALYTICS_DIR / "08_onnx_vs_original_inference_latency.png"
    models_lbl = ["Static MLP\n(Single Frame, 97-dim)", "Dynamic GRU\n(25-Frame Seq, 90-dim)"]
    pt_means = [float(np.mean(t_pt_s)), float(np.mean(t_pt_d))]
    ox_means = [float(np.mean(t_ox_s)), float(np.mean(t_ox_d))]
    pt_p95 = [float(np.percentile(t_pt_s, 95)), float(np.percentile(t_pt_d, 95))]
    ox_p95 = [float(np.percentile(t_ox_s, 95)), float(np.percentile(t_ox_d, 95))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    gx = np.arange(2)
    bw = 0.34
    b1 = ax1.bar(gx - bw / 2, pt_means, width=bw, color="#e67e22", label="Original PyTorch (.pt, CPU)")
    b2 = ax1.bar(gx + bw / 2, ox_means, width=bw, color="#2980b9", label="Exported ONNX Runtime (CPU)")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f} ms", ha="center", fontsize=9)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(models_lbl, fontweight="bold")
    ax1.set_ylabel("Mean Latency (ms)")
    ax1.set_ylim(0, max(pt_means + ox_means) * 1.25)
    ax1.set_title("Mean Single-Sample Inference Latency", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    b3 = ax2.bar(gx - bw / 2, pt_p95, width=bw, color="#c0392b", label="PyTorch P95 (CPU)")
    b4 = ax2.bar(gx + bw / 2, ox_p95, width=bw, color="#16a085", label="ONNX P95 (CPU)")
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f} ms", ha="center", fontsize=9)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(models_lbl, fontweight="bold")
    ax2.set_ylabel("P95 Latency (ms)")
    ax2.set_ylim(0, max(pt_p95 + ox_p95) * 1.25)
    ax2.set_title("95th-Percentile Tail Inference Latency", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()
    fig.suptitle("ONNX Runtime vs. Original PyTorch Model Inference Latency (CPU)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(p8, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p8)

    # 9. Inference Latency Distribution — Box Plot
    p9 = ANALYTICS_DIR / "09_inference_latency_distribution_boxplot.png"
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    data_box = [t_pt_s, t_ox_s, t_pt_d, t_ox_d]
    box_labels = [
        f"Static PyTorch\n(med={np.median(t_pt_s):.3f} ms)",
        f"Static ONNX\n(med={np.median(t_ox_s):.3f} ms)",
        f"Dynamic PyTorch\n(med={np.median(t_pt_d):.3f} ms)",
        f"Dynamic ONNX\n(med={np.median(t_ox_d):.3f} ms)",
    ]
    bp = ax.boxplot(data_box, tick_labels=box_labels, patch_artist=True, showfliers=False)
    box_colors = ["#f39c12", "#3498db", "#e74c3c", "#2ecc71"]
    for patch, col in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_ylabel("Per-Inference Latency (ms)")
    ax.set_title("Inference Latency Distribution Across 350 Runs (IQR & Whiskers, Outliers Hidden)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(p9, dpi=180)
    plt.close(fig)
    saved.append(p9)

    # 10. Ablation Study: Model Configuration vs. Performance — Grouped Bar Chart
    p10 = ANALYTICS_DIR / "10_ablation_study_configuration_vs_performance.png"
    custom_t = np.load(REPO_ROOT / "dataset/custom/static/letter_t_custom.npz")
    X_lt_te = custom_t["X_test"].astype(np.float32)
    y_lt_te = custom_t["y_test"].astype(np.int64)

    # Evaluate Baseline v1.0.0 ONNX vs Current ONNX (raw) vs Current + T/N Calib vs Current + Conf>=0.85
    base_onnx_path = REPO_ROOT / "models/backup_v1_0_0/static_classifier.onnx"
    b_sess = ort.InferenceSession(str(base_onnx_path), providers=["CPUExecutionProvider"]) if base_onnx_path.is_file() else s_sess

    def _eval_cal(probs_arr: np.ndarray, X_feats: np.ndarray) -> np.ndarray:
        out_preds = np.empty(len(X_feats), dtype=np.int64)
        for idx in range(len(X_feats)):
            pr = probs_arr[idx]
            top_i = int(pr.argmax())
            res = ClassificationResult(
                label=static_labels[top_i],
                confidence=float(pr[top_i]),
                probabilities={lbl: float(pr[k]) for k, lbl in enumerate(static_labels)},
                inference_ms=0.0,
                source="static",
            )
            cal = calibrate_tn_fist_probabilities(res, X_feats[idx])
            out_preds[idx] = static_labels.index(cal.label)
        return out_preds

    pb_te = _onnx_probs(b_sess, X_te)
    pb_ce = _onnx_probs(b_sess, X_ce)
    pb_lt = _onnx_probs(b_sess, X_lt_te)
    p_lt = _onnx_probs(s_sess, X_lt_te)

    cal_te = _eval_cal(p_te, X_te)
    cal_ce = _eval_cal(p_ce, X_ce)
    cal_lt = _eval_cal(p_lt, X_lt_te)

    def _acc_gated(probs_arr: np.ndarray, y_true: np.ndarray, thr: float = 0.85) -> float:
        m = probs_arr.max(axis=1) >= thr
        return float(np.mean(probs_arr.argmax(axis=1)[m] == y_true[m])) * 100.0 if np.any(m) else 0.0

    configs = [
        "Baseline v1.0\n(No Custom T)",
        "+ Multi-Signer\n& LetterT Train",
        "+ Palm T/N\nTie-Breaker",
        "+ Confidence\nGate (>=0.85)",
    ]
    acc_test_ab = [
        float(np.mean(pb_te.argmax(axis=1) == y_te)) * 100.0,
        float(np.mean(p_te.argmax(axis=1) == y_te)) * 100.0,
        float(np.mean(cal_te == y_te)) * 100.0,
        _acc_gated(p_te, y_te, 0.85),
    ]
    acc_ctrl_ab = [
        float(np.mean(pb_ce.argmax(axis=1) == y_ce)) * 100.0,
        float(np.mean(p_ce.argmax(axis=1) == y_ce)) * 100.0,
        float(np.mean(cal_ce == y_ce)) * 100.0,
        _acc_gated(p_ce, y_ce, 0.85),
    ]
    acc_lt_ab = [
        float(np.mean(pb_lt.argmax(axis=1) == y_lt_te)) * 100.0,
        float(np.mean(p_lt.argmax(axis=1) == y_lt_te)) * 100.0,
        float(np.mean(cal_lt == y_lt_te)) * 100.0,
        _acc_gated(p_lt, y_lt_te, 0.85),
    ]

    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    ax_idx = np.arange(len(configs))
    aw = 0.25
    bars_a = ax.bar(ax_idx - aw, acc_test_ab, width=aw, color="#3498db", label="Held-Out Test (24 Classes, n=678)")
    bars_b = ax.bar(ax_idx, acc_ctrl_ab, width=aw, color="#9b59b6", label="Unseen Signer Controlled Eval (n=4,439)")
    bars_c = ax.bar(ax_idx + aw, acc_lt_ab, width=aw, color="#2ecc71", label="Custom Signer Held-Out Letter T (n=316)")
    for b in list(bars_a) + list(bars_b) + list(bars_c):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=8.2)
    ax.set_xticks(ax_idx)
    ax.set_xticklabels(configs, fontweight="bold")
    ax.set_ylim(0, 113)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Ablation Study: Model Configuration vs. Accuracy Across Evaluation Splits", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(p10, dpi=180)
    plt.close(fig)
    saved.append(p10)

    return saved


if __name__ == "__main__":
    paths = generate_all_analytics()
    print(f"Generated {len(paths)} analytics figures in {ANALYTICS_DIR}:")
    for p in paths:
        print(" -", p.name)
