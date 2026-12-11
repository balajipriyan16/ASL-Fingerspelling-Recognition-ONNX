"""PyTorch Dynamic Sequence Classifiers (GRU primary + modular LSTM/1D-CNN comparison) for J & Z."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class DynamicModelConfig:
    """Architecture hyperparameters for dynamic sequence classification."""

    architecture: str = "gru"  # 'gru', 'lstm', or 'tcn1d'
    input_dim: int = 90
    sequence_length: int = 25
    num_classes: int = 2
    hidden_dim: int = 96
    num_layers: int = 2
    dropout: float = 0.25
    bidirectional: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class DynamicGRU(nn.Module):
    """Primary GRU sequence model for dynamic ASL letters (J and Z)."""

    def __init__(self, config: DynamicModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or DynamicModelConfig()
        gru_dropout = self.config.dropout if self.config.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.config.input_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=self.config.bidirectional,
        )
        direction_mult = 2 if self.config.bidirectional else 1
        feat_dim = self.config.hidden_dim * direction_mult
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(64, self.config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[2] != self.config.input_dim:
            raise ValueError(
                f"Expected input shape (batch, seq_len, {self.config.input_dim}), got {tuple(x.shape)}."
            )
        out, _ = self.gru(x)
        # Mean + final-step pooling preserves both full trajectory and end posture (ONNX-friendly).
        pooled = 0.5 * out[:, -1, :] + 0.5 * out.mean(dim=1)
        return self.head(pooled)


class DynamicLSTM(nn.Module):
    """Modular LSTM baseline for comparing sequence models against DynamicGRU."""

    def __init__(self, config: DynamicModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or DynamicModelConfig(architecture="lstm")
        lstm_dropout = self.config.dropout if self.config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.config.input_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=self.config.bidirectional,
        )
        direction_mult = 2 if self.config.bidirectional else 1
        feat_dim = self.config.hidden_dim * direction_mult
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(feat_dim, self.config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[2] != self.config.input_dim:
            raise ValueError(
                f"Expected input shape (batch, seq_len, {self.config.input_dim}), got {tuple(x.shape)}."
            )
        out, _ = self.lstm(x)
        pooled = 0.5 * out[:, -1, :] + 0.5 * out.mean(dim=1)
        return self.head(pooled)


class DynamicTemporalCNN(nn.Module):
    """Modular 1D Temporal CNN baseline for comparing against DynamicGRU."""

    def __init__(self, config: DynamicModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or DynamicModelConfig(architecture="tcn1d")
        c = self.config.hidden_dim
        self.conv = nn.Sequential(
            nn.Conv1d(self.config.input_dim, c, kernel_size=3, padding=1),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Conv1d(c, c, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(c, self.config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[2] != self.config.input_dim:
            raise ValueError(
                f"Expected input shape (batch, seq_len, {self.config.input_dim}), got {tuple(x.shape)}."
            )
        feats = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.fc(feats)


def build_dynamic_model(config: DynamicModelConfig | None = None) -> nn.Module:
    """Factory creating the configured dynamic sequence architecture."""
    cfg = config or DynamicModelConfig()
    arch = cfg.architecture.lower()
    if arch == "gru":
        return DynamicGRU(cfg)
    if arch == "lstm":
        return DynamicLSTM(cfg)
    if arch in {"tcn1d", "cnn1d"}:
        return DynamicTemporalCNN(cfg)
    raise ValueError(f"Unsupported dynamic architecture {cfg.architecture!r}.")
