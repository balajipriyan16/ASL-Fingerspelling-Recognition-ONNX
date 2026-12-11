"""PyTorch Static MLP Classifier for 24 static ASL fingerspelling classes (A-I, K-Y)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class StaticMLPConfig:
    """Architecture hyperparameters for StaticMLP."""

    input_dim: int = 97
    num_classes: int = 24
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    dropout: float = 0.25
    use_batchnorm: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d


class StaticMLP(nn.Module):
    """Multi-Layer Perceptron for single-frame geometric hand landmark classification."""

    def __init__(self, config: StaticMLPConfig | None = None) -> None:
        super().__init__()
        self.config = config or StaticMLPConfig()

        layers: list[nn.Module] = []
        in_features = self.config.input_dim
        for hidden_dim in self.config.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            if self.config.use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if self.config.dropout > 0.0:
                layers.append(nn.Dropout(p=self.config.dropout))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, self.config.num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Expected input shape (batch, {self.config.input_dim}), got {tuple(x.shape)}."
            )
        return self.network(x)
