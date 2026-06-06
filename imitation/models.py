"""PyTorch policies used by supervised imitation training."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _activation(name: str) -> type[nn.Module]:
    normalized = name.lower()
    if normalized == "tanh":
        return nn.Tanh
    if normalized == "gelu":
        return nn.GELU
    if normalized == "silu":
        return nn.SiLU
    if normalized == "elu":
        return nn.ELU
    return nn.ReLU


class MLPImitationPolicy(nn.Module):
    """Feed-forward observation-to-action policy."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = int(observation_dim)
        activation_cls = _activation(activation)
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, int(hidden_size)))
            layers.append(activation_cls())
            input_dim = int(hidden_size)
        layers.append(nn.Linear(input_dim, int(action_dim)))
        self.network = nn.Sequential(*layers)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation)


class GRUImitationPolicy(nn.Module):
    """Sequence policy trained with teacher-forced observation windows."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=int(observation_dim),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.head = nn.Linear(int(hidden_size), int(action_dim))

    def forward(
        self,
        observation: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        output, next_hidden = self.gru(observation, hidden)
        action = self.head(output)
        if hidden is None:
            return action
        return action, next_hidden
