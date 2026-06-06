"""Controller adapter for supervised imitation checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .base import ControllerContext
from imitation.models import GRUImitationPolicy, MLPImitationPolicy


class ImitationCheckpointController:
    """Load a supervised imitation `.pt` checkpoint as a controller."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        name: str = "imitation_checkpoint",
        label: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.label = label or name
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.metadata: dict[str, Any] = dict(payload.get("metadata", {}))
        model_cfg = dict(self.metadata.get("model", {}))
        observation_dim = int(self.metadata["observation_dim"])
        action_dim = int(self.metadata["action_dim"])
        architecture = str(model_cfg.get("architecture", "mlp")).lower()
        if architecture == "rnn":
            self.model = GRUImitationPolicy(
                observation_dim,
                action_dim,
                hidden_size=int(model_cfg.get("hidden_size", 128)),
                num_layers=int(model_cfg.get("num_layers", 1)),
                dropout=float(model_cfg.get("dropout", 0.0)),
            )
        else:
            self.model = MLPImitationPolicy(
                observation_dim,
                action_dim,
                hidden_sizes=list(model_cfg.get("hidden_sizes", [256, 256])),
                activation=str(model_cfg.get("activation", "relu")),
            )
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.observation_mean = np.asarray(payload["observation_mean"], dtype=np.float32)
        self.observation_std = np.asarray(payload["observation_std"], dtype=np.float32)
        self.action_mean = np.asarray(payload["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(payload["action_std"], dtype=np.float32)
        self._hidden: torch.Tensor | None = None

    def reset(self, context: ControllerContext) -> None:
        del context
        self._hidden = None

    def compute_action(
        self,
        observation: np.ndarray,
        context: ControllerContext,
    ) -> np.ndarray:
        obs = (np.asarray(observation, dtype=np.float32) - self.observation_mean) / self.observation_std
        with torch.no_grad():
            if isinstance(self.model, GRUImitationPolicy):
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
                action_tensor, self._hidden = self.model(tensor, self._hidden)
                normalized = action_tensor[0, -1].detach().cpu().numpy()
            else:
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
                normalized = self.model(tensor)[0].detach().cpu().numpy()
        action = normalized * self.action_std + self.action_mean
        return np.clip(action.astype(np.float64), context.action_space.low, context.action_space.high)
