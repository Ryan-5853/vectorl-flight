"""Controller adapter for supervised imitation checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .base import ControllerContext
from imitation.models import GRUImitationPolicy, MLPImitationPolicy
from sim.config import DifferentiatedFeedbackSpec
from sim.differentiated_feedback import DifferentiatedFeedbackObserver


class MultiTaskMLP(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_sizes: list[int],
        activation: str,
    ) -> None:
        super().__init__()
        activation_cls = _activation_class(activation)
        layers: list[nn.Module] = []
        input_dim = observation_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, int(hidden_size)))
            layers.append(activation_cls())
            input_dim = int(hidden_size)
        self.encoder = nn.Sequential(*layers)
        self.action_head = nn.Linear(input_dim, action_dim)
        self.observation_head = nn.Linear(input_dim, observation_dim)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(observation)
        return self.action_head(encoded), self.observation_head(encoded)


class MultiTaskGRU(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=observation_dim,
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.action_head = nn.Linear(int(hidden_size), action_dim)
        self.observation_head = nn.Linear(int(hidden_size), observation_dim)

    def forward(
        self,
        observation: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output, next_hidden = self.gru(observation, hidden)
        action = self.action_head(output)
        true_observation = self.observation_head(output)
        if hidden is None:
            return action, true_observation
        return action, true_observation, next_hidden


class ImitationCheckpointController:
    """Load a supervised imitation `.pt` checkpoint as a controller."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        name: str = "imitation_checkpoint",
        label: str | None = None,
        observation_mode: str = "absolute",
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.label = label or name
        self.checkpoint_path = Path(checkpoint_path)
        self.observation_mode = observation_mode
        self.target_position = np.zeros(3, dtype=np.float64)
        self.last_policy_observation_raw: np.ndarray | None = None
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
        raw_observation = self._controller_observation(observation)
        self.last_policy_observation_raw = raw_observation.copy()
        obs = (raw_observation.astype(np.float32) - self.observation_mean) / self.observation_std
        with torch.no_grad():
            if isinstance(self.model, GRUImitationPolicy):
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
                if self._hidden is None:
                    self._hidden = zero_gru_hidden(self.model.gru, batch_size=1, device=self.device)
                action_tensor, self._hidden = self.model(tensor, self._hidden)
                normalized = action_tensor[0, -1].detach().cpu().numpy()
            else:
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
                normalized = self.model(tensor)[0].detach().cpu().numpy()
        action = normalized * self.action_std + self.action_mean
        return np.clip(action.astype(np.float64), context.action_space.low, context.action_space.high)

    def set_target_position(self, target_position) -> None:
        self.target_position = np.asarray(target_position, dtype=np.float64)

    def _controller_observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64).copy()
        if self.observation_mode == "target_relative":
            obs[0:3] = obs[0:3] - self.target_position
        return obs


class DifferentiatedStudentCheckpointController:
    """Load a differentiated student `.pt` checkpoint as a controller."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        name: str = "differentiated_student_checkpoint",
        label: str | None = None,
        observation_mode: str = "absolute",
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.label = label or name
        self.checkpoint_path = Path(checkpoint_path)
        self.observation_mode = observation_mode
        self.target_position = np.zeros(3, dtype=np.float64)
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.metadata: dict[str, Any] = dict(payload.get("metadata", {}))
        full_config = dict(self.metadata.get("config", {}))
        model_cfg = dict(full_config.get("model", {}))
        observer_cfg = dict(full_config.get("observer", {}))
        observation_dim = int(self.metadata["observation_dim"])
        action_dim = int(self.metadata["action_dim"])
        architecture = str(model_cfg.get("architecture", "mlp")).lower()
        if architecture == "rnn":
            self.model = MultiTaskGRU(
                observation_dim,
                action_dim,
                hidden_size=int(model_cfg.get("hidden_size", 128)),
                num_layers=int(model_cfg.get("num_layers", 1)),
                dropout=float(model_cfg.get("dropout", 0.0)),
            )
        else:
            self.model = MultiTaskMLP(
                observation_dim,
                action_dim,
                hidden_sizes=list(model_cfg.get("hidden_sizes", [256, 256])),
                activation=str(model_cfg.get("activation", "relu")),
            )
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.student_observation_mean = np.asarray(
            payload["student_observation_mean"],
            dtype=np.float32,
        )
        self.student_observation_std = np.asarray(
            payload["student_observation_std"],
            dtype=np.float32,
        )
        self.teacher_action_mean = np.asarray(payload["teacher_action_mean"], dtype=np.float32)
        self.teacher_action_std = np.asarray(payload["teacher_action_std"], dtype=np.float32)
        self.observer_dt = float(observer_cfg.get("dt", 0.02))
        self.observer_spec = DifferentiatedFeedbackSpec(
            enabled=True,
            true_weight_start=0.0,
            true_weight_end=0.0,
            decay_steps=1,
            warmup_steps=0,
            reset_to_truth=bool(observer_cfg.get("reset_to_truth", False)),
            filter_alpha=float(observer_cfg.get("filter_alpha", 1.0)),
        )
        self._observer: DifferentiatedFeedbackObserver | None = None
        self._hidden: torch.Tensor | None = None
        self.last_policy_observation_raw: np.ndarray | None = None

    def reset(self, context: ControllerContext) -> None:
        self._observer = DifferentiatedFeedbackObserver(
            spec=self.observer_spec,
            dt=float(getattr(context, "dt", self.observer_dt)),
        )
        self._hidden = None
        self.last_policy_observation_raw = None

    def compute_action(
        self,
        observation: np.ndarray,
        context: ControllerContext,
    ) -> np.ndarray:
        raw_observation = self._controller_observation(observation)
        if self._observer is None:
            self.reset(context)
        assert self._observer is not None
        student_observation = self._observer.apply(raw_observation)
        self.last_policy_observation_raw = student_observation.copy()
        obs = (
            student_observation.astype(np.float32) - self.student_observation_mean
        ) / self.student_observation_std
        with torch.no_grad():
            if isinstance(self.model, MultiTaskGRU):
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
                if self._hidden is None:
                    self._hidden = zero_gru_hidden(self.model.gru, batch_size=1, device=self.device)
                action_tensor, _, self._hidden = self.model(tensor, self._hidden)
                normalized_action = action_tensor[0, -1].detach().cpu().numpy()
            else:
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
                action_tensor, _ = self.model(tensor)
                normalized_action = action_tensor[0].detach().cpu().numpy()
        action = normalized_action * self.teacher_action_std + self.teacher_action_mean
        return np.clip(action.astype(np.float64), context.action_space.low, context.action_space.high)

    def set_target_position(self, target_position) -> None:
        target = np.asarray(target_position, dtype=np.float64)
        if (
            self._observer is not None
            and not np.allclose(target, self.target_position, atol=1e-9, rtol=0.0)
        ):
            self._observer.reset()
            self._hidden = None
            self.last_policy_observation_raw = None
        self.target_position = target

    def _controller_observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64).copy()
        if self.observation_mode == "target_relative":
            obs[0:3] = obs[0:3] - self.target_position
        return obs


def make_imitation_controller_factory(spec: dict[str, Any]):
    """Return a zero-argument factory suitable for WebSimulation.controllers."""

    def _factory() -> ImitationCheckpointController:
        return ImitationCheckpointController(
            checkpoint_path=spec["checkpoint_path"],
            name=spec["id"],
            label=spec.get("label"),
            observation_mode=str(spec.get("observation_mode", "absolute")),
            device=str(spec.get("device", "cpu")),
        )

    return _factory


def make_differentiated_student_controller_factory(spec: dict[str, Any]):
    """Return a zero-argument factory suitable for WebSimulation.controllers."""

    def _factory() -> DifferentiatedStudentCheckpointController:
        return DifferentiatedStudentCheckpointController(
            checkpoint_path=spec["checkpoint_path"],
            name=spec["id"],
            label=spec.get("label"),
            observation_mode=str(spec.get("observation_mode", "absolute")),
            device=str(spec.get("device", "cpu")),
        )

    return _factory


def _activation_class(name: str) -> type[nn.Module]:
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


def zero_gru_hidden(gru: nn.GRU, *, batch_size: int, device: torch.device) -> torch.Tensor:
    directions = 2 if gru.bidirectional else 1
    return torch.zeros(
        (gru.num_layers * directions, batch_size, gru.hidden_size),
        dtype=torch.float32,
        device=device,
    )
