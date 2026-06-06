"""Stable-Baselines3 checkpoint controller adapter."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO, SAC

from .base import ControllerContext
from sim.config import DifferentiatedFeedbackSpec
from sim.differentiated_feedback import DifferentiatedFeedbackObserver


ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
}


class SB3CheckpointController:
    """Wrap a trained SB3 policy so it can be routed like any other controller."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        algorithm: str = "PPO",
        name: str = "sb3_checkpoint",
        label: str | None = None,
        vecnormalize_path: str | Path | None = None,
        normalize_action: bool = True,
        action_low: list[float] | None = None,
        action_high: list[float] | None = None,
        observation_mode: str = "absolute",
        observation_feedback: dict[str, Any] | None = None,
        deterministic: bool = True,
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.label = label or name
        self.checkpoint_path = Path(checkpoint_path)
        self.algorithm = algorithm.upper()
        self.vecnormalize_path = Path(vecnormalize_path) if vecnormalize_path else None
        self.normalize_action = bool(normalize_action)
        self.action_low = np.asarray(action_low, dtype=np.float64) if action_low else None
        self.action_high = np.asarray(action_high, dtype=np.float64) if action_high else None
        self.observation_mode = observation_mode
        self.observation_feedback_spec = DifferentiatedFeedbackSpec.from_dict(observation_feedback or {})
        if self.observation_feedback_spec.enabled:
            self.observation_feedback_spec = DifferentiatedFeedbackSpec(
                enabled=True,
                true_weight_start=0.0,
                true_weight_end=0.0,
                decay_steps=1,
                warmup_steps=0,
                reset_to_truth=False,
                filter_alpha=self.observation_feedback_spec.filter_alpha,
            )
        self._differentiated_feedback: DifferentiatedFeedbackObserver | None = None
        self.target_position = np.zeros(3, dtype=np.float64)
        self.deterministic = bool(deterministic)
        self.device = device
        self.last_policy_observation_raw: np.ndarray | None = None
        self.model = self._load_model()
        self.vecnormalize = self._load_vecnormalize()

    def reset(self, context: ControllerContext) -> None:
        self._differentiated_feedback = DifferentiatedFeedbackObserver(
            spec=self.observation_feedback_spec,
            dt=float(context.dt),
        )
        self.last_policy_observation_raw = None

    def compute_action(
        self,
        observation: np.ndarray,
        context: ControllerContext,
    ) -> np.ndarray:
        raw_observation = self._controller_observation(observation)
        self.last_policy_observation_raw = raw_observation.copy()
        model_observation = self._normalize_observation(raw_observation)
        action, _ = self.model.predict(model_observation, deterministic=self.deterministic)
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if self.normalize_action:
            action = self._unnormalize_action(action, context)
        return np.clip(action, context.action_space.low, context.action_space.high)

    def set_target_position(self, target_position) -> None:
        target = np.asarray(target_position, dtype=np.float64)
        if (
            self.observation_feedback_spec.enabled
            and self._differentiated_feedback is not None
            and not np.allclose(target, self.target_position, atol=1e-9, rtol=0.0)
        ):
            self._differentiated_feedback.reset()
            self.last_policy_observation_raw = None
        self.target_position = target

    def _load_model(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unsupported SB3 algorithm for controller: {self.algorithm}")
        return ALGORITHMS[self.algorithm].load(str(self.checkpoint_path), device=self.device)

    def _load_vecnormalize(self):
        if self.vecnormalize_path is None:
            return None
        with self.vecnormalize_path.open("rb") as file:
            return pickle.load(file)

    def _normalize_observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        vecnormalize = self.vecnormalize
        if vecnormalize is None or not getattr(vecnormalize, "norm_obs", False):
            return obs
        obs_rms = vecnormalize.obs_rms
        normalized = (obs - obs_rms.mean) / np.sqrt(obs_rms.var + vecnormalize.epsilon)
        return np.clip(normalized, -vecnormalize.clip_obs, vecnormalize.clip_obs).astype(np.float32)

    def _controller_observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64).copy()
        if self.observation_mode == "target_relative":
            obs[0:3] = obs[0:3] - self.target_position
        if self._differentiated_feedback is None:
            return obs
        obs = self._differentiated_feedback.apply(obs)
        return obs

    def _unnormalize_action(self, action: np.ndarray, context: ControllerContext) -> np.ndarray:
        normalized = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        low = (
            self.action_low
            if self.action_low is not None
            else np.asarray(context.action_space.low, dtype=np.float64)
        )
        high = (
            self.action_high
            if self.action_high is not None
            else np.asarray(context.action_space.high, dtype=np.float64)
        )
        return low + 0.5 * (normalized + 1.0) * (high - low)


def make_sb3_controller_factory(spec: dict[str, Any]):
    """Return a zero-argument factory suitable for WebSimulation.controllers."""

    def _factory() -> SB3CheckpointController:
        return SB3CheckpointController(
            checkpoint_path=spec["checkpoint_path"],
            algorithm=spec.get("algorithm", "PPO"),
            name=spec["id"],
            label=spec.get("label"),
            vecnormalize_path=spec.get("vecnormalize_path"),
            normalize_action=bool(spec.get("normalize_action", True)),
            action_low=spec.get("action_low"),
            action_high=spec.get("action_high"),
            observation_mode=str(spec.get("observation_mode", "absolute")),
            observation_feedback=spec.get("observation_feedback"),
            deterministic=bool(spec.get("deterministic", True)),
            device=str(spec.get("device", "cpu")),
        )

    return _factory
