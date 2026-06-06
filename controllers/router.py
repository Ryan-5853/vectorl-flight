"""Routing layer between simulation environments and controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .base import Controller, ControllerContext


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ControllerStep:
    observation: FloatArray
    action: FloatArray
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class ControllerRouter:
    """Connect a controller to any env exposing ``control_interface``."""

    def __init__(self, env: Any, controller: Controller) -> None:
        self.env = env
        self.controller = controller
        self.context = ControllerContext.from_env(env)
        self.last_observation: FloatArray | None = None
        self.last_info: dict[str, Any] | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        self.controller.reset(self.context)
        self.last_observation = np.asarray(observation, dtype=np.float64)
        self.last_info = dict(info)
        return self.last_observation, self.last_info

    def compute_action(self, observation: FloatArray | None = None) -> FloatArray:
        if observation is None:
            if self.last_observation is None:
                raise RuntimeError("Router must be reset before compute_action().")
            observation = self.last_observation
        action = np.asarray(
            self.controller.compute_action(
                np.asarray(observation, dtype=np.float64),
                self.context,
            ),
            dtype=np.float64,
        )
        return np.clip(action, self.context.action_space.low, self.context.action_space.high)

    def step(self, action: FloatArray | None = None) -> ControllerStep:
        if action is None:
            action = self.compute_action()
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.last_observation = np.asarray(observation, dtype=np.float64)
        self.last_info = dict(info)
        return ControllerStep(
            observation=self.last_observation,
            action=np.asarray(action, dtype=np.float64),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def rollout(
        self,
        *,
        max_steps: int | None = None,
        seed: int | None = None,
    ) -> list[ControllerStep]:
        self.reset(seed=seed)
        limit = max_steps if max_steps is not None else self.context.max_steps
        steps: list[ControllerStep] = []
        for _ in range(limit):
            step = self.step()
            steps.append(step)
            if step.terminated or step.truncated:
                break
        return steps

