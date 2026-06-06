"""Extension interfaces for tasks and dynamics models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .config import SimulationConfig
from .state import RigidBodyState


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class StepResult:
    state: RigidBodyState
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class DynamicsModel(Protocol):
    """Physical propagation model used by the common simulator."""

    def step(
        self,
        state: RigidBodyState,
        action: FloatArray,
        config: SimulationConfig,
    ) -> RigidBodyState:
        """Advance the physical state by one simulator time step."""


class TaskSpec(Protocol):
    """Task-specific reset, reward, and termination contract."""

    @property
    def observation_space(self) -> spaces.Space[FloatArray]:
        """Observation bounds exposed to Gymnasium callers."""

    @property
    def action_space(self) -> spaces.Space[FloatArray]:
        """Action bounds exposed to Gymnasium callers."""

    def reset_state(
        self,
        rng: np.random.Generator,
        options: dict[str, Any] | None = None,
    ) -> RigidBodyState:
        """Sample the initial state for one episode."""

    def observe(self, state: RigidBodyState) -> FloatArray:
        """Return the task-specific observation for a physical state."""

    def evaluate(
        self,
        previous_state: RigidBodyState,
        action: FloatArray,
        state: RigidBodyState,
        step_count: int,
    ) -> StepResult:
        """Compute reward, termination, truncation, and diagnostic info."""
