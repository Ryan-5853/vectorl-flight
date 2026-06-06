"""Controller abstractions shared by PID, LQR, neural policies, and callers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ControllerContext:
    """Simulation interface data exposed to a controller."""

    dt: float
    max_steps: int
    observation_space: spaces.Space
    action_space: spaces.Space
    observation_fields: list[dict[str, Any]]
    action_fields: list[dict[str, Any]]
    config: Any

    @classmethod
    def from_env(cls, env: Any) -> "ControllerContext":
        if not hasattr(env, "control_interface"):
            raise TypeError("Environment must expose control_interface().")
        interface = env.control_interface()
        return cls(
            dt=float(interface["dt"]),
            max_steps=int(interface["max_steps"]),
            observation_space=interface["observation_space"],
            action_space=interface["action_space"],
            observation_fields=list(interface["observation_fields"]),
            action_fields=list(interface["action_fields"]),
            config=interface["config"],
        )


class Controller(Protocol):
    """Minimal controller contract: observation in, action out."""

    name: str

    def reset(self, context: ControllerContext) -> None:
        """Clear episode-local controller state."""

    def compute_action(
        self,
        observation: FloatArray,
        context: ControllerContext,
    ) -> FloatArray:
        """Return an action compatible with ``context.action_space``."""


class CallableController:
    """Adapter for simple functions or neural-network policy callables."""

    def __init__(self, fn, name: str = "callable_controller") -> None:
        self.fn = fn
        self.name = name

    def reset(self, context: ControllerContext) -> None:
        del context

    def compute_action(
        self,
        observation: FloatArray,
        context: ControllerContext,
    ) -> FloatArray:
        return np.asarray(self.fn(observation, context), dtype=np.float64)

