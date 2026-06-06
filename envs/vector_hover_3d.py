"""Backward-compatible entry points for the spatial hover task.

New code should import the reusable component from ``sim`` and assemble tasks,
dynamics models, and learning configurations explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sim import (
    FlightSimulationEnv,
    HoverTask,
    HoverTaskConfig,
    RigidBody3DDynamics,
    SimulationConfig,
    build_simulation_env,
)


class VectorHover3DConfig(SimulationConfig):
    """Compatibility alias for older imports."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VectorHover3DConfig":
        config = SimulationConfig.from_dict(data)
        return cls(
            name=config.name,
            task=config.task,
            dt=config.dt,
            max_steps=config.max_steps,
            vehicle=config.vehicle,
            actuation=config.actuation,
            disturbance=config.disturbance,
            observer=config.observer,
            differentiated_feedback=config.differentiated_feedback,
        )


class VectorHover3DEnv(FlightSimulationEnv):
    """Spatial hover environment assembled from the reusable simulator."""

    def __init__(
        self,
        config: VectorHover3DConfig | None = None,
        raw_task_config: dict[str, Any] | None = None,
    ) -> None:
        sim_config = config or VectorHover3DConfig()
        task = HoverTask(
            sim_config=sim_config,
            task_config=HoverTaskConfig.from_dict(raw_task_config or {}),
        )
        super().__init__(
            config=sim_config,
            task=task,
            dynamics=RigidBody3DDynamics(),
        )


def make_vector_hover_3d_env(
    config_path: str | Path,
    *,
    use_gpu_sampling: bool = False,
) -> FlightSimulationEnv:
    return build_simulation_env(config_path, use_gpu_sampling=use_gpu_sampling)
