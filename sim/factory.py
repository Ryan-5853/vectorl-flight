"""Factories for assembling reusable simulation environments from config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import SimulationConfig, load_yaml
from .dynamics import RigidBody3DDynamics
from .env import FlightSimulationEnv
from .interfaces import DynamicsModel, TaskSpec
from .tasks import HoverTask, HoverTaskConfig
from .torch_backend import (
    TensorFlightSimulationEnv,
    TensorHoverTask,
    TensorRigidBody3DDynamics,
)


def build_task(config: SimulationConfig, raw_config: dict[str, Any]) -> TaskSpec:
    if config.task == "spatial_hover":
        return HoverTask(
            sim_config=config,
            task_config=HoverTaskConfig.from_dict(raw_config),
        )
    raise ValueError(f"Unknown simulation task: {config.task}")


def build_simulation_env(
    path: str | Path,
    *,
    dynamics: DynamicsModel | None = None,
    use_gpu_sampling: bool = False,
) -> FlightSimulationEnv | TensorFlightSimulationEnv:
    raw_config = load_yaml(path)
    config = SimulationConfig.from_dict(raw_config)
    if use_gpu_sampling:
        if dynamics is not None:
            raise ValueError("Custom NumPy dynamics cannot be used with GPU sampling.")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        task_config = HoverTaskConfig.from_dict(raw_config)
        task = TensorHoverTask(
            sim_config=config,
            task_config=task_config,
            device=device,
        )
        return TensorFlightSimulationEnv(
            config=config,
            task=task,
            dynamics=TensorRigidBody3DDynamics(),
            device=device,
        )
    task = build_task(config, raw_config)
    return FlightSimulationEnv(
        config=config,
        task=task,
        dynamics=dynamics or RigidBody3DDynamics(),
    )
