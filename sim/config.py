"""Configuration dataclasses for the reusable simulator component."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class VehicleParams:
    mass: float = 1.5
    gravity: float = 9.81
    inertia: tuple[float, float, float] = (0.05, 0.05, 0.08)
    thrust_arm: tuple[float, float, float] = (0.0, 0.0, -0.25)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VehicleParams":
        inertia = tuple(float(x) for x in data.get("inertia", cls.inertia))
        if len(inertia) != 3:
            raise ValueError("vehicle.inertia must contain exactly three values.")
        thrust_arm = tuple(float(x) for x in data.get("thrust_arm", cls.thrust_arm))
        if len(thrust_arm) != 3:
            raise ValueError("vehicle.thrust_arm must contain exactly three values.")
        return cls(
            mass=float(data.get("mass", cls.mass)),
            gravity=float(data.get("gravity", cls.gravity)),
            inertia=inertia,
            thrust_arm=thrust_arm,
        )


@dataclass(frozen=True)
class ActuationSpec:
    thrust_min: float = 0.0
    thrust_max: float = 30.0
    control_limit: float = 0.35

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActuationSpec":
        return cls(
            thrust_min=float(data.get("thrust_min", cls.thrust_min)),
            thrust_max=float(data.get("thrust_max", cls.thrust_max)),
            control_limit=float(data.get("control_limit", cls.control_limit)),
        )


@dataclass(frozen=True)
class DisturbanceSpec:
    """Small stochastic environment disturbance applied by the Gym adapter."""

    force_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    force_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DisturbanceSpec":
        force_std = _triple(data.get("force_std", cls.force_std), "disturbance.force_std")
        torque_std = _triple(data.get("torque_std", cls.torque_std), "disturbance.torque_std")
        force_bias = _triple(data.get("force_bias", cls.force_bias), "disturbance.force_bias")
        torque_bias = _triple(data.get("torque_bias", cls.torque_bias), "disturbance.torque_bias")
        return cls(
            force_std=force_std,
            torque_std=torque_std,
            force_bias=force_bias,
            torque_bias=torque_bias,
        )


@dataclass(frozen=True)
class ObserverSpec:
    """Bias and stochastic error applied to returned observations."""

    observation_bias: tuple[float, ...] = (0.0,) * 13
    observation_std: tuple[float, ...] = (0.0,) * 13

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObserverSpec":
        bias = _observation_vector(data, "bias", cls.observation_bias)
        std = _observation_vector(data, "std", cls.observation_std)
        return cls(observation_bias=bias, observation_std=std)

    @property
    def enabled(self) -> bool:
        return any(self.observation_bias) or any(self.observation_std)


@dataclass(frozen=True)
class DifferentiatedFeedbackSpec:
    """Replace measured rates with delayed finite-difference estimates."""

    enabled: bool = False
    true_weight_start: float = 1.0
    true_weight_end: float = 0.0
    decay_steps: int = 1_000_000
    warmup_steps: int = 0
    reset_to_truth: bool = True
    filter_alpha: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DifferentiatedFeedbackSpec":
        return cls(
            enabled=bool(data.get("enabled", cls.enabled)),
            true_weight_start=float(data.get("true_weight_start", cls.true_weight_start)),
            true_weight_end=float(data.get("true_weight_end", cls.true_weight_end)),
            decay_steps=max(1, int(data.get("decay_steps", cls.decay_steps))),
            warmup_steps=max(0, int(data.get("warmup_steps", cls.warmup_steps))),
            reset_to_truth=bool(data.get("reset_to_truth", cls.reset_to_truth)),
            filter_alpha=_clamp(float(data.get("filter_alpha", cls.filter_alpha)), 0.0, 1.0),
        )

    def true_weight(self, sample_step: int) -> float:
        if not self.enabled:
            return 1.0
        if sample_step <= self.warmup_steps:
            return self.true_weight_start
        progress = min(1.0, max(0.0, (sample_step - self.warmup_steps) / self.decay_steps))
        return self.true_weight_start + progress * (self.true_weight_end - self.true_weight_start)


@dataclass(frozen=True)
class SimulationConfig:
    """Simulator-level settings that are independent from learning algorithms."""

    name: str = "vector_hover_3d"
    task: str = "spatial_hover"
    dt: float = 0.02
    max_steps: int = 800
    vehicle: VehicleParams = field(default_factory=VehicleParams)
    actuation: ActuationSpec = field(default_factory=ActuationSpec)
    disturbance: DisturbanceSpec = field(default_factory=DisturbanceSpec)
    observer: ObserverSpec = field(default_factory=ObserverSpec)
    differentiated_feedback: DifferentiatedFeedbackSpec = field(default_factory=DifferentiatedFeedbackSpec)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulationConfig":
        env_cfg = data.get("env", {})
        return cls(
            name=str(env_cfg.get("name", cls.name)),
            task=str(env_cfg.get("task", cls.task)),
            dt=float(env_cfg.get("dt", cls.dt)),
            max_steps=int(env_cfg.get("max_steps", cls.max_steps)),
            vehicle=VehicleParams.from_dict(dict(data.get("vehicle", {}))),
            actuation=ActuationSpec.from_dict(dict(data.get("actuation", {}))),
            disturbance=DisturbanceSpec.from_dict(dict(data.get("disturbance", {}))),
            observer=ObserverSpec.from_dict(dict(data.get("observer", {}))),
            differentiated_feedback=DifferentiatedFeedbackSpec.from_dict(
                dict(data.get("observation", {}).get("differentiated_feedback", {}))
            ),
        )


def _triple(values: Any, name: str) -> tuple[float, float, float]:
    parsed = tuple(float(x) for x in values)
    if len(parsed) != 3:
        raise ValueError(f"{name} must contain exactly three values.")
    return parsed


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _quad(values: Any, name: str) -> tuple[float, float, float, float]:
    parsed = tuple(float(x) for x in values)
    if len(parsed) != 4:
        raise ValueError(f"{name} must contain exactly four values.")
    return parsed


def _observation_vector(
    data: dict[str, Any],
    suffix: str,
    default: tuple[float, ...],
) -> tuple[float, ...]:
    direct_key = f"observation_{suffix}"
    if direct_key in data:
        parsed = tuple(float(x) for x in data[direct_key])
        if len(parsed) != 13:
            raise ValueError(f"observer.{direct_key} must contain exactly 13 values.")
        return parsed

    position = _triple(data.get(f"position_{suffix}", (0.0, 0.0, 0.0)), f"observer.position_{suffix}")
    velocity = _triple(data.get(f"velocity_{suffix}", (0.0, 0.0, 0.0)), f"observer.velocity_{suffix}")
    attitude = _quad(data.get(f"attitude_{suffix}", (0.0, 0.0, 0.0, 0.0)), f"observer.attitude_{suffix}")
    angular_velocity = _triple(
        data.get(f"angular_velocity_{suffix}", (0.0, 0.0, 0.0)),
        f"observer.angular_velocity_{suffix}",
    )
    composed = (*position, *velocity, *attitude, *angular_velocity)
    if any(composed):
        return composed
    return default


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at {path}.")
    return loaded


def load_simulation_config(path: str | Path) -> SimulationConfig:
    return SimulationConfig.from_dict(load_yaml(path))
