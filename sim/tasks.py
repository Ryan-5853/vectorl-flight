"""Task specifications for reusable flight simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .config import SimulationConfig
from .interfaces import StepResult
from .state import RigidBodyState, normalize_quaternion
from .dynamics import quaternion_to_rotation_matrix
from .spaces import HOVER_ACTION_FIELDS, SpaceField


FloatArray = NDArray[np.float64]


def _float_dict(data: dict[str, Any]) -> dict[str, float]:
    return {key: float(value) for key, value in data.items()}


@dataclass(frozen=True)
class HoverTaskConfig:
    reset: dict[str, float]
    termination: dict[str, float]
    target: dict[str, Any]
    target_randomization: dict[str, float]
    observation: dict[str, Any]
    success: dict[str, float]
    reward: dict[str, float]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HoverTaskConfig":
        return cls(
            reset=_float_dict(dict(data.get("reset", {}))),
            termination=_float_dict(dict(data.get("termination", {}))),
            target=dict(data.get("target", {})),
            target_randomization=_float_dict(dict(data.get("target_randomization", {}))),
            observation=dict(data.get("observation", {})),
            success=_float_dict(dict(data.get("success", {}))),
            reward=_float_dict(dict(data.get("reward", {}))),
        )


class HoverTask:
    """Spatial hover task using quaternion attitude and 3D thrust-vector action."""

    def __init__(
        self,
        *,
        sim_config: SimulationConfig,
        task_config: HoverTaskConfig,
    ) -> None:
        self.sim_config = sim_config
        self.task_config = task_config
        self._previous_action = np.zeros(3, dtype=np.float64)
        self._next_retarget_step: int | None = None
        limit = sim_config.actuation.control_limit
        thrust_min = sim_config.actuation.thrust_min
        thrust_max = sim_config.actuation.thrust_max
        self._action_space = spaces.Box(
            low=np.array([thrust_min, -limit, -limit], dtype=np.float64),
            high=np.array([thrust_max, limit, limit], dtype=np.float64),
            dtype=np.float64,
        )
        self._observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13,),
            dtype=np.float64,
        )

    @property
    def observation_space(self) -> spaces.Box:
        return self._observation_space

    @property
    def action_space(self) -> spaces.Box:
        return self._action_space

    @property
    def action_fields(self) -> tuple[SpaceField, ...]:
        return HOVER_ACTION_FIELDS

    def reset_state(
        self,
        rng: np.random.Generator,
        options: dict[str, Any] | None = None,
    ) -> RigidBodyState:
        options = options or {}
        reset = self.task_config.reset
        position_limit = reset.get("position_limit", 0.4)
        attitude_limit = reset.get("attitude_limit", 0.2)
        velocity_limit = reset.get("velocity_limit", 0.0)
        angular_rate_limit = reset.get("angular_rate_limit", 0.0)

        position = rng.uniform(-position_limit, position_limit, size=3)
        velocity = rng.uniform(-velocity_limit, velocity_limit, size=3)
        attitude = _sample_small_quaternion(rng, attitude_limit)
        angular_velocity = rng.uniform(-angular_rate_limit, angular_rate_limit, size=3)
        self._reset_target(rng, options)
        self._schedule_next_retarget(rng, current_step=0)
        self._previous_action = np.zeros(3, dtype=np.float64)
        return RigidBodyState(
            position=position,
            velocity=velocity,
            attitude=attitude,
            angular_velocity=angular_velocity,
        )

    def observe(self, state: RigidBodyState) -> FloatArray:
        mode = str(self.task_config.observation.get("mode", "absolute")).lower()
        if mode != "target_relative":
            return state.as_observation()
        target_position = np.asarray(
            self.task_config.target.get("position", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_velocity = np.asarray(
            self.task_config.target.get("velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_omega = np.asarray(
            self.task_config.target.get("angular_velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        return np.concatenate(
            (
                state.position - target_position,
                state.velocity - target_velocity,
                normalize_quaternion(state.attitude),
                state.angular_velocity - target_omega,
            )
        ).astype(np.float64)

    def evaluate(
        self,
        previous_state: RigidBodyState,
        action: FloatArray,
        state: RigidBodyState,
        step_count: int,
    ) -> StepResult:
        target_position = np.asarray(
            self.task_config.target.get("position", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_velocity = np.asarray(
            self.task_config.target.get("velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_attitude = np.asarray(
            self.task_config.target.get("attitude", [1.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_omega = np.asarray(
            self.task_config.target.get("angular_velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )

        position_error = float(np.linalg.norm(state.position - target_position))
        velocity_error = float(np.linalg.norm(state.velocity - target_velocity))
        attitude_error = thrust_axis_angle_error(target_attitude, state.attitude)
        angular_rate_error = float(np.linalg.norm(state.angular_velocity - target_omega))
        previous_position_error = float(np.linalg.norm(previous_state.position - target_position))
        previous_velocity_error = float(np.linalg.norm(previous_state.velocity - target_velocity))
        previous_attitude_error = thrust_axis_angle_error(target_attitude, previous_state.attitude)
        previous_angular_rate_error = float(
            np.linalg.norm(previous_state.angular_velocity - target_omega)
        )
        position_progress = previous_position_error - position_error
        velocity_progress = previous_velocity_error - velocity_error
        attitude_progress = previous_attitude_error - attitude_error
        angular_rate_progress = previous_angular_rate_error - angular_rate_error
        action_delta = float(np.linalg.norm(action - self._previous_action))
        hover_thrust = self.sim_config.vehicle.mass * self.sim_config.vehicle.gravity
        thrust_scale = max(abs(hover_thrust), 1e-6)
        gimbal_scale = max(float(self.sim_config.actuation.control_limit), 1e-6)
        thrust_error = abs(float(action[0]) - hover_thrust) / thrust_scale
        gimbal_error = float(np.linalg.norm(action[1:3])) / gimbal_scale
        thrust_delta = abs(float(action[0] - self._previous_action[0])) / thrust_scale
        gimbal_delta = float(np.linalg.norm(action[1:3] - self._previous_action[1:3])) / gimbal_scale
        gimbal_saturation = float(np.mean((np.abs(action[1:3]) / gimbal_scale) ** 4))

        termination = self.task_config.termination
        terminated = (
            float(np.linalg.norm(state.position)) > termination.get("position_limit", 4.0)
            or float(np.linalg.norm(state.velocity)) > termination.get("velocity_limit", 8.0)
            or attitude_error > termination.get("attitude_limit", 1.2)
            or float(np.linalg.norm(state.angular_velocity))
            > termination.get("angular_rate_limit", 6.0)
        )
        truncated = step_count >= self.sim_config.max_steps

        success_cfg = self.task_config.success
        success = (
            position_error <= success_cfg.get("position_tolerance", 0.05)
            and velocity_error <= success_cfg.get("velocity_tolerance", 0.10)
            and attitude_error <= success_cfg.get("attitude_tolerance", 0.05)
            and angular_rate_error <= success_cfg.get("angular_rate_tolerance", 0.15)
        )

        reward_cfg = self.task_config.reward
        reward = (
            reward_cfg.get("alive", 1.0)
            - reward_cfg.get("position_weight", 2.0) * position_error
            - reward_cfg.get("velocity_weight", 0.5) * velocity_error
            - reward_cfg.get("attitude_weight", 1.0) * attitude_error
            - reward_cfg.get("angular_rate_weight", 0.1) * angular_rate_error
            - reward_cfg.get("control_weight", 0.01) * float(np.linalg.norm(action[1:3]))
            - reward_cfg.get("action_smoothness_weight", 0.02) * action_delta
            - reward_cfg.get("thrust_weight", 0.0) * thrust_error
            - reward_cfg.get("gimbal_weight", 0.0) * gimbal_error
            - reward_cfg.get("thrust_smoothness_weight", 0.0) * thrust_delta
            - reward_cfg.get("gimbal_smoothness_weight", 0.0) * gimbal_delta
            - reward_cfg.get("gimbal_saturation_weight", 0.0) * gimbal_saturation
            + reward_cfg.get("position_progress_weight", 0.0) * position_progress
            + reward_cfg.get("velocity_progress_weight", 0.0) * velocity_progress
            + reward_cfg.get("attitude_progress_weight", 0.0) * attitude_progress
            + reward_cfg.get("angular_rate_progress_weight", 0.0) * angular_rate_progress
        )
        if success:
            reward += reward_cfg.get("success_bonus", 5.0)
        if terminated:
            reward += reward_cfg.get("failure_penalty", -5.0)

        self._previous_action = action.copy()
        return StepResult(
            state=state,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info={
                "success": bool(success),
                "position_error": position_error,
                "velocity_error": velocity_error,
                "attitude_error": attitude_error,
                "angular_rate_error": angular_rate_error,
                "action_delta": action_delta,
                "thrust_error": thrust_error,
                "gimbal_error": gimbal_error,
                "thrust_delta": thrust_delta,
                "gimbal_delta": gimbal_delta,
                "gimbal_saturation": gimbal_saturation,
                "position_progress": position_progress,
                "velocity_progress": velocity_progress,
                "attitude_progress": attitude_progress,
                "angular_rate_progress": angular_rate_progress,
                "target_retargeted": False,
                "target_position": np.asarray(
                    self.task_config.target.get("position", [0.0, 0.0, 0.0]),
                    dtype=np.float64,
                ),
                "previous_observation": previous_state.as_observation(),
            },
        )

    def maybe_retarget_after_step(
        self,
        rng: np.random.Generator,
        step_count: int,
    ) -> dict[str, Any]:
        retargeted = self._maybe_retarget(rng=rng, step_count=step_count)
        return {
            "target_retargeted": retargeted,
            "target_position": np.asarray(
                self.task_config.target.get("position", [0.0, 0.0, 0.0]),
                dtype=np.float64,
            ),
        }

    def _reset_target(self, rng: np.random.Generator, options: dict[str, Any]) -> None:
        if "target_position" in options:
            self.task_config.target["position"] = [
                float(value) for value in options["target_position"]
            ]
            return
        randomization = self.task_config.target_randomization
        position = self._sample_target_position(
            rng,
            randomization,
            prefix="",
            fallback_prefix="",
        )
        if position is None:
            return
        self.task_config.target["position"] = position

    def _maybe_retarget(self, rng: np.random.Generator | None, step_count: int) -> bool:
        if self._next_retarget_step is None or step_count < self._next_retarget_step:
            return False
        if rng is None:
            return False
        self._randomize_target_for_recovery(rng)
        self._schedule_next_retarget(rng, current_step=step_count)
        return True

    def _schedule_next_retarget(self, rng: np.random.Generator, *, current_step: int) -> None:
        randomization = self.task_config.target_randomization
        interval_min = int(round(randomization.get("retarget_interval_min", 0.0)))
        interval_max = int(round(randomization.get("retarget_interval_max", interval_min)))
        if interval_min <= 0 or interval_max <= 0:
            self._next_retarget_step = None
            return
        interval_min, interval_max = sorted((interval_min, interval_max))
        interval = int(rng.integers(interval_min, interval_max + 1))
        self._next_retarget_step = current_step + max(1, interval)

    def _randomize_target_for_recovery(self, rng: np.random.Generator) -> None:
        randomization = self.task_config.target_randomization
        position = self._sample_target_position(
            rng,
            randomization,
            prefix="retarget_",
            fallback_prefix="",
        )
        if position is None:
            return
        self.task_config.target["position"] = position

    def _sample_target_position(
        self,
        rng: np.random.Generator,
        randomization: dict[str, float],
        *,
        prefix: str,
        fallback_prefix: str,
    ) -> list[float] | None:
        near_probability = randomization.get(f"{prefix}near_probability", 0.0)
        use_near = near_probability > 0.0 and rng.random() < near_probability
        range_prefix = f"{prefix}near_" if use_near else prefix
        position_limit = randomization.get(
            f"{range_prefix}position_limit",
            randomization.get(
                f"{fallback_prefix}position_limit",
                randomization.get("position_limit", 0.0),
            ),
        )
        if position_limit <= 0.0:
            return None
        z_min = randomization.get(
            f"{range_prefix}z_min",
            randomization.get(f"{fallback_prefix}z_min", -position_limit),
        )
        z_max = randomization.get(
            f"{range_prefix}z_max",
            randomization.get(f"{fallback_prefix}z_max", position_limit),
        )
        xy = rng.uniform(-position_limit, position_limit, size=2)
        z = float(rng.uniform(z_min, z_max))
        return [float(xy[0]), float(xy[1]), z]


def quaternion_angle_error(target: FloatArray, current: FloatArray) -> float:
    target_q = normalize_quaternion(target)
    current_q = normalize_quaternion(current)
    dot = abs(float(np.dot(target_q, current_q)))
    dot = min(1.0, max(-1.0, dot))
    return float(2.0 * np.arccos(dot))


def thrust_axis_angle_error(target: FloatArray, current: FloatArray) -> float:
    """Return attitude error without yaw around the thrust axis.

    The hover actuator cannot directly command yaw torque, so reward and task
    thresholds use the angle between target and current body ``+z_B`` axes.
    """

    body_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    target_axis = quaternion_to_rotation_matrix(target) @ body_z
    current_axis = quaternion_to_rotation_matrix(current) @ body_z
    dot = float(np.dot(target_axis, current_axis))
    dot = min(1.0, max(-1.0, dot))
    return float(np.arccos(dot))


def _sample_small_quaternion(
    rng: np.random.Generator,
    angle_limit: float,
) -> FloatArray:
    if angle_limit <= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rng.normal(size=3)
    axis_norm = np.linalg.norm(axis)
    if axis_norm <= 0.0:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        axis = axis / axis_norm
    angle = float(rng.uniform(-angle_limit, angle_limit))
    half_angle = 0.5 * angle
    return normalize_quaternion(
        np.array(
            [
                np.cos(half_angle),
                axis[0] * np.sin(half_angle),
                axis[1] * np.sin(half_angle),
                axis[2] * np.sin(half_angle),
            ],
            dtype=np.float64,
        )
    )
