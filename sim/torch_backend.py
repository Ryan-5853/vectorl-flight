"""Torch-backed simulation path for GPU sampling and updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from .config import SimulationConfig
from .differentiated_feedback import DifferentiatedFeedbackObserver
from .interfaces import StepResult
from .spaces import HOVER_ACTION_FIELDS, OBSERVATION_FIELDS, fields_to_dict


Tensor = torch.Tensor


@dataclass(frozen=True)
class TensorRigidBodyState:
    position: Tensor
    velocity: Tensor
    attitude: Tensor
    angular_velocity: Tensor

    @classmethod
    def zero(cls, *, device: torch.device) -> "TensorRigidBodyState":
        return cls(
            position=torch.zeros(3, dtype=torch.float64, device=device),
            velocity=torch.zeros(3, dtype=torch.float64, device=device),
            attitude=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=device),
            angular_velocity=torch.zeros(3, dtype=torch.float64, device=device),
        )

    def as_observation(self) -> Tensor:
        return torch.cat(
            (
                self.position,
                self.velocity,
                normalize_quaternion(self.attitude),
                self.angular_velocity,
            )
        )


class TensorRigidBody3DDynamics:
    """Torch implementation of the rigid-body dynamics step."""

    def step(
        self,
        state: TensorRigidBodyState,
        action: Tensor,
        config: SimulationConfig,
    ) -> TensorRigidBodyState:
        dt = float(config.dt)
        if dt <= 0.0:
            raise ValueError("Simulation dt must be positive.")

        mass = float(config.vehicle.mass)
        if mass <= 0.0:
            raise ValueError("Vehicle mass must be positive.")

        inertia = torch.as_tensor(config.vehicle.inertia, dtype=torch.float64, device=action.device)
        if inertia.shape != (3,) or bool(torch.any(inertia <= 0.0)):
            raise ValueError("Vehicle inertia must contain three positive values.")

        thrust, alpha, beta = _parse_action(action, config)
        force_body = thrust * thrust_direction_body(alpha, beta)
        rotation = quaternion_to_rotation_matrix(state.attitude)
        gravity_world = torch.tensor([0.0, 0.0, -config.vehicle.gravity], dtype=torch.float64, device=action.device)
        acceleration_world = (rotation @ force_body) / mass + gravity_world

        thrust_arm = torch.as_tensor(config.vehicle.thrust_arm, dtype=torch.float64, device=action.device)
        torque_body = torch.linalg.cross(thrust_arm, force_body)
        angular_acceleration = rigid_body_angular_acceleration(
            omega=state.angular_velocity,
            torque=torque_body,
            inertia=inertia,
        )

        velocity = state.velocity + acceleration_world * dt
        position = state.position + velocity * dt
        angular_velocity = state.angular_velocity + angular_acceleration * dt
        attitude = integrate_quaternion(
            quaternion=state.attitude,
            angular_velocity=angular_velocity,
            dt=dt,
        )

        return TensorRigidBodyState(
            position=position,
            velocity=velocity,
            attitude=attitude,
            angular_velocity=angular_velocity,
        )


class TensorHoverTask:
    """Torch-backed hover task with the same public contract as HoverTask."""

    def __init__(
        self,
        *,
        sim_config: SimulationConfig,
        task_config: Any,
        device: torch.device,
    ) -> None:
        self.sim_config = sim_config
        self.task_config = task_config
        self.device = device
        self._previous_action = torch.zeros(3, dtype=torch.float64, device=device)
        self._next_retarget_step: int | None = None
        limit = sim_config.actuation.control_limit
        thrust_min = sim_config.actuation.thrust_min
        thrust_max = sim_config.actuation.thrust_max
        self._action_space = gym.spaces.Box(
            low=np.array([thrust_min, -limit, -limit], dtype=np.float64),
            high=np.array([thrust_max, limit, limit], dtype=np.float64),
            dtype=np.float64,
        )
        self._observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13,),
            dtype=np.float64,
        )

    @property
    def observation_space(self) -> gym.spaces.Box:
        return self._observation_space

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    @property
    def action_fields(self):
        return HOVER_ACTION_FIELDS

    def reset_state(
        self,
        rng: torch.Generator,
        options: dict[str, Any] | None = None,
    ) -> TensorRigidBodyState:
        options = options or {}
        reset = self.task_config.reset
        position_limit = reset.get("position_limit", 0.4)
        attitude_limit = reset.get("attitude_limit", 0.2)
        velocity_limit = reset.get("velocity_limit", 0.0)
        angular_rate_limit = reset.get("angular_rate_limit", 0.0)

        position = _uniform(rng, -position_limit, position_limit, (3,), device=self.device)
        velocity = _uniform(rng, -velocity_limit, velocity_limit, (3,), device=self.device)
        attitude = _sample_small_quaternion(rng, attitude_limit, device=self.device)
        angular_velocity = _uniform(
            rng,
            -angular_rate_limit,
            angular_rate_limit,
            (3,),
            device=self.device,
        )
        self._reset_target(rng, options)
        self._schedule_next_retarget(rng, current_step=0)
        self._previous_action = torch.zeros(3, dtype=torch.float64, device=self.device)
        return TensorRigidBodyState(
            position=position,
            velocity=velocity,
            attitude=attitude,
            angular_velocity=angular_velocity,
        )

    def observe(self, state: TensorRigidBodyState) -> Tensor:
        mode = str(self.task_config.observation.get("mode", "absolute")).lower()
        if mode != "target_relative":
            return state.as_observation()
        target_position = torch.as_tensor(
            self.task_config.target.get("position", [0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )
        target_velocity = torch.as_tensor(
            self.task_config.target.get("velocity", [0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )
        target_omega = torch.as_tensor(
            self.task_config.target.get("angular_velocity", [0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )
        return torch.cat(
            (
                state.position - target_position,
                state.velocity - target_velocity,
                normalize_quaternion(state.attitude),
                state.angular_velocity - target_omega,
            )
        )

    def evaluate(
        self,
        previous_state: TensorRigidBodyState,
        action: Tensor,
        state: TensorRigidBodyState,
        step_count: int,
    ) -> StepResult:
        target_position = torch.as_tensor(
            self.task_config.target.get("position", [0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )
        target_velocity = torch.as_tensor(
            self.task_config.target.get("velocity", [0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )
        target_attitude = torch.as_tensor(
            self.task_config.target.get("attitude", [1.0, 0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )
        target_omega = torch.as_tensor(
            self.task_config.target.get("angular_velocity", [0.0, 0.0, 0.0]),
            dtype=torch.float64,
            device=self.device,
        )

        position_error = torch.linalg.norm(state.position - target_position)
        velocity_error = torch.linalg.norm(state.velocity - target_velocity)
        attitude_error = thrust_axis_angle_error(target_attitude, state.attitude)
        angular_rate_error = torch.linalg.norm(state.angular_velocity - target_omega)
        previous_position_error = torch.linalg.norm(previous_state.position - target_position)
        previous_velocity_error = torch.linalg.norm(previous_state.velocity - target_velocity)
        previous_attitude_error = thrust_axis_angle_error(target_attitude, previous_state.attitude)
        previous_angular_rate_error = torch.linalg.norm(previous_state.angular_velocity - target_omega)
        position_progress = previous_position_error - position_error
        velocity_progress = previous_velocity_error - velocity_error
        attitude_progress = previous_attitude_error - attitude_error
        angular_rate_progress = previous_angular_rate_error - angular_rate_error
        action_delta = torch.linalg.norm(action - self._previous_action)
        hover_thrust = self.sim_config.vehicle.mass * self.sim_config.vehicle.gravity
        thrust_scale = max(abs(hover_thrust), 1e-6)
        gimbal_scale = max(float(self.sim_config.actuation.control_limit), 1e-6)
        thrust_error = torch.abs(action[0] - hover_thrust) / thrust_scale
        gimbal_error = torch.linalg.norm(action[1:3]) / gimbal_scale
        thrust_delta = torch.abs(action[0] - self._previous_action[0]) / thrust_scale
        gimbal_delta = torch.linalg.norm(action[1:3] - self._previous_action[1:3]) / gimbal_scale
        gimbal_saturation = torch.mean((torch.abs(action[1:3]) / gimbal_scale) ** 4)

        termination = self.task_config.termination
        terminated = bool(
            torch.linalg.norm(state.position) > termination.get("position_limit", 4.0)
        ) or bool(
            torch.linalg.norm(state.velocity) > termination.get("velocity_limit", 8.0)
        ) or bool(
            attitude_error > termination.get("attitude_limit", 1.2)
        ) or bool(
            torch.linalg.norm(state.angular_velocity) > termination.get("angular_rate_limit", 6.0)
        )
        truncated = step_count >= self.sim_config.max_steps

        success_cfg = self.task_config.success
        success = bool(position_error <= success_cfg.get("position_tolerance", 0.05)) and bool(
            velocity_error <= success_cfg.get("velocity_tolerance", 0.10)
        ) and bool(
            attitude_error <= success_cfg.get("attitude_tolerance", 0.05)
        ) and bool(
            angular_rate_error <= success_cfg.get("angular_rate_tolerance", 0.15)
        )

        reward_cfg = self.task_config.reward
        reward_tensor = (
            reward_cfg.get("alive", 1.0)
            - reward_cfg.get("position_weight", 2.0) * position_error
            - reward_cfg.get("velocity_weight", 0.5) * velocity_error
            - reward_cfg.get("attitude_weight", 1.0) * attitude_error
            - reward_cfg.get("angular_rate_weight", 0.1) * angular_rate_error
            - reward_cfg.get("control_weight", 0.01) * torch.linalg.norm(action[1:3])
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
            reward_tensor = reward_tensor + reward_cfg.get("success_bonus", 5.0)
        if terminated:
            reward_tensor = reward_tensor + reward_cfg.get("failure_penalty", -5.0)

        self._previous_action = action.detach().clone()
        return StepResult(
            state=state,
            reward=float(reward_tensor.detach().cpu()),
            terminated=terminated,
            truncated=bool(truncated),
            info={
                "success": success,
                "position_error": float(position_error),
                "velocity_error": float(velocity_error),
                "attitude_error": float(attitude_error),
                "angular_rate_error": float(angular_rate_error),
                "action_delta": float(action_delta),
                "thrust_error": float(thrust_error),
                "gimbal_error": float(gimbal_error),
                "thrust_delta": float(thrust_delta),
                "gimbal_delta": float(gimbal_delta),
                "gimbal_saturation": float(gimbal_saturation),
                "position_progress": float(position_progress),
                "velocity_progress": float(velocity_progress),
                "attitude_progress": float(attitude_progress),
                "angular_rate_progress": float(angular_rate_progress),
                "target_retargeted": False,
                "target_position": torch.as_tensor(
                    self.task_config.target.get("position", [0.0, 0.0, 0.0]),
                    dtype=torch.float64,
                    device=self.device,
                ).detach().cpu().numpy(),
                "previous_observation": previous_state.as_observation().detach().cpu().numpy(),
            },
        )

    def maybe_retarget_after_step(
        self,
        rng: torch.Generator,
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

    def _reset_target(self, rng: torch.Generator, options: dict[str, Any]) -> None:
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

    def _maybe_retarget(self, rng: torch.Generator | None, step_count: int) -> bool:
        if self._next_retarget_step is None or step_count < self._next_retarget_step:
            return False
        if rng is None:
            return False
        self._randomize_target_for_recovery(rng)
        self._schedule_next_retarget(rng, current_step=step_count)
        return True

    def _schedule_next_retarget(self, rng: torch.Generator, *, current_step: int) -> None:
        randomization = self.task_config.target_randomization
        interval_min = int(round(randomization.get("retarget_interval_min", 0.0)))
        interval_max = int(round(randomization.get("retarget_interval_max", interval_min)))
        if interval_min <= 0 or interval_max <= 0:
            self._next_retarget_step = None
            return
        interval_min, interval_max = sorted((interval_min, interval_max))
        interval = int(torch.randint(interval_min, interval_max + 1, (1,), generator=rng, device=self.device).item())
        self._next_retarget_step = current_step + max(1, interval)

    def _randomize_target_for_recovery(self, rng: torch.Generator) -> None:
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
        rng: torch.Generator,
        randomization: dict[str, float],
        *,
        prefix: str,
        fallback_prefix: str,
    ) -> list[float] | None:
        near_probability = randomization.get(f"{prefix}near_probability", 0.0)
        use_near = near_probability > 0.0 and bool(torch.rand((), generator=rng, device=self.device) < near_probability)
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
        xy = _uniform(rng, -position_limit, position_limit, (2,), device=self.device)
        z = _uniform(rng, z_min, z_max, (), device=self.device)
        return [float(xy[0].item()), float(xy[1].item()), float(z.item())]


class TensorFlightSimulationEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium adapter that keeps simulation state and updates on torch."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        config: SimulationConfig,
        task: TensorHoverTask,
        dynamics: TensorRigidBody3DDynamics,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.config = config
        self.task = task
        self.dynamics = dynamics
        self.device = device
        self.observation_space = task.observation_space
        self.action_space = task.action_space
        self.state = TensorRigidBodyState.zero(device=device)
        self.step_count = 0
        self._generator = torch.Generator(device=device)
        self._differentiated_feedback = DifferentiatedFeedbackObserver(
            spec=config.differentiated_feedback,
            dt=config.dt,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._generator.manual_seed(seed)
        self.step_count = 0
        self._differentiated_feedback.reset()
        self.state = self.task.reset_state(self._generator, options)
        observation = self._observe(self.state)
        return observation, {"step_count": self.step_count}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_tensor = torch.as_tensor(action, dtype=torch.float64, device=self.device)
        action_tensor = torch.clamp(
            action_tensor,
            torch.as_tensor(self.action_space.low, dtype=torch.float64, device=self.device),
            torch.as_tensor(self.action_space.high, dtype=torch.float64, device=self.device),
        )
        previous_state = self.state
        next_state = self.dynamics.step(previous_state, action_tensor, self.config)
        next_state, disturbance_info = self._apply_disturbance(next_state)
        self.step_count += 1
        result = self.task.evaluate(
            previous_state=previous_state,
            action=action_tensor,
            state=next_state,
            step_count=self.step_count,
        )
        retargeter = getattr(self.task, "maybe_retarget_after_step", None)
        if retargeter is not None and not (result.terminated or result.truncated):
            target_info = retargeter(self._generator, self.step_count)
            result.info.update(target_info)
            if target_info.get("target_retargeted"):
                self._differentiated_feedback.reset()
        self.state = result.state
        result.info.update(disturbance_info)
        return (
            self._observe(result.state),
            result.reward,
            result.terminated,
            result.truncated,
            result.info,
        )

    def render(self):
        return None

    def close(self) -> None:
        return None

    def _observe(self, state: TensorRigidBodyState) -> np.ndarray:
        observer = getattr(self.task, "observe", None)
        if observer is not None:
            observation = observer(state)
        else:
            observation = state.as_observation()
        observation = self._apply_observer_error(observation).detach().cpu().numpy()
        return self._differentiated_feedback.apply(observation)

    def _apply_observer_error(self, observation: Tensor) -> Tensor:
        spec = self.config.observer
        if not spec.enabled:
            return observation
        bias = torch.as_tensor(spec.observation_bias, dtype=torch.float64, device=self.device)
        std = torch.as_tensor(spec.observation_std, dtype=torch.float64, device=self.device)
        noisy = observation + bias + _normal(self._generator, std, device=self.device)
        noisy = noisy.clone()
        noisy[6:10] = normalize_quaternion(noisy[6:10])
        return noisy

    def _apply_disturbance(
        self,
        state: TensorRigidBodyState,
    ) -> tuple[TensorRigidBodyState, dict[str, Any]]:
        disturbance = self.config.disturbance
        force_std = torch.as_tensor(disturbance.force_std, dtype=torch.float64, device=self.device)
        torque_std = torch.as_tensor(disturbance.torque_std, dtype=torch.float64, device=self.device)
        force_bias = torch.as_tensor(disturbance.force_bias, dtype=torch.float64, device=self.device)
        torque_bias = torch.as_tensor(disturbance.torque_bias, dtype=torch.float64, device=self.device)
        if not (
            bool(torch.any(force_std))
            or bool(torch.any(torque_std))
            or bool(torch.any(force_bias))
            or bool(torch.any(torque_bias))
        ):
            return state, {}

        force_world = force_bias + _normal(self._generator, force_std, device=self.device)
        torque_body = torque_bias + _normal(self._generator, torque_std, device=self.device)
        dt = float(self.config.dt)
        mass = float(self.config.vehicle.mass)
        inertia = torch.as_tensor(self.config.vehicle.inertia, dtype=torch.float64, device=self.device)

        acceleration_world = force_world / mass
        velocity = state.velocity + acceleration_world * dt
        position = state.position + acceleration_world * dt * dt
        angular_velocity_delta = torque_body / inertia * dt
        angular_velocity = state.angular_velocity + angular_velocity_delta
        attitude = integrate_quaternion(
            quaternion=state.attitude,
            angular_velocity=angular_velocity_delta,
            dt=dt,
        )
        disturbed_state = TensorRigidBodyState(
            position=position,
            velocity=velocity,
            attitude=attitude,
            angular_velocity=angular_velocity,
        )
        return disturbed_state, {
            "disturbance_force_world": force_world.detach().cpu().numpy(),
            "disturbance_torque_body": torque_body.detach().cpu().numpy(),
        }

    def control_interface(self) -> dict[str, Any]:
        action_fields = getattr(self.task, "action_fields", ())
        return {
            "dt": self.config.dt,
            "max_steps": self.config.max_steps,
            "config": self.config,
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "observation_fields": fields_to_dict(OBSERVATION_FIELDS),
            "action_fields": fields_to_dict(action_fields),
        }


def _parse_action(action: Tensor, config: SimulationConfig) -> tuple[Tensor, Tensor, Tensor]:
    values = torch.as_tensor(action, dtype=torch.float64, device=action.device)
    if tuple(values.shape) != (3,):
        raise ValueError(f"Expected action shape (3,), got {tuple(values.shape)}.")
    limit = float(config.actuation.control_limit)
    thrust = torch.clamp(
        values[0],
        config.actuation.thrust_min,
        config.actuation.thrust_max,
    )
    alpha = torch.clamp(values[1], -limit, limit)
    beta = torch.clamp(values[2], -limit, limit)
    return thrust, alpha, beta


def thrust_direction_body(alpha: Tensor, beta: Tensor) -> Tensor:
    sin_alpha = torch.sin(alpha)
    cos_alpha = torch.cos(alpha)
    sin_beta = torch.sin(beta)
    cos_beta = torch.cos(beta)
    direction = torch.stack(
        (
            sin_beta * cos_alpha,
            -sin_alpha,
            cos_beta * cos_alpha,
        )
    )
    return direction / torch.linalg.norm(direction)


def rigid_body_angular_acceleration(
    *,
    omega: Tensor,
    torque: Tensor,
    inertia: Tensor,
) -> Tensor:
    angular_momentum = inertia * omega
    gyroscopic = torch.linalg.cross(omega, angular_momentum)
    return (torque - gyroscopic) / inertia


def integrate_quaternion(
    *,
    quaternion: Tensor,
    angular_velocity: Tensor,
    dt: float,
) -> Tensor:
    q = normalize_quaternion(quaternion)
    omega_quat = torch.stack(
        (
            torch.zeros((), dtype=torch.float64, device=quaternion.device),
            angular_velocity[0],
            angular_velocity[1],
            angular_velocity[2],
        )
    )
    q_dot = 0.5 * quaternion_multiply(q, omega_quat)
    return normalize_quaternion(q + q_dot * dt)


def quaternion_to_rotation_matrix(quaternion: Tensor) -> Tensor:
    qw, qx, qy, qz = normalize_quaternion(quaternion)
    return torch.stack(
        (
            torch.stack(
                (
                    1.0 - 2.0 * (qy * qy + qz * qz),
                    2.0 * (qx * qy - qw * qz),
                    2.0 * (qx * qz + qw * qy),
                )
            ),
            torch.stack(
                (
                    2.0 * (qx * qy + qw * qz),
                    1.0 - 2.0 * (qx * qx + qz * qz),
                    2.0 * (qy * qz - qw * qx),
                )
            ),
            torch.stack(
                (
                    2.0 * (qx * qz - qw * qy),
                    2.0 * (qy * qz + qw * qx),
                    1.0 - 2.0 * (qx * qx + qy * qy),
                )
            ),
        )
    )


def quaternion_multiply(left: Tensor, right: Tensor) -> Tensor:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )
    )


def normalize_quaternion(quaternion: Tensor) -> Tensor:
    q = torch.as_tensor(quaternion, dtype=torch.float64, device=quaternion.device)
    norm = torch.linalg.norm(q)
    if float(norm) <= 0.0:
        raise ValueError("Quaternion norm must be positive.")
    return q / norm


def thrust_axis_angle_error(target: Tensor, current: Tensor) -> Tensor:
    body_z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=target.device)
    target_axis = quaternion_to_rotation_matrix(target) @ body_z
    current_axis = quaternion_to_rotation_matrix(current) @ body_z
    dot = torch.clamp(torch.dot(target_axis, current_axis), -1.0, 1.0)
    return torch.arccos(dot)


def _sample_small_quaternion(
    rng: torch.Generator,
    angle_limit: float,
    *,
    device: torch.device,
) -> Tensor:
    if angle_limit <= 0.0:
        return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=device)
    axis = _normal(rng, torch.ones(3, dtype=torch.float64, device=device), device=device)
    axis_norm = torch.linalg.norm(axis)
    if float(axis_norm) <= 0.0:
        axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=device)
    else:
        axis = axis / axis_norm
    angle = _uniform(rng, -angle_limit, angle_limit, (), device=device)
    half_angle = 0.5 * angle
    return normalize_quaternion(
        torch.stack(
            (
                torch.cos(half_angle),
                axis[0] * torch.sin(half_angle),
                axis[1] * torch.sin(half_angle),
                axis[2] * torch.sin(half_angle),
            )
        )
    )


def _uniform(
    rng: torch.Generator,
    low: float,
    high: float,
    shape: tuple[int, ...],
    *,
    device: torch.device,
) -> Tensor:
    sample = torch.rand(shape, generator=rng, dtype=torch.float64, device=device)
    return low + (high - low) * sample


def _normal(
    rng: torch.Generator,
    scale: Tensor,
    *,
    device: torch.device,
) -> Tensor:
    base = torch.randn(scale.shape, generator=rng, dtype=torch.float64, device=device)
    return base * scale
