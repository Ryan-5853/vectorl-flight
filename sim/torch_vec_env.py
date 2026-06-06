"""Batched torch VecEnv for GPU-parallel flight simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from .config import SimulationConfig, load_yaml
from .differentiated_feedback import BatchedDifferentiatedFeedbackObserver
from .spaces import HOVER_ACTION_FIELDS, OBSERVATION_FIELDS, fields_to_dict
from .tasks import HoverTaskConfig


Tensor = torch.Tensor


class BatchedTensorFlightVecEnv(VecEnv):
    """Stable-Baselines3 VecEnv with all simulator state batched on torch tensors.

    The SB3 policy interface still receives NumPy observations/actions, but the
    environment performs one batched tensor update per VecEnv step instead of
    calling many small Gym environments independently.
    """

    metadata = {"render_modes": []}
    render_mode = None

    def __init__(
        self,
        *,
        config: SimulationConfig,
        task_config: HoverTaskConfig,
        num_envs: int,
        seed: int = 0,
        normalize_action: bool = False,
        device: torch.device | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")
        self.config = config
        self.task_config = task_config
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.normalize_action = normalize_action
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(seed)
        self._pending_actions: np.ndarray | None = None
        self._closed = False

        limit = config.actuation.control_limit
        thrust_min = config.actuation.thrust_min
        thrust_max = config.actuation.thrust_max
        self._physical_low = np.array([thrust_min, -limit, -limit], dtype=np.float32)
        self._physical_high = np.array([thrust_max, limit, limit], dtype=np.float32)
        if normalize_action:
            action_space = gym.spaces.Box(
                low=-np.ones(3, dtype=np.float32),
                high=np.ones(3, dtype=np.float32),
                dtype=np.float32,
            )
        else:
            action_space = gym.spaces.Box(
                low=self._physical_low.copy(),
                high=self._physical_high.copy(),
                dtype=np.float32,
            )
        observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13,),
            dtype=np.float32,
        )

        self.position = torch.zeros((num_envs, 3), dtype=torch.float64, device=self.device)
        self.velocity = torch.zeros((num_envs, 3), dtype=torch.float64, device=self.device)
        self.attitude = torch.zeros((num_envs, 4), dtype=torch.float64, device=self.device)
        self.attitude[:, 0] = 1.0
        self.angular_velocity = torch.zeros((num_envs, 3), dtype=torch.float64, device=self.device)
        self.previous_action = torch.zeros((num_envs, 3), dtype=torch.float64, device=self.device)
        self.step_counts = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.next_retarget_steps = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.target_position = _repeat_target(task_config.target.get("position", [0.0, 0.0, 0.0]), num_envs, self.device)
        self.target_velocity = _repeat_target(task_config.target.get("velocity", [0.0, 0.0, 0.0]), num_envs, self.device)
        self.target_attitude = _repeat_target(task_config.target.get("attitude", [1.0, 0.0, 0.0, 0.0]), num_envs, self.device)
        self.target_omega = _repeat_target(task_config.target.get("angular_velocity", [0.0, 0.0, 0.0]), num_envs, self.device)
        self._differentiated_feedback = BatchedDifferentiatedFeedbackObserver(
            spec=config.differentiated_feedback,
            dt=config.dt,
            num_envs=num_envs,
            device=self.device,
        )

        super().__init__(
            num_envs=num_envs,
            observation_space=observation_space,
            action_space=action_space,
        )

    def reset(self) -> np.ndarray:
        if self._seeds and self._seeds[0] is not None:
            self._generator.manual_seed(int(self._seeds[0]))
        self._differentiated_feedback.reset()
        indices = torch.arange(self.num_envs, device=self.device)
        self._reset_indices(indices, use_options=True)
        self._reset_seeds()
        self._reset_options()
        return self._obs_numpy()

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        if self._pending_actions is None:
            raise RuntimeError("step_async() must be called before step_wait().")
        raw_actions = self._pending_actions
        self._pending_actions = None
        actions = self._to_physical_actions(raw_actions)

        previous_obs = self._observe_tensor()
        previous_position = self.position.clone()
        previous_velocity = self.velocity.clone()
        previous_attitude = self.attitude.clone()
        previous_angular_velocity = self.angular_velocity.clone()

        self._dynamics_step(actions)
        self._apply_disturbance()
        self.step_counts += 1

        metrics = self._evaluate(
            previous_position=previous_position,
            previous_velocity=previous_velocity,
            previous_attitude=previous_attitude,
            previous_angular_velocity=previous_angular_velocity,
            action=actions,
        )
        self.previous_action = actions.clone()
        retargeted = self._maybe_retarget()
        retargeted_indices = torch.nonzero(retargeted, as_tuple=False).flatten()
        if retargeted_indices.numel() > 0:
            self._differentiated_feedback.reset(retargeted_indices)
        obs = self._observe_tensor()

        dones = torch.logical_or(metrics["terminated"], metrics["truncated"])
        terminal_obs = obs.clone()
        done_indices = torch.nonzero(dones, as_tuple=False).flatten()
        if done_indices.numel() > 0:
            self._reset_indices(done_indices, use_options=False)
            obs = self._observe_tensor()

        obs_np = obs.detach().cpu().numpy().astype(np.float32)
        rewards_np = metrics["reward"].detach().cpu().numpy().astype(np.float32)
        dones_np = dones.detach().cpu().numpy().astype(bool)
        retargeted_np = retargeted.detach().cpu().numpy().astype(bool)
        target_position_np = self.target_position.detach().cpu().numpy().astype(np.float64)
        previous_obs_np = previous_obs.detach().cpu().numpy().astype(np.float64)
        terminal_obs_np = terminal_obs.detach().cpu().numpy().astype(np.float32)

        metric_np = {
            key: value.detach().cpu().numpy()
            for key, value in metrics.items()
            if key not in {"reward", "terminated", "truncated", "success"}
        }
        success_np = metrics["success"].detach().cpu().numpy().astype(bool)
        terminated_np = metrics["terminated"].detach().cpu().numpy().astype(bool)
        truncated_np = metrics["truncated"].detach().cpu().numpy().astype(bool)
        infos: list[dict[str, Any]] = []
        for index in range(self.num_envs):
            info = {
                "success": bool(success_np[index]),
                "position_error": float(metric_np["position_error"][index]),
                "velocity_error": float(metric_np["velocity_error"][index]),
                "attitude_error": float(metric_np["attitude_error"][index]),
                "angular_rate_error": float(metric_np["angular_rate_error"][index]),
                "action_delta": float(metric_np["action_delta"][index]),
                "thrust_error": float(metric_np["thrust_error"][index]),
                "gimbal_error": float(metric_np["gimbal_error"][index]),
                "thrust_delta": float(metric_np["thrust_delta"][index]),
                "gimbal_delta": float(metric_np["gimbal_delta"][index]),
                "gimbal_saturation": float(metric_np["gimbal_saturation"][index]),
                "position_progress": float(metric_np["position_progress"][index]),
                "velocity_progress": float(metric_np["velocity_progress"][index]),
                "attitude_progress": float(metric_np["attitude_progress"][index]),
                "angular_rate_progress": float(metric_np["angular_rate_progress"][index]),
                "target_retargeted": bool(retargeted_np[index]),
                "target_position": target_position_np[index].copy(),
                "previous_observation": previous_obs_np[index].copy(),
                "TimeLimit.truncated": bool(truncated_np[index] and not terminated_np[index]),
            }
            if dones_np[index]:
                info["terminal_observation"] = terminal_obs_np[index].copy()
            infos.append(info)
        return obs_np, rewards_np, dones_np, infos

    def close(self) -> None:
        self._closed = True

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        del indices
        setattr(self, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args,
        indices: VecEnvIndices = None,
        **method_kwargs,
    ) -> list[Any]:
        method = getattr(self, method_name)
        return [method(*method_args, **method_kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class: type[gym.Wrapper], indices: VecEnvIndices = None) -> list[bool]:
        del wrapper_class
        return [False for _ in self._get_indices(indices)]

    def get_images(self):
        return [None for _ in range(self.num_envs)]

    def render(self, mode: str | None = None):
        del mode
        return None

    def physical_action(self, action: np.ndarray) -> np.ndarray:
        action_np = np.asarray(action, dtype=np.float32)
        if not self.normalize_action:
            return action_np
        normalized = np.clip(action_np, -1.0, 1.0)
        return self._physical_low + 0.5 * (normalized + 1.0) * (
            self._physical_high - self._physical_low
        )

    def control_interface(self) -> dict[str, Any]:
        return {
            "dt": self.config.dt,
            "max_steps": self.config.max_steps,
            "config": self.config,
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "observation_fields": fields_to_dict(OBSERVATION_FIELDS),
            "action_fields": fields_to_dict(HOVER_ACTION_FIELDS),
        }

    def _to_physical_actions(self, actions: np.ndarray) -> Tensor:
        action_tensor = torch.as_tensor(actions, dtype=torch.float64, device=self.device)
        if action_tensor.ndim == 1:
            if self.num_envs != 1:
                raise ValueError(
                    f"Expected batched action shape ({self.num_envs}, 3), got {tuple(action_tensor.shape)}."
                )
            action_tensor = action_tensor.reshape(1, -1)
        if tuple(action_tensor.shape) != (self.num_envs, 3):
            raise ValueError(
                f"Expected batched action shape ({self.num_envs}, 3), got {tuple(action_tensor.shape)}."
            )
        if self.normalize_action:
            action_tensor = torch.clamp(action_tensor, -1.0, 1.0)
            low = torch.as_tensor(self._physical_low, dtype=torch.float64, device=self.device)
            high = torch.as_tensor(self._physical_high, dtype=torch.float64, device=self.device)
            action_tensor = low + 0.5 * (action_tensor + 1.0) * (high - low)
        low = torch.as_tensor(self._physical_low, dtype=torch.float64, device=self.device)
        high = torch.as_tensor(self._physical_high, dtype=torch.float64, device=self.device)
        return torch.clamp(action_tensor, low, high)

    def _reset_indices(self, indices: Tensor, *, use_options: bool) -> None:
        if indices.numel() == 0:
            return
        reset = self.task_config.reset
        count = int(indices.numel())
        position_limit = reset.get("position_limit", 0.4)
        attitude_limit = reset.get("attitude_limit", 0.2)
        velocity_limit = reset.get("velocity_limit", 0.0)
        angular_rate_limit = reset.get("angular_rate_limit", 0.0)

        self.position[indices] = _uniform(
            self._generator,
            -position_limit,
            position_limit,
            (count, 3),
            device=self.device,
        )
        self.velocity[indices] = _uniform(
            self._generator,
            -velocity_limit,
            velocity_limit,
            (count, 3),
            device=self.device,
        )
        self.attitude[indices] = _sample_small_quaternion_batch(
            self._generator,
            count,
            attitude_limit,
            device=self.device,
        )
        self.angular_velocity[indices] = _uniform(
            self._generator,
            -angular_rate_limit,
            angular_rate_limit,
            (count, 3),
            device=self.device,
        )
        self.previous_action[indices] = 0.0
        self.step_counts[indices] = 0
        self._differentiated_feedback.reset(indices)
        self._reset_targets(indices, use_options=use_options)
        self._schedule_next_retarget(indices, current_steps=self.step_counts[indices])
        for raw_index in indices.detach().cpu().numpy().tolist():
            self.reset_infos[int(raw_index)] = {"step_count": 0}

    def _reset_targets(self, indices: Tensor, *, use_options: bool) -> None:
        if use_options:
            for raw_index in indices.detach().cpu().numpy().tolist():
                options = self._options[int(raw_index)] if int(raw_index) < len(self._options) else {}
                if "target_position" in options:
                    self.target_position[int(raw_index)] = torch.as_tensor(
                        options["target_position"],
                        dtype=torch.float64,
                        device=self.device,
                    )
                    continue
        sampled = self._sample_target_positions(indices, prefix="", fallback_prefix="")
        if sampled is not None:
            self.target_position[indices] = sampled

    def _schedule_next_retarget(self, indices: Tensor, *, current_steps: Tensor) -> None:
        randomization = self.task_config.target_randomization
        interval_min = int(round(randomization.get("retarget_interval_min", 0.0)))
        interval_max = int(round(randomization.get("retarget_interval_max", interval_min)))
        if interval_min <= 0 or interval_max <= 0:
            self.next_retarget_steps[indices] = -1
            return
        interval_min, interval_max = sorted((interval_min, interval_max))
        intervals = torch.randint(
            interval_min,
            interval_max + 1,
            (int(indices.numel()),),
            generator=self._generator,
            device=self.device,
        )
        self.next_retarget_steps[indices] = current_steps + torch.clamp(intervals, min=1)

    def _maybe_retarget(self) -> Tensor:
        due = torch.logical_and(
            self.next_retarget_steps >= 0,
            self.step_counts >= self.next_retarget_steps,
        )
        indices = torch.nonzero(due, as_tuple=False).flatten()
        if indices.numel() == 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        sampled = self._sample_target_positions(indices, prefix="retarget_", fallback_prefix="")
        if sampled is not None:
            self.target_position[indices] = sampled
        self._schedule_next_retarget(indices, current_steps=self.step_counts[indices])
        retargeted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        retargeted[indices] = sampled is not None
        return retargeted

    def _sample_target_positions(
        self,
        indices: Tensor,
        *,
        prefix: str,
        fallback_prefix: str,
    ) -> Tensor | None:
        randomization = self.task_config.target_randomization
        near_probability = randomization.get(f"{prefix}near_probability", 0.0)
        count = int(indices.numel())
        if near_probability > 0.0:
            use_near = torch.rand(
                (count,),
                generator=self._generator,
                dtype=torch.float64,
                device=self.device,
            ) < near_probability
        else:
            use_near = torch.zeros(count, dtype=torch.bool, device=self.device)

        base_limit = randomization.get(
            f"{prefix}position_limit",
            randomization.get(
                f"{fallback_prefix}position_limit",
                randomization.get("position_limit", 0.0),
            ),
        )
        near_limit = randomization.get(
            f"{prefix}near_position_limit",
            randomization.get(f"{fallback_prefix}near_position_limit", base_limit),
        )
        if base_limit <= 0.0 and near_limit <= 0.0:
            return None

        base_z_min = randomization.get(
            f"{prefix}z_min",
            randomization.get(f"{fallback_prefix}z_min", -base_limit),
        )
        base_z_max = randomization.get(
            f"{prefix}z_max",
            randomization.get(f"{fallback_prefix}z_max", base_limit),
        )
        near_z_min = randomization.get(
            f"{prefix}near_z_min",
            randomization.get(f"{fallback_prefix}near_z_min", base_z_min),
        )
        near_z_max = randomization.get(
            f"{prefix}near_z_max",
            randomization.get(f"{fallback_prefix}near_z_max", base_z_max),
        )

        limits = torch.full((count,), float(base_limit), dtype=torch.float64, device=self.device)
        limits = torch.where(use_near, torch.full_like(limits, float(near_limit)), limits)
        z_min = torch.full((count,), float(base_z_min), dtype=torch.float64, device=self.device)
        z_max = torch.full((count,), float(base_z_max), dtype=torch.float64, device=self.device)
        z_min = torch.where(use_near, torch.full_like(z_min, float(near_z_min)), z_min)
        z_max = torch.where(use_near, torch.full_like(z_max, float(near_z_max)), z_max)

        xy_unit = 2.0 * torch.rand(
            (count, 2),
            generator=self._generator,
            dtype=torch.float64,
            device=self.device,
        ) - 1.0
        xy = xy_unit * limits[:, None]
        z = z_min + (z_max - z_min) * torch.rand(
            (count,),
            generator=self._generator,
            dtype=torch.float64,
            device=self.device,
        )
        return torch.cat((xy, z[:, None]), dim=1)

    def _dynamics_step(self, action: Tensor) -> None:
        dt = float(self.config.dt)
        mass = float(self.config.vehicle.mass)
        inertia = torch.as_tensor(self.config.vehicle.inertia, dtype=torch.float64, device=self.device)
        force_body = action[:, 0:1] * _thrust_direction_body_batch(action[:, 1], action[:, 2])
        rotation = _quaternion_to_rotation_matrix_batch(self.attitude)
        gravity_world = torch.tensor([0.0, 0.0, -self.config.vehicle.gravity], dtype=torch.float64, device=self.device)
        acceleration_world = torch.bmm(rotation, force_body[:, :, None]).squeeze(-1) / mass + gravity_world
        thrust_arm = torch.as_tensor(self.config.vehicle.thrust_arm, dtype=torch.float64, device=self.device)
        torque_body = torch.linalg.cross(thrust_arm.expand_as(force_body), force_body, dim=1)
        angular_momentum = inertia * self.angular_velocity
        gyroscopic = torch.linalg.cross(self.angular_velocity, angular_momentum, dim=1)
        angular_acceleration = (torque_body - gyroscopic) / inertia

        self.velocity = self.velocity + acceleration_world * dt
        self.position = self.position + self.velocity * dt
        self.angular_velocity = self.angular_velocity + angular_acceleration * dt
        self.attitude = _integrate_quaternion_batch(
            quaternion=self.attitude,
            angular_velocity=self.angular_velocity,
            dt=dt,
        )

    def _apply_disturbance(self) -> None:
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
            return
        force_world = force_bias + torch.randn(
            (self.num_envs, 3),
            generator=self._generator,
            dtype=torch.float64,
            device=self.device,
        ) * force_std
        torque_body = torque_bias + torch.randn(
            (self.num_envs, 3),
            generator=self._generator,
            dtype=torch.float64,
            device=self.device,
        ) * torque_std
        dt = float(self.config.dt)
        mass = float(self.config.vehicle.mass)
        inertia = torch.as_tensor(self.config.vehicle.inertia, dtype=torch.float64, device=self.device)
        acceleration_world = force_world / mass
        self.velocity = self.velocity + acceleration_world * dt
        self.position = self.position + acceleration_world * dt * dt
        angular_velocity_delta = torque_body / inertia * dt
        self.angular_velocity = self.angular_velocity + angular_velocity_delta
        self.attitude = _integrate_quaternion_batch(
            quaternion=self.attitude,
            angular_velocity=angular_velocity_delta,
            dt=dt,
        )

    def _evaluate(
        self,
        *,
        previous_position: Tensor,
        previous_velocity: Tensor,
        previous_attitude: Tensor,
        previous_angular_velocity: Tensor,
        action: Tensor,
    ) -> dict[str, Tensor]:
        position_error = torch.linalg.norm(self.position - self.target_position, dim=1)
        velocity_error = torch.linalg.norm(self.velocity - self.target_velocity, dim=1)
        attitude_error = _thrust_axis_angle_error_batch(self.target_attitude, self.attitude)
        angular_rate_error = torch.linalg.norm(self.angular_velocity - self.target_omega, dim=1)
        previous_position_error = torch.linalg.norm(previous_position - self.target_position, dim=1)
        previous_velocity_error = torch.linalg.norm(previous_velocity - self.target_velocity, dim=1)
        previous_attitude_error = _thrust_axis_angle_error_batch(self.target_attitude, previous_attitude)
        previous_angular_rate_error = torch.linalg.norm(
            previous_angular_velocity - self.target_omega,
            dim=1,
        )
        position_progress = previous_position_error - position_error
        velocity_progress = previous_velocity_error - velocity_error
        attitude_progress = previous_attitude_error - attitude_error
        angular_rate_progress = previous_angular_rate_error - angular_rate_error
        action_delta = torch.linalg.norm(action - self.previous_action, dim=1)
        hover_thrust = self.config.vehicle.mass * self.config.vehicle.gravity
        thrust_scale = max(abs(hover_thrust), 1e-6)
        gimbal_scale = max(float(self.config.actuation.control_limit), 1e-6)
        thrust_error = torch.abs(action[:, 0] - hover_thrust) / thrust_scale
        gimbal_error = torch.linalg.norm(action[:, 1:3], dim=1) / gimbal_scale
        thrust_delta = torch.abs(action[:, 0] - self.previous_action[:, 0]) / thrust_scale
        gimbal_delta = torch.linalg.norm(action[:, 1:3] - self.previous_action[:, 1:3], dim=1) / gimbal_scale
        gimbal_saturation = torch.mean((torch.abs(action[:, 1:3]) / gimbal_scale) ** 4, dim=1)

        termination = self.task_config.termination
        terminated = torch.logical_or(
            torch.linalg.norm(self.position, dim=1) > termination.get("position_limit", 4.0),
            torch.linalg.norm(self.velocity, dim=1) > termination.get("velocity_limit", 8.0),
        )
        terminated = torch.logical_or(
            terminated,
            attitude_error > termination.get("attitude_limit", 1.2),
        )
        terminated = torch.logical_or(
            terminated,
            torch.linalg.norm(self.angular_velocity, dim=1) > termination.get("angular_rate_limit", 6.0),
        )
        truncated = self.step_counts >= self.config.max_steps

        success_cfg = self.task_config.success
        success = torch.logical_and(
            position_error <= success_cfg.get("position_tolerance", 0.05),
            velocity_error <= success_cfg.get("velocity_tolerance", 0.10),
        )
        success = torch.logical_and(
            success,
            attitude_error <= success_cfg.get("attitude_tolerance", 0.05),
        )
        success = torch.logical_and(
            success,
            angular_rate_error <= success_cfg.get("angular_rate_tolerance", 0.15),
        )

        reward_cfg = self.task_config.reward
        reward = (
            reward_cfg.get("alive", 1.0)
            - reward_cfg.get("position_weight", 2.0) * position_error
            - reward_cfg.get("velocity_weight", 0.5) * velocity_error
            - reward_cfg.get("attitude_weight", 1.0) * attitude_error
            - reward_cfg.get("angular_rate_weight", 0.1) * angular_rate_error
            - reward_cfg.get("control_weight", 0.01) * torch.linalg.norm(action[:, 1:3], dim=1)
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
        reward = reward + success.to(torch.float64) * reward_cfg.get("success_bonus", 5.0)
        reward = reward + terminated.to(torch.float64) * reward_cfg.get("failure_penalty", -5.0)
        return {
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "success": success,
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
        }

    def _observe_tensor(self) -> Tensor:
        attitude = _normalize_quaternion_batch(self.attitude)
        mode = str(self.task_config.observation.get("mode", "absolute")).lower()
        if mode == "target_relative":
            observation = torch.cat(
                (
                    self.position - self.target_position,
                    self.velocity - self.target_velocity,
                    attitude,
                    self.angular_velocity - self.target_omega,
                ),
                dim=1,
            )
        else:
            observation = torch.cat((self.position, self.velocity, attitude, self.angular_velocity), dim=1)
        observation = self._apply_observer_error(observation)
        return self._differentiated_feedback.apply(observation)

    def _apply_observer_error(self, observation: Tensor) -> Tensor:
        spec = self.config.observer
        if not spec.enabled:
            return observation
        bias = torch.as_tensor(spec.observation_bias, dtype=torch.float64, device=self.device)
        std = torch.as_tensor(spec.observation_std, dtype=torch.float64, device=self.device)
        noisy = observation + bias.reshape(1, -1) + torch.randn(
            observation.shape,
            generator=self._generator,
            dtype=torch.float64,
            device=self.device,
        ) * std.reshape(1, -1)
        noisy = noisy.clone()
        noisy[:, 6:10] = _normalize_quaternion_batch(noisy[:, 6:10])
        return noisy

    def _obs_numpy(self) -> np.ndarray:
        return self._observe_tensor().detach().cpu().numpy().astype(np.float32)


def build_batched_tensor_vec_env(
    path: str | Path,
    *,
    num_envs: int,
    seed: int = 0,
    normalize_action: bool = False,
) -> BatchedTensorFlightVecEnv:
    raw_config = load_yaml(path)
    config = SimulationConfig.from_dict(raw_config)
    if config.task != "spatial_hover":
        raise ValueError(f"Batched GPU VecEnv only supports spatial_hover, got {config.task}.")
    return BatchedTensorFlightVecEnv(
        config=config,
        task_config=HoverTaskConfig.from_dict(raw_config),
        num_envs=num_envs,
        seed=seed,
        normalize_action=normalize_action,
    )


def _repeat_target(values: Any, num_envs: int, device: torch.device) -> Tensor:
    return torch.as_tensor(values, dtype=torch.float64, device=device).reshape(1, -1).repeat(num_envs, 1)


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


def _sample_small_quaternion_batch(
    rng: torch.Generator,
    count: int,
    angle_limit: float,
    *,
    device: torch.device,
) -> Tensor:
    if angle_limit <= 0.0:
        attitude = torch.zeros((count, 4), dtype=torch.float64, device=device)
        attitude[:, 0] = 1.0
        return attitude
    axis = torch.randn((count, 3), generator=rng, dtype=torch.float64, device=device)
    axis_norm = torch.linalg.norm(axis, dim=1, keepdim=True)
    fallback = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=device).reshape(1, 3)
    axis = torch.where(axis_norm > 0.0, axis / torch.clamp(axis_norm, min=1e-12), fallback)
    angle = _uniform(rng, -angle_limit, angle_limit, (count,), device=device)
    half_angle = 0.5 * angle
    return _normalize_quaternion_batch(
        torch.cat(
            (
                torch.cos(half_angle)[:, None],
                axis * torch.sin(half_angle)[:, None],
            ),
            dim=1,
        )
    )


def _thrust_direction_body_batch(alpha: Tensor, beta: Tensor) -> Tensor:
    sin_alpha = torch.sin(alpha)
    cos_alpha = torch.cos(alpha)
    sin_beta = torch.sin(beta)
    cos_beta = torch.cos(beta)
    direction = torch.stack(
        (
            sin_beta * cos_alpha,
            -sin_alpha,
            cos_beta * cos_alpha,
        ),
        dim=1,
    )
    return direction / torch.linalg.norm(direction, dim=1, keepdim=True)


def _integrate_quaternion_batch(
    *,
    quaternion: Tensor,
    angular_velocity: Tensor,
    dt: float,
) -> Tensor:
    q = _normalize_quaternion_batch(quaternion)
    zeros = torch.zeros((q.shape[0], 1), dtype=torch.float64, device=q.device)
    omega_quat = torch.cat((zeros, angular_velocity), dim=1)
    q_dot = 0.5 * _quaternion_multiply_batch(q, omega_quat)
    return _normalize_quaternion_batch(q + q_dot * dt)


def _quaternion_to_rotation_matrix_batch(quaternion: Tensor) -> Tensor:
    q = _normalize_quaternion_batch(quaternion)
    qw, qx, qy, qz = q.unbind(dim=1)
    row0 = torch.stack(
        (
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qw * qz),
            2.0 * (qx * qz + qw * qy),
        ),
        dim=1,
    )
    row1 = torch.stack(
        (
            2.0 * (qx * qy + qw * qz),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qw * qx),
        ),
        dim=1,
    )
    row2 = torch.stack(
        (
            2.0 * (qx * qz - qw * qy),
            2.0 * (qy * qz + qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ),
        dim=1,
    )
    return torch.stack((row0, row1, row2), dim=1)


def _quaternion_multiply_batch(left: Tensor, right: Tensor) -> Tensor:
    lw, lx, ly, lz = left.unbind(dim=1)
    rw, rx, ry, rz = right.unbind(dim=1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=1,
    )


def _normalize_quaternion_batch(quaternion: Tensor) -> Tensor:
    norm = torch.linalg.norm(quaternion, dim=1, keepdim=True)
    if bool(torch.any(norm <= 0.0)):
        raise ValueError("Quaternion norm must be positive.")
    return quaternion / norm


def _thrust_axis_angle_error_batch(target: Tensor, current: Tensor) -> Tensor:
    body_z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=target.device)
    target_axis = torch.matmul(_quaternion_to_rotation_matrix_batch(target), body_z)
    current_axis = torch.matmul(_quaternion_to_rotation_matrix_batch(current), body_z)
    dot = torch.clamp(torch.sum(target_axis * current_axis, dim=1), -1.0, 1.0)
    return torch.arccos(dot)
