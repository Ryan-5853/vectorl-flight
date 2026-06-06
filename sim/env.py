"""Gymnasium adapter for reusable flight simulation components."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .differentiated_feedback import DifferentiatedFeedbackObserver
from .dynamics import integrate_quaternion
from .interfaces import DynamicsModel, TaskSpec
from .spaces import OBSERVATION_FIELDS, fields_to_dict
from .state import RigidBodyState


FloatArray = NDArray[np.float64]


class FlightSimulationEnv(gym.Env[FloatArray, FloatArray]):
    """Reusable Gymnasium environment assembled from a task and dynamics model."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        config: SimulationConfig,
        task: TaskSpec,
        dynamics: DynamicsModel,
    ) -> None:
        super().__init__()
        self.config = config
        self.task = task
        self.dynamics = dynamics
        self.observation_space = task.observation_space
        self.action_space = task.action_space
        self.state = RigidBodyState.zero()
        self.step_count = 0
        self._rng = np.random.default_rng()
        self._differentiated_feedback = DifferentiatedFeedbackObserver(
            spec=config.differentiated_feedback,
            dt=config.dt,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.step_count = 0
        self._differentiated_feedback.reset()
        self.state = self.task.reset_state(self._rng, options)
        return self._observe(self.state), {"step_count": self.step_count}

    def step(
        self,
        action: FloatArray,
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        clipped_action = np.asarray(action, dtype=np.float64)
        clipped_action = np.clip(
            clipped_action,
            self.action_space.low,
            self.action_space.high,
        )
        previous_state = self.state
        next_state = self.dynamics.step(previous_state, clipped_action, self.config)
        next_state, disturbance_info = self._apply_disturbance(next_state)
        self.step_count += 1
        result = self.task.evaluate(
            previous_state=previous_state,
            action=clipped_action,
            state=next_state,
            step_count=self.step_count,
        )
        retargeter = getattr(self.task, "maybe_retarget_after_step", None)
        if retargeter is not None and not (result.terminated or result.truncated):
            target_info = retargeter(self._rng, self.step_count)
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

    def _observe(self, state: RigidBodyState) -> FloatArray:
        observer = getattr(self.task, "observe", None)
        if observer is not None:
            observation = np.asarray(observer(state), dtype=np.float64)
        else:
            observation = state.as_observation()
        observation = self._apply_observer_error(observation)
        return self._differentiated_feedback.apply(observation)

    def _apply_observer_error(self, observation: FloatArray) -> FloatArray:
        spec = self.config.observer
        if not spec.enabled:
            return observation
        bias = np.asarray(spec.observation_bias, dtype=np.float64)
        std = np.asarray(spec.observation_std, dtype=np.float64)
        noisy = observation + bias + self._rng.normal(0.0, std, size=observation.shape)
        noisy[6:10] = noisy[6:10] / max(np.linalg.norm(noisy[6:10]), 1e-12)
        return noisy.astype(np.float64)

    def _apply_disturbance(self, state: RigidBodyState) -> tuple[RigidBodyState, dict[str, Any]]:
        disturbance = self.config.disturbance
        force_std = np.asarray(disturbance.force_std, dtype=np.float64)
        torque_std = np.asarray(disturbance.torque_std, dtype=np.float64)
        force_bias = np.asarray(disturbance.force_bias, dtype=np.float64)
        torque_bias = np.asarray(disturbance.torque_bias, dtype=np.float64)
        if not (
            np.any(force_std)
            or np.any(torque_std)
            or np.any(force_bias)
            or np.any(torque_bias)
        ):
            return state, {}

        force_world = force_bias + self._rng.normal(0.0, force_std, size=3)
        torque_body = torque_bias + self._rng.normal(0.0, torque_std, size=3)
        dt = float(self.config.dt)
        mass = float(self.config.vehicle.mass)
        inertia = np.asarray(self.config.vehicle.inertia, dtype=np.float64)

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
        disturbed_state = RigidBodyState(
            position=position.astype(np.float64),
            velocity=velocity.astype(np.float64),
            attitude=attitude.astype(np.float64),
            angular_velocity=angular_velocity.astype(np.float64),
        )
        return disturbed_state, {
            "disturbance_force_world": force_world.astype(np.float64),
            "disturbance_torque_body": torque_body.astype(np.float64),
        }

    def control_interface(self) -> dict[str, Any]:
        """Return observation/action metadata for external controllers."""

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
