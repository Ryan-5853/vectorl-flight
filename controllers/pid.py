"""Baseline PID-style controllers for the hover task."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .base import ControllerContext
from sim.dynamics import quaternion_to_rotation_matrix


FloatArray = NDArray[np.float64]


@dataclass
class HoverPIDGains:
    kp_z: float = 4.0
    kd_z: float = 3.0
    kp_xy: float = 1.0
    kd_xy: float = 1.8
    kp_tilt: float = 1.1
    kd_rate: float = 0.38
    max_lateral_accel: float = 3.0
    min_vertical_accel: float = 2.0


class HoverPIDController:
    """Cascaded hover controller using position and attitude feedback.

    The outer loop computes a desired thrust axis from position and velocity
    error. The inner loop maps thrust-axis error and angular-rate damping to
    gimbal angles. This keeps nozzle deflection from spinning the vehicle up.
    """

    name = "hover_pid"

    def __init__(
        self,
        gains: HoverPIDGains | None = None,
        target_position: FloatArray | None = None,
    ) -> None:
        self.gains = gains or HoverPIDGains()
        self.target_position = (
            np.asarray(target_position, dtype=np.float64)
            if target_position is not None
            else np.zeros(3, dtype=np.float64)
        )

    def set_target_position(self, target_position: FloatArray) -> None:
        self.target_position = np.asarray(target_position, dtype=np.float64)

    def reset(self, context: ControllerContext) -> None:
        del context

    def compute_action(
        self,
        observation: FloatArray,
        context: ControllerContext,
    ) -> FloatArray:
        obs = np.asarray(observation, dtype=np.float64)
        position = obs[0:3]
        velocity = obs[3:6]
        attitude = obs[6:10]
        angular_velocity = obs[10:13]
        position_error = position - self.target_position
        mass = float(context.config.vehicle.mass)
        gravity = float(context.config.vehicle.gravity)
        limit = float(context.config.actuation.control_limit)
        thrust_arm = np.asarray(context.config.vehicle.thrust_arm, dtype=np.float64)
        arm_length = max(1e-6, abs(float(thrust_arm[2])))

        z_accel_cmd = -self.gains.kp_z * position_error[2] - self.gains.kd_z * velocity[2]
        vertical_accel = max(self.gains.min_vertical_accel, gravity + z_accel_cmd)

        lateral_accel = (
            -self.gains.kp_xy * position_error[0:2]
            - self.gains.kd_xy * velocity[0:2]
        )
        lateral_norm = np.linalg.norm(lateral_accel)
        if lateral_norm > self.gains.max_lateral_accel:
            lateral_accel *= self.gains.max_lateral_accel / lateral_norm

        desired_accel = np.array(
            [lateral_accel[0], lateral_accel[1], vertical_accel],
            dtype=np.float64,
        )
        desired_axis = _normalize(desired_accel)
        thrust = mass * np.linalg.norm(desired_accel)

        rotation = quaternion_to_rotation_matrix(attitude)
        current_axis = rotation @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis_error_world = np.cross(current_axis, desired_axis)
        axis_error_body = rotation.T @ axis_error_world

        torque_cmd = (
            self.gains.kp_tilt * axis_error_body
            - self.gains.kd_rate * angular_velocity
        )
        alpha = -torque_cmd[0] / max(arm_length * thrust, 1e-6)
        beta = -torque_cmd[1] / max(arm_length * thrust, 1e-6)

        action = np.array([thrust, alpha, beta], dtype=np.float64)
        return np.clip(action, context.action_space.low, context.action_space.high)


def _normalize(vector: FloatArray) -> FloatArray:
    norm = np.linalg.norm(vector)
    if norm <= 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return vector / norm
