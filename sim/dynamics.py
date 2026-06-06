"""Dynamics model entry points for the simulator component."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .state import RigidBodyState


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RigidBody3DDynamics:
    """3D rigid-body dynamics for the thrust-vector flight model.

    The action is ``[thrust, alpha, beta]``. ``alpha`` and ``beta`` deflect the
    body-frame thrust vector around two orthogonal axes perpendicular to
    ``+z_B``. The force is applied at ``vehicle.thrust_arm`` relative to the
    center of mass, so attitude torque follows ``tau = r x F``.
    """

    def step(
        self,
        state: RigidBodyState,
        action: FloatArray,
        config: SimulationConfig,
    ) -> RigidBodyState:
        dt = float(config.dt)
        if dt <= 0.0:
            raise ValueError("Simulation dt must be positive.")

        mass = float(config.vehicle.mass)
        if mass <= 0.0:
            raise ValueError("Vehicle mass must be positive.")

        inertia = np.asarray(config.vehicle.inertia, dtype=np.float64)
        if inertia.shape != (3,) or np.any(inertia <= 0.0):
            raise ValueError("Vehicle inertia must contain three positive values.")

        thrust, alpha, beta = _parse_action(action, config)
        force_body = thrust * thrust_direction_body(alpha, beta)
        rotation = quaternion_to_rotation_matrix(state.attitude)
        gravity_world = np.array([0.0, 0.0, -config.vehicle.gravity], dtype=np.float64)
        acceleration_world = (rotation @ force_body) / mass + gravity_world

        thrust_arm = np.asarray(config.vehicle.thrust_arm, dtype=np.float64)
        torque_body = np.cross(thrust_arm, force_body)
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

        return RigidBodyState(
            position=position.astype(np.float64),
            velocity=velocity.astype(np.float64),
            attitude=attitude.astype(np.float64),
            angular_velocity=angular_velocity.astype(np.float64),
        )


@dataclass(frozen=True)
class UnimplementedDynamics:
    """Placeholder dynamics model with the public simulator interface fixed."""

    reason: str = "3D rigid-body dynamics are not implemented yet."

    def step(
        self,
        state: RigidBodyState,
        action: FloatArray,
        config: SimulationConfig,
    ) -> RigidBodyState:
        del state, action, config
        raise NotImplementedError(self.reason)


def _parse_action(
    action: FloatArray,
    config: SimulationConfig,
) -> tuple[float, float, float]:
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (3,):
        raise ValueError(f"Expected action shape (3,), got {values.shape}.")
    limit = float(config.actuation.control_limit)
    thrust = float(
        np.clip(
            values[0],
            config.actuation.thrust_min,
            config.actuation.thrust_max,
        )
    )
    alpha = float(np.clip(values[1], -limit, limit))
    beta = float(np.clip(values[2], -limit, limit))
    return thrust, alpha, beta


def thrust_direction_body(alpha: float, beta: float) -> FloatArray:
    """Return body-frame unit thrust direction after two-axis deflection.

    The convention is ``R_y(beta) @ R_x(alpha) @ [0, 0, 1]``. For small angles,
    positive ``beta`` adds positive ``x_B`` thrust and positive ``alpha`` adds
    negative ``y_B`` thrust.
    """

    sin_alpha = np.sin(alpha)
    cos_alpha = np.cos(alpha)
    sin_beta = np.sin(beta)
    cos_beta = np.cos(beta)
    direction = np.array(
        [
            sin_beta * cos_alpha,
            -sin_alpha,
            cos_beta * cos_alpha,
        ],
        dtype=np.float64,
    )
    return direction / np.linalg.norm(direction)


def rigid_body_angular_acceleration(
    *,
    omega: FloatArray,
    torque: FloatArray,
    inertia: FloatArray,
) -> FloatArray:
    angular_momentum = inertia * omega
    gyroscopic = np.cross(omega, angular_momentum)
    return (torque - gyroscopic) / inertia


def integrate_quaternion(
    *,
    quaternion: FloatArray,
    angular_velocity: FloatArray,
    dt: float,
) -> FloatArray:
    q = normalize_quaternion_local(quaternion)
    omega_quat = np.array(
        [0.0, angular_velocity[0], angular_velocity[1], angular_velocity[2]],
        dtype=np.float64,
    )
    q_dot = 0.5 * quaternion_multiply(q, omega_quat)
    return normalize_quaternion_local(q + q_dot * dt)


def quaternion_to_rotation_matrix(quaternion: FloatArray) -> FloatArray:
    qw, qx, qy, qz = normalize_quaternion_local(quaternion)
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def quaternion_multiply(left: FloatArray, right: FloatArray) -> FloatArray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def normalize_quaternion_local(quaternion: FloatArray) -> FloatArray:
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm <= 0.0:
        raise ValueError("Quaternion norm must be positive.")
    return q / norm
