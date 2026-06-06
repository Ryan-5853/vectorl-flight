"""Compatibility exports for the reusable 3D dynamics model."""

from __future__ import annotations

from sim import RigidBody3DDynamics, RigidBodyState, SimulationConfig
from sim.dynamics import (
    integrate_quaternion,
    quaternion_to_rotation_matrix,
    rigid_body_angular_acceleration,
    thrust_direction_body,
)


VectorHover3DState = RigidBodyState
VectorHover3DParams = SimulationConfig
step_dynamics = RigidBody3DDynamics().step

__all__ = [
    "RigidBody3DDynamics",
    "RigidBodyState",
    "SimulationConfig",
    "VectorHover3DParams",
    "VectorHover3DState",
    "integrate_quaternion",
    "quaternion_to_rotation_matrix",
    "rigid_body_angular_acceleration",
    "step_dynamics",
    "thrust_direction_body",
]

