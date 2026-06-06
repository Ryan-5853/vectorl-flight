"""Shared simulation state containers.

The simulator uses these containers independently from any reinforcement
learning algorithm or task-specific reward definition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RigidBodyState:
    """Minimal 3D rigid-body state used by all flight tasks.

    Quaternion order is always ``[qw, qx, qy, qz]`` and represents the rotation
    from body frame to world frame.
    """

    position: FloatArray
    velocity: FloatArray
    attitude: FloatArray
    angular_velocity: FloatArray

    @classmethod
    def zero(cls) -> "RigidBodyState":
        return cls(
            position=np.zeros(3, dtype=np.float64),
            velocity=np.zeros(3, dtype=np.float64),
            attitude=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            angular_velocity=np.zeros(3, dtype=np.float64),
        )

    @classmethod
    def from_observation(cls, observation: FloatArray) -> "RigidBodyState":
        obs = np.asarray(observation, dtype=np.float64)
        if obs.shape != (13,):
            raise ValueError(f"Expected observation shape (13,), got {obs.shape}.")
        return cls(
            position=obs[0:3].copy(),
            velocity=obs[3:6].copy(),
            attitude=normalize_quaternion(obs[6:10]),
            angular_velocity=obs[10:13].copy(),
        )

    def as_observation(self) -> FloatArray:
        return np.concatenate(
            (
                self.position,
                self.velocity,
                normalize_quaternion(self.attitude),
                self.angular_velocity,
            )
        ).astype(np.float64)


def normalize_quaternion(quaternion: FloatArray) -> FloatArray:
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm <= 0.0:
        raise ValueError("Quaternion norm must be positive.")
    return q / norm

