"""Observation-side finite-difference rate feedback."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from .config import DifferentiatedFeedbackSpec


FloatArray = NDArray[np.float64]
Tensor = torch.Tensor


class DifferentiatedFeedbackObserver:
    """Replace velocity and angular-rate observation slots with delayed estimates."""

    def __init__(self, *, spec: DifferentiatedFeedbackSpec, dt: float) -> None:
        self.spec = spec
        self.dt = float(dt)
        self.sample_step = 0
        self._previous_position: FloatArray | None = None
        self._previous_attitude: FloatArray | None = None
        self._filtered_velocity: FloatArray | None = None
        self._filtered_omega: FloatArray | None = None

    def reset(self) -> None:
        self.sample_step = 0
        self._previous_position = None
        self._previous_attitude = None
        self._filtered_velocity = None
        self._filtered_omega = None

    def apply(self, observation: FloatArray) -> FloatArray:
        if not self.spec.enabled:
            return observation
        obs = np.asarray(observation, dtype=np.float64).copy()
        position = obs[0:3].copy()
        attitude = _normalize_quaternion_np(obs[6:10])
        true_velocity = obs[3:6].copy()
        true_omega = obs[10:13].copy()

        if self._previous_position is None or self._previous_attitude is None or self.dt <= 0.0:
            differentiated_velocity = true_velocity if self.spec.reset_to_truth else np.zeros(3, dtype=np.float64)
            differentiated_omega = true_omega if self.spec.reset_to_truth else np.zeros(3, dtype=np.float64)
        else:
            differentiated_velocity = (position - self._previous_position) / self.dt
            differentiated_omega = _quaternion_rate_np(
                previous=self._previous_attitude,
                current=attitude,
                dt=self.dt,
            )
        differentiated_velocity, differentiated_omega = self._filter_rates(
            differentiated_velocity,
            differentiated_omega,
        )

        weight = self.spec.true_weight(self.sample_step)
        obs[3:6] = weight * true_velocity + (1.0 - weight) * differentiated_velocity
        obs[10:13] = weight * true_omega + (1.0 - weight) * differentiated_omega
        self._previous_position = position
        self._previous_attitude = attitude
        self.sample_step += 1
        return obs

    def _filter_rates(
        self,
        velocity: FloatArray,
        omega: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        alpha = self.spec.filter_alpha
        if self._filtered_velocity is None or self._filtered_omega is None:
            self._filtered_velocity = velocity.copy()
            self._filtered_omega = omega.copy()
        else:
            self._filtered_velocity = alpha * velocity + (1.0 - alpha) * self._filtered_velocity
            self._filtered_omega = alpha * omega + (1.0 - alpha) * self._filtered_omega
        return self._filtered_velocity.copy(), self._filtered_omega.copy()


class BatchedDifferentiatedFeedbackObserver:
    """Torch batched variant used by the in-process VecEnv."""

    def __init__(
        self,
        *,
        spec: DifferentiatedFeedbackSpec,
        dt: float,
        num_envs: int,
        device: torch.device,
    ) -> None:
        self.spec = spec
        self.dt = float(dt)
        self.num_envs = int(num_envs)
        self.device = device
        self.sample_step = 0
        self._previous_position: Tensor | None = None
        self._previous_attitude: Tensor | None = None
        self._filtered_velocity: Tensor | None = None
        self._filtered_omega: Tensor | None = None

    def reset(self, indices: Tensor | None = None) -> None:
        if not self.spec.enabled:
            return
        if indices is None or self._previous_position is None or self._previous_attitude is None:
            self._previous_position = None
            self._previous_attitude = None
            self._filtered_velocity = None
            self._filtered_omega = None
            return
        self._previous_position[indices] = torch.nan
        self._previous_attitude[indices] = torch.nan
        if self._filtered_velocity is not None:
            self._filtered_velocity[indices] = torch.nan
        if self._filtered_omega is not None:
            self._filtered_omega[indices] = torch.nan

    def apply(self, observation: Tensor) -> Tensor:
        if not self.spec.enabled:
            return observation
        obs = observation.clone()
        position = obs[:, 0:3].clone()
        attitude = _normalize_quaternion_torch(obs[:, 6:10])
        true_velocity = obs[:, 3:6].clone()
        true_omega = obs[:, 10:13].clone()

        if self._previous_position is None or self._previous_attitude is None or self.dt <= 0.0:
            valid = torch.zeros((obs.shape[0],), dtype=torch.bool, device=obs.device)
            differentiated_velocity = torch.zeros_like(true_velocity)
            differentiated_omega = torch.zeros_like(true_omega)
        else:
            valid = torch.isfinite(self._previous_position).all(dim=1) & torch.isfinite(self._previous_attitude).all(dim=1)
            differentiated_velocity = (position - self._previous_position) / self.dt
            differentiated_omega = _quaternion_rate_torch(
                previous=self._previous_attitude,
                current=attitude,
                dt=self.dt,
            )

        if self.spec.reset_to_truth:
            differentiated_velocity = torch.where(valid[:, None], differentiated_velocity, true_velocity)
            differentiated_omega = torch.where(valid[:, None], differentiated_omega, true_omega)
        else:
            zeros = torch.zeros_like(true_velocity)
            differentiated_velocity = torch.where(valid[:, None], differentiated_velocity, zeros)
            differentiated_omega = torch.where(valid[:, None], differentiated_omega, zeros)
        differentiated_velocity, differentiated_omega = self._filter_rates(
            differentiated_velocity,
            differentiated_omega,
            valid=valid,
        )

        weight = float(self.spec.true_weight(self.sample_step))
        obs[:, 3:6] = weight * true_velocity + (1.0 - weight) * differentiated_velocity
        obs[:, 10:13] = weight * true_omega + (1.0 - weight) * differentiated_omega
        self._previous_position = position
        self._previous_attitude = attitude
        self.sample_step += obs.shape[0]
        return obs

    def _filter_rates(
        self,
        velocity: Tensor,
        omega: Tensor,
        *,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        alpha = float(self.spec.filter_alpha)
        if self._filtered_velocity is None or self._filtered_omega is None:
            self._filtered_velocity = velocity.clone()
            self._filtered_omega = omega.clone()
            return velocity, omega

        previous_velocity = torch.where(
            torch.isfinite(self._filtered_velocity).all(dim=1, keepdim=True),
            self._filtered_velocity,
            velocity,
        )
        previous_omega = torch.where(
            torch.isfinite(self._filtered_omega).all(dim=1, keepdim=True),
            self._filtered_omega,
            omega,
        )
        filtered_velocity = alpha * velocity + (1.0 - alpha) * previous_velocity
        filtered_omega = alpha * omega + (1.0 - alpha) * previous_omega
        filtered_velocity = torch.where(valid[:, None], filtered_velocity, velocity)
        filtered_omega = torch.where(valid[:, None], filtered_omega, omega)
        self._filtered_velocity = filtered_velocity
        self._filtered_omega = filtered_omega
        return filtered_velocity, filtered_omega


def _normalize_quaternion_np(quaternion: FloatArray) -> FloatArray:
    return quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)


def _quaternion_conjugate_np(quaternion: FloatArray) -> FloatArray:
    return np.array([quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]], dtype=np.float64)


def _quaternion_multiply_np(left: FloatArray, right: FloatArray) -> FloatArray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dtype=np.float64,
    )


def _quaternion_rate_np(*, previous: FloatArray, current: FloatArray, dt: float) -> FloatArray:
    delta = _normalize_quaternion_np(
        _quaternion_multiply_np(current, _quaternion_conjugate_np(previous))
    )
    if delta[0] < 0.0:
        delta = -delta
    vector = delta[1:4]
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm < 1e-12:
        return 2.0 * vector / dt
    angle = 2.0 * np.arctan2(vector_norm, max(float(delta[0]), 1e-12))
    return (angle / dt) * vector / vector_norm


def _normalize_quaternion_torch(quaternion: Tensor) -> Tensor:
    return quaternion / torch.clamp(torch.linalg.norm(quaternion, dim=1, keepdim=True), min=1e-12)


def _quaternion_conjugate_torch(quaternion: Tensor) -> Tensor:
    return torch.cat((quaternion[:, 0:1], -quaternion[:, 1:4]), dim=1)


def _quaternion_multiply_torch(left: Tensor, right: Tensor) -> Tensor:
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


def _quaternion_rate_torch(*, previous: Tensor, current: Tensor, dt: float) -> Tensor:
    delta = _normalize_quaternion_torch(
        _quaternion_multiply_torch(current, _quaternion_conjugate_torch(previous))
    )
    delta = torch.where(delta[:, 0:1] < 0.0, -delta, delta)
    vector = delta[:, 1:4]
    vector_norm = torch.linalg.norm(vector, dim=1, keepdim=True)
    angle = 2.0 * torch.atan2(vector_norm, torch.clamp(delta[:, 0:1], min=1e-12))
    small = vector_norm < 1e-12
    exact = (angle / dt) * vector / torch.clamp(vector_norm, min=1e-12)
    linear = 2.0 * vector / dt
    return torch.where(small, linear, exact)
