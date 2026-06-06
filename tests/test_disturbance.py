"""Regression tests for disturbance propagation."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from sim import build_simulation_env
from sim.config import DisturbanceSpec
from sim.state import RigidBodyState


class DisturbancePropagationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = build_simulation_env("configs/env_hover_3d_disturbed_1.yaml")
        self.state = RigidBodyState(
            position=np.zeros(3),
            velocity=np.zeros(3),
            attitude=np.array([1.0, 0.0, 0.0, 0.0]),
            angular_velocity=np.array([1.0, 0.0, 0.0]),
        )

    def test_force_only_does_not_integrate_attitude_again(self) -> None:
        self.env.config = replace(
            self.env.config,
            disturbance=DisturbanceSpec(force_bias=(1.0, 0.0, 0.0)),
        )
        next_state, _ = self.env._apply_disturbance(self.state)

        np.testing.assert_allclose(next_state.attitude, self.state.attitude)
        np.testing.assert_allclose(next_state.angular_velocity, self.state.angular_velocity)

    def test_torque_adds_only_disturbance_angular_velocity(self) -> None:
        self.env.config = replace(
            self.env.config,
            disturbance=DisturbanceSpec(torque_bias=(0.001, 0.0, 0.0)),
        )
        next_state, _ = self.env._apply_disturbance(self.state)

        expected_delta = 0.001 / self.env.config.vehicle.inertia[0] * self.env.config.dt
        self.assertAlmostEqual(next_state.angular_velocity[0], 1.0 + expected_delta)
        self.assertAlmostEqual(next_state.angular_velocity[1], 0.0)
        self.assertAlmostEqual(next_state.angular_velocity[2], 0.0)


if __name__ == "__main__":
    unittest.main()
