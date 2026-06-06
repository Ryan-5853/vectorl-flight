"""Regression tests for in-episode target randomization."""

from __future__ import annotations

import unittest

import numpy as np

from sim import build_simulation_env


class TargetRetargetingTest(unittest.TestCase):
    def test_target_can_change_after_step(self) -> None:
        env = build_simulation_env("configs/env_hover_3d_target_relative.yaml")
        env.task.task_config.target_randomization.update(
            {
                "position_limit": 0.0,
                "retarget_interval_min": 1.0,
                "retarget_interval_max": 1.0,
                "retarget_position_limit": 0.7,
                "retarget_z_min": -0.2,
                "retarget_z_max": 0.4,
            }
        )
        env.reset(seed=123)
        initial_target = np.asarray(env.task.task_config.target["position"], dtype=np.float64)

        hover_thrust = env.config.vehicle.mass * env.config.vehicle.gravity
        observation, _, _, _, info = env.step(np.array([hover_thrust, 0.0, 0.0]))
        next_target = np.asarray(env.task.task_config.target["position"], dtype=np.float64)

        self.assertTrue(info["target_retargeted"])
        self.assertFalse(np.allclose(initial_target, next_target))
        np.testing.assert_allclose(info["target_position"], next_target)
        np.testing.assert_allclose(observation[:3], env.state.position - next_target)

    def test_near_retarget_range_can_be_preferred(self) -> None:
        env = build_simulation_env("configs/env_hover_3d_target_relative.yaml")
        env.task.task_config.target_randomization.update(
            {
                "position_limit": 0.0,
                "retarget_interval_min": 1.0,
                "retarget_interval_max": 1.0,
                "retarget_position_limit": 2.0,
                "retarget_z_min": -2.0,
                "retarget_z_max": 2.0,
                "retarget_near_probability": 1.0,
                "retarget_near_position_limit": 0.25,
                "retarget_near_z_min": -0.1,
                "retarget_near_z_max": 0.1,
            }
        )
        env.reset(seed=321)

        hover_thrust = env.config.vehicle.mass * env.config.vehicle.gravity
        _, _, _, _, info = env.step(np.array([hover_thrust, 0.0, 0.0]))
        target = np.asarray(info["target_position"], dtype=np.float64)

        self.assertTrue(info["target_retargeted"])
        self.assertLessEqual(abs(target[0]), 0.25)
        self.assertLessEqual(abs(target[1]), 0.25)
        self.assertLessEqual(abs(target[2]), 0.1)

    def test_retarget_changes_target_as_position_step(self) -> None:
        env = build_simulation_env("configs/env_hover_3d_target_relative.yaml")
        env.task.task_config.target_randomization.update(
            {
                "position_limit": 0.0,
                "retarget_interval_min": 1.0,
                "retarget_interval_max": 1.0,
                "retarget_position_limit": 1.0,
                "retarget_z_min": 0.0,
                "retarget_z_max": 0.0,
            }
        )
        env.reset(seed=456)

        hover_thrust = env.config.vehicle.mass * env.config.vehicle.gravity
        _, _, _, _, info = env.step(np.array([hover_thrust, 0.0, 0.0]))
        target = np.asarray(info["target_position"], dtype=np.float64)

        self.assertTrue(info["target_retargeted"])
        np.testing.assert_allclose(target, env.task.task_config.target["position"])
        self.assertGreater(np.linalg.norm(target), 0.01)


if __name__ == "__main__":
    unittest.main()
