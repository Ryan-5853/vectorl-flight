from __future__ import annotations

import numpy as np
import torch
import unittest

from sim import TensorFlightSimulationEnv, build_simulation_env


class GpuSamplingBackendTest(unittest.TestCase):
    def test_gpu_sampling_backend_keeps_gym_interface(self) -> None:
        env = build_simulation_env("configs/env_hover_3d.yaml", use_gpu_sampling=True)

        self.assertIsInstance(env, TensorFlightSimulationEnv)
        expected_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.assertEqual(env.device, expected_device)

        observation, info = env.reset(seed=7)
        self.assertEqual(observation.shape, (13,))
        self.assertEqual(observation.dtype, np.float64)
        self.assertEqual(info["step_count"], 0)
        self.assertEqual(env.state.position.device, env.device)

        hover_thrust = env.config.vehicle.mass * env.config.vehicle.gravity
        next_observation, reward, terminated, truncated, step_info = env.step(
            np.array([hover_thrust, 0.0, 0.0], dtype=np.float64)
        )

        self.assertEqual(next_observation.shape, (13,))
        self.assertEqual(next_observation.dtype, np.float64)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(step_info["success"], bool)
        self.assertEqual(env.state.position.device, env.device)


if __name__ == "__main__":
    unittest.main()
