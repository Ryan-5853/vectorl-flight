from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory

import numpy as np

from train.env_factory import make_vector_env


class GpuVecEnvTest(unittest.TestCase):
    def test_batched_gpu_vecenv_runs_a_step(self) -> None:
        cfg = {
            "seed": 0,
            "env": {
                "config": "configs/env_hover_3d_target_recovery_step_large.yaml",
                "n_envs": 4,
                "vector_env": "dummy",
                "use_gpu_vecenv": True,
                "normalize_observation": True,
                "normalize_action": True,
            },
        }
        with TemporaryDirectory(dir="runs") as run_dir:
            env = make_vector_env(cfg, run_dir=run_dir, eval_env=False)
            try:
                obs = env.reset()
                self.assertEqual(obs.shape, (4, 13))
                actions = np.zeros((4, 3), dtype=np.float32)
                obs, rewards, dones, infos = env.step(actions)
                self.assertEqual(obs.shape, (4, 13))
                self.assertEqual(rewards.shape, (4,))
                self.assertEqual(dones.shape, (4,))
                self.assertEqual(len(infos), 4)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
