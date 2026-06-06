"""Regression tests for observer-side observation error."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import torch

from sim import build_batched_tensor_vec_env, build_simulation_env
from sim.config import DifferentiatedFeedbackSpec, ObserverSpec, load_simulation_config
from sim.differentiated_feedback import BatchedDifferentiatedFeedbackObserver


class ObserverErrorTest(unittest.TestCase):
    def test_old_configs_default_to_disabled_observer(self) -> None:
        config = load_simulation_config("configs/env_hover_3d.yaml")

        self.assertFalse(config.observer.enabled)
        self.assertEqual(len(config.observer.observation_bias), 13)
        self.assertEqual(len(config.observer.observation_std), 13)

    def test_observer_bias_changes_observation_not_state(self) -> None:
        env = build_simulation_env("configs/env_hover_3d.yaml")
        bias = (1.0, -2.0, 0.5, *(0.0 for _ in range(10)))
        env.config = replace(env.config, observer=ObserverSpec(observation_bias=bias))
        observation, _ = env.reset(seed=123)

        np.testing.assert_allclose(observation[:3], env.state.position + np.asarray(bias[:3]))
        np.testing.assert_allclose(env.state.as_observation()[3:], observation[3:])

    def test_observer_noise_is_seed_reproducible(self) -> None:
        env = build_simulation_env("configs/env_hover_3d.yaml")
        std = (0.01, 0.02, 0.03, *(0.0 for _ in range(10)))
        env.config = replace(env.config, observer=ObserverSpec(observation_std=std))

        observation_a, _ = env.reset(seed=7)
        observation_b, _ = env.reset(seed=7)
        np.testing.assert_allclose(observation_a, observation_b)

        observation_c, _ = env.reset(seed=8)
        self.assertFalse(np.allclose(observation_a[:3], observation_c[:3]))

    def test_gpu_vecenv_accepts_new_observer_config(self) -> None:
        env = build_batched_tensor_vec_env(
            "configs/env_hover_3d_observer_disturbed.yaml",
            num_envs=2,
            seed=3,
            normalize_action=True,
        )
        observation = env.reset()

        self.assertEqual(observation.shape, (2, 13))
        self.assertEqual(observation.dtype, np.float32)

    def test_differentiated_feedback_replaces_true_velocity(self) -> None:
        env = build_simulation_env("configs/env_hover_3d.yaml")
        env.config = replace(
            env.config,
            differentiated_feedback=DifferentiatedFeedbackSpec(
                enabled=True,
                true_weight_start=0.0,
                true_weight_end=0.0,
                reset_to_truth=False,
            ),
        )
        env._differentiated_feedback.spec = env.config.differentiated_feedback
        observation, _ = env.reset(seed=2)
        np.testing.assert_allclose(observation[3:6], np.zeros(3))

        env.state = replace(
            env.state,
            position=env.state.position + np.array([env.config.dt, 0.0, 0.0]),
            velocity=np.array([9.0, 8.0, 7.0]),
        )
        observation = env._observe(env.state)

        np.testing.assert_allclose(observation[3:6], np.array([1.0, 0.0, 0.0]))

    def test_differentiated_feedback_filter_alpha_smooths_rates(self) -> None:
        env = build_simulation_env("configs/env_hover_3d.yaml")
        env.config = replace(
            env.config,
            differentiated_feedback=DifferentiatedFeedbackSpec(
                enabled=True,
                true_weight_start=0.0,
                true_weight_end=0.0,
                reset_to_truth=False,
                filter_alpha=0.5,
            ),
        )
        env._differentiated_feedback.spec = env.config.differentiated_feedback
        env.reset(seed=2)

        env.state = replace(
            env.state,
            position=env.state.position + np.array([env.config.dt, 0.0, 0.0]),
        )
        first = env._observe(env.state)
        env.state = replace(
            env.state,
            position=env.state.position + np.array([3.0 * env.config.dt, 0.0, 0.0]),
        )
        second = env._observe(env.state)

        np.testing.assert_allclose(first[3:6], np.array([0.5, 0.0, 0.0]))
        np.testing.assert_allclose(second[3:6], np.array([1.75, 0.0, 0.0]))

    def test_batched_differentiated_feedback_filter_alpha_smooths_rates(self) -> None:
        spec = DifferentiatedFeedbackSpec(
            enabled=True,
            true_weight_start=0.0,
            true_weight_end=0.0,
            reset_to_truth=False,
            filter_alpha=0.5,
        )
        observer = BatchedDifferentiatedFeedbackObserver(
            spec=spec,
            dt=0.02,
            num_envs=1,
            device=torch.device("cpu"),
        )
        first = torch.tensor([[0.0, 0.0, 0.0, 9.0, 8.0, 7.0, 1.0, 0.0, 0.0, 0.0, 6.0, 5.0, 4.0]], dtype=torch.float64)
        second = first.clone()
        second[:, 0] = 0.02
        third = first.clone()
        third[:, 0] = 0.08

        first_obs = observer.apply(first)
        second_obs = observer.apply(second)
        third_obs = observer.apply(third)

        np.testing.assert_allclose(first_obs[:, 3:6].numpy(), np.zeros((1, 3)))
        np.testing.assert_allclose(second_obs[:, 3:6].numpy(), np.array([[0.5, 0.0, 0.0]]))
        np.testing.assert_allclose(third_obs[:, 3:6].numpy(), np.array([[1.75, 0.0, 0.0]]))

    def test_differentiated_feedback_config_reads_filter_alpha(self) -> None:
        config = load_simulation_config("configs/env_hover_3d_target_recovery_step_large_differentiated.yaml")

        self.assertEqual(config.differentiated_feedback.filter_alpha, 0.35)


if __name__ == "__main__":
    unittest.main()
