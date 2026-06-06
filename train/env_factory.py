"""Environment factory for Stable-Baselines3 training.

Training code calls this module instead of importing task implementations
directly. The simulator itself lives in ``sim`` and can be reused outside SB3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from sim.config import load_yaml
from sim import build_batched_tensor_vec_env, build_simulation_env, load_simulation_config


def load_hover_config(path: Path):
    return load_simulation_config(path)


def make_hover_env(config_path: str | Path):
    return build_simulation_env(config_path)


class Float32ObservationActionWrapper(gym.Wrapper):
    """Expose float32 spaces to Stable-Baselines3 while keeping sim internals intact."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=np.asarray(env.observation_space.low, dtype=np.float32),
            high=np.asarray(env.observation_space.high, dtype=np.float32),
            shape=env.observation_space.shape,
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=np.asarray(env.action_space.low, dtype=np.float32),
            high=np.asarray(env.action_space.high, dtype=np.float32),
            shape=env.action_space.shape,
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return np.asarray(observation, dtype=np.float32), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return np.asarray(observation, dtype=np.float32), reward, terminated, truncated, info

    def physical_action(self, action):
        return np.asarray(action, dtype=np.float32)


class NormalizeActionWrapper(gym.ActionWrapper):
    """Map normalized actions in [-1, 1] to the simulator's physical action space."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._physical_low = np.asarray(env.action_space.low, dtype=np.float32)
        self._physical_high = np.asarray(env.action_space.high, dtype=np.float32)
        self.action_space = gym.spaces.Box(
            low=-np.ones_like(self._physical_low, dtype=np.float32),
            high=np.ones_like(self._physical_high, dtype=np.float32),
            dtype=np.float32,
        )

    def action(self, action):
        normalized = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        return self._physical_low + 0.5 * (normalized + 1.0) * (
            self._physical_high - self._physical_low
        )

    def reverse_action(self, action):
        physical = np.asarray(action, dtype=np.float32)
        span = self._physical_high - self._physical_low
        return 2.0 * (physical - self._physical_low) / span - 1.0

    def physical_action(self, action):
        return self.action(action)


def make_single_env(
    env_config_path: str | Path,
    *,
    seed: int,
    normalize_action: bool = False,
    use_gpu_sampling: bool = False,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env = build_simulation_env(
            env_config_path,
            use_gpu_sampling=use_gpu_sampling,
        )
        env = Float32ObservationActionWrapper(env)
        if normalize_action:
            env = NormalizeActionWrapper(env)
        env.reset(seed=seed)
        return env

    return _init


def make_vector_env(
    train_config: dict[str, Any],
    *,
    run_dir: str | Path,
    eval_env: bool = False,
):
    env_cfg = train_config.get("env", {})
    seed = int(train_config.get("seed", 0))
    n_envs = 1 if eval_env else int(env_cfg.get("n_envs", 1))
    env_config_path = env_cfg.get("config", "configs/env_hover_3d.yaml")
    normalize_action = bool(env_cfg.get("normalize_action", False))
    use_gpu_sampling = bool(env_cfg.get("use_gpu_sampling", False))
    use_gpu_vecenv = bool(env_cfg.get("use_gpu_vecenv", False))
    vector_env = str(env_cfg.get("vector_env", "dummy")).lower()
    monitor_dir = Path(run_dir) / ("eval_monitor" if eval_env else "monitor")
    if use_gpu_vecenv:
        if vector_env != "dummy":
            raise ValueError("GPU VecEnv runs in-process; set env.vector_env to dummy.")
        env = build_batched_tensor_vec_env(
            env_config_path,
            num_envs=n_envs,
            seed=seed,
            normalize_action=normalize_action,
        )
        monitor_dir.mkdir(parents=True, exist_ok=True)
        env = VecMonitor(env, filename=str(monitor_dir / "vecmonitor.csv"))
        if bool(env_cfg.get("normalize_observation", False)):
            env = VecNormalize(
                env,
                norm_obs=True,
                norm_reward=not eval_env,
                clip_obs=float(env_cfg.get("clip_observation", 10.0)),
            )
        return env
    env_fns = [
        make_single_env(
            env_config_path,
            seed=seed + index,
            normalize_action=normalize_action,
            use_gpu_sampling=use_gpu_sampling,
        )
        for index in range(n_envs)
    ]
    vec_cls = SubprocVecEnv if vector_env == "subproc" and n_envs > 1 else DummyVecEnv
    env = vec_cls(env_fns)
    monitor_dir.mkdir(parents=True, exist_ok=True)
    env = VecMonitor(env, filename=str(monitor_dir / "vecmonitor.csv"))
    if bool(env_cfg.get("normalize_observation", False)):
        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=not eval_env,
            clip_obs=float(env_cfg.get("clip_observation", 10.0)),
        )
    return env


def load_training_config(path: str | Path) -> dict[str, Any]:
    return load_yaml(path)
