"""Generate supervised control datasets from an existing teacher policy."""

from __future__ import annotations

import argparse
import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import VecNormalize

try:
    from .env_factory import NormalizeActionWrapper, load_training_config
    from .experiment import PROJECT_ROOT
except ImportError:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(PROJECT_ROOT))
    from train.env_factory import NormalizeActionWrapper, load_training_config
    from train.experiment import PROJECT_ROOT

from sim import build_simulation_env


ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
}


@dataclass
class SB3Teacher:
    model: Any
    vecnormalize: VecNormalize | None
    normalize_action: bool
    action_low: np.ndarray
    action_high: np.ndarray

    def predict(self, observation: np.ndarray) -> np.ndarray:
        model_observation = np.asarray(observation, dtype=np.float32)
        if self.vecnormalize is not None and getattr(self.vecnormalize, "norm_obs", False):
            obs_rms = self.vecnormalize.obs_rms
            model_observation = (model_observation - obs_rms.mean) / np.sqrt(
                obs_rms.var + self.vecnormalize.epsilon
            )
            model_observation = np.clip(
                model_observation,
                -self.vecnormalize.clip_obs,
                self.vecnormalize.clip_obs,
            ).astype(np.float32)
        action, _ = self.model.predict(model_observation, deterministic=True)
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if not self.normalize_action:
            return action
        normalized = np.clip(action, -1.0, 1.0)
        return self.action_low + 0.5 * (normalized + 1.0) * (self.action_high - self.action_low)


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    config = load_training_config(config_path)
    set_global_seed(int(config.get("seed", 0)))
    dataset_cfg = dict(config.get("dataset", {}))
    env_cfg = dict(config.get("env", {}))
    teacher_cfg = dict(config.get("teacher", {}))
    output_path = resolve_path(dataset_cfg.get("output", "datasets/imitation_dataset.npz"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env_config_path = resolve_path(env_cfg.get("config", "configs/env_hover_3d.yaml"))
    env = build_simulation_env(env_config_path)
    teacher = build_teacher(teacher_cfg, env)
    max_steps = int(dataset_cfg.get("max_steps", env.config.max_steps))
    episodes = int(dataset_cfg.get("episodes", 128))
    seed = int(config.get("seed", 0))

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    episode_ids: list[int] = []
    timesteps: list[int] = []
    terminals: list[bool] = []
    observer_reset_flags: list[bool] = []

    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        del info
        reset_observer_before_sample = True
        for step in range(max_steps):
            action = teacher.predict(observation)
            observations.append(np.asarray(observation, dtype=np.float32))
            actions.append(np.asarray(action, dtype=np.float32))
            episode_ids.append(episode)
            timesteps.append(step)
            observer_reset_flags.append(reset_observer_before_sample)
            reset_observer_before_sample = False
            next_observation, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))
            done = bool(terminated or truncated)
            terminals.append(done)
            observation = next_observation
            if bool(info.get("target_retargeted", False)):
                reset_observer_before_sample = True
            if done:
                break

    obs_array = np.asarray(observations, dtype=np.float32)
    action_array = np.asarray(actions, dtype=np.float32)
    metadata = {
        "config_path": str(config_path),
        "env_config": str(env_config_path),
        "teacher": json_safe(teacher_cfg),
        "episodes": episodes,
        "samples": int(obs_array.shape[0]),
        "observation_dim": int(obs_array.shape[1]) if obs_array.ndim == 2 else 0,
        "action_dim": int(action_array.shape[1]) if action_array.ndim == 2 else 0,
        "action_low": [float(value) for value in env.action_space.low],
        "action_high": [float(value) for value in env.action_space.high],
    }
    np.savez_compressed(
        output_path,
        observations=obs_array,
        actions=action_array,
        rewards=np.asarray(rewards, dtype=np.float32),
        episode_ids=np.asarray(episode_ids, dtype=np.int32),
        timesteps=np.asarray(timesteps, dtype=np.int32),
        terminals=np.asarray(terminals, dtype=np.bool_),
        observer_reset_flags=np.asarray(observer_reset_flags, dtype=np.bool_),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    env.close()
    print(f"Wrote {obs_array.shape[0]} samples to {output_path}")


def build_teacher(config: dict[str, Any], env) -> SB3Teacher:
    algorithm = str(config.get("algorithm", "PPO")).upper()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unsupported teacher algorithm: {algorithm}")
    checkpoint = resolve_path(config["checkpoint"])
    model = ALGORITHMS[algorithm].load(
        str(checkpoint),
        device=str(config.get("device", "cpu")),
    )
    vecnormalize = load_vecnormalize(config.get("vecnormalize"))
    action_low = np.asarray(env.action_space.low, dtype=np.float64)
    action_high = np.asarray(env.action_space.high, dtype=np.float64)
    return SB3Teacher(
        model=model,
        vecnormalize=vecnormalize,
        normalize_action=bool(config.get("normalize_action", True)),
        action_low=action_low,
        action_high=action_high,
    )


def load_vecnormalize(path: str | None) -> VecNormalize | None:
    if not path:
        return None
    with resolve_path(path).open("rb") as file:
        return pickle.load(file)


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/imitation_dataset_target_recovery.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    main()
