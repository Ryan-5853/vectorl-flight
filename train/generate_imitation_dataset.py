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
from tqdm.auto import tqdm

try:
    from .env_factory import load_training_config
    from .experiment import PROJECT_ROOT
except ImportError:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(PROJECT_ROOT))
    from train.env_factory import load_training_config
    from train.experiment import PROJECT_ROOT

from sim import (
    BatchedTensorFlightVecEnv,
    build_batched_tensor_vec_env,
    build_simulation_env,
    load_simulation_config,
)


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
        action = self.predict_batch(np.asarray(observation, dtype=np.float32).reshape(1, -1))
        return action[0]

    def predict_batch(self, observations: np.ndarray) -> np.ndarray:
        model_observation = np.asarray(observations, dtype=np.float32)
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
        action = np.asarray(action, dtype=np.float64)
        if action.ndim == 1:
            action = action.reshape(1, -1)
        if not self.normalize_action:
            return action
        normalized = np.clip(action, -1.0, 1.0)
        return self.action_low + 0.5 * (normalized + 1.0) * (self.action_high - self.action_low)


@dataclass
class EpisodeBuffer:
    observations: list[np.ndarray]
    actions: list[np.ndarray]
    rewards: list[float]
    episode_ids: list[int]
    timesteps: list[int]
    terminals: list[bool]
    observer_reset_flags: list[bool]

    @classmethod
    def empty(cls) -> "EpisodeBuffer":
        return cls([], [], [], [], [], [], [])

    def append(
        self,
        *,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        episode_id: int,
        timestep: int,
        terminal: bool,
        observer_reset_flag: bool,
    ) -> None:
        self.observations.append(np.asarray(observation, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.rewards.append(float(reward))
        self.episode_ids.append(int(episode_id))
        self.timesteps.append(int(timestep))
        self.terminals.append(bool(terminal))
        self.observer_reset_flags.append(bool(observer_reset_flag))

    def extend(self, other: "EpisodeBuffer") -> None:
        self.observations.extend(other.observations)
        self.actions.extend(other.actions)
        self.rewards.extend(other.rewards)
        self.episode_ids.extend(other.episode_ids)
        self.timesteps.extend(other.timesteps)
        self.terminals.extend(other.terminals)
        self.observer_reset_flags.extend(other.observer_reset_flags)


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
    env_config = load_simulation_config(env_config_path)
    max_steps = int(dataset_cfg.get("max_steps", env_config.max_steps))
    episodes = int(dataset_cfg.get("episodes", 128))
    seed = int(config.get("seed", 0))
    backend = str(dataset_cfg.get("backend", "serial")).lower()
    if backend in {"gpu", "gpu_vecenv", "vecenv", "batched"}:
        buffer, action_low, action_high = generate_batched_dataset(
            env_config_path=env_config_path,
            teacher_cfg=teacher_cfg,
            episodes=episodes,
            max_steps=max_steps,
            seed=seed,
            n_envs=int(dataset_cfg.get("n_envs", 256)),
        )
    else:
        buffer, action_low, action_high = generate_serial_dataset(
            env_config_path=env_config_path,
            teacher_cfg=teacher_cfg,
            episodes=episodes,
            max_steps=max_steps,
            seed=seed,
        )

    obs_array = np.asarray(buffer.observations, dtype=np.float32)
    action_array = np.asarray(buffer.actions, dtype=np.float32)
    metadata = {
        "config_path": str(config_path),
        "env_config": str(env_config_path),
        "teacher": json_safe(teacher_cfg),
        "backend": backend,
        "episodes": episodes,
        "samples": int(obs_array.shape[0]),
        "observation_dim": int(obs_array.shape[1]) if obs_array.ndim == 2 else 0,
        "action_dim": int(action_array.shape[1]) if action_array.ndim == 2 else 0,
        "action_low": [float(value) for value in action_low],
        "action_high": [float(value) for value in action_high],
    }
    np.savez_compressed(
        output_path,
        observations=obs_array,
        actions=action_array,
        rewards=np.asarray(buffer.rewards, dtype=np.float32),
        episode_ids=np.asarray(buffer.episode_ids, dtype=np.int32),
        timesteps=np.asarray(buffer.timesteps, dtype=np.int32),
        terminals=np.asarray(buffer.terminals, dtype=np.bool_),
        observer_reset_flags=np.asarray(buffer.observer_reset_flags, dtype=np.bool_),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    print(f"Wrote {obs_array.shape[0]} samples to {output_path}")


def generate_serial_dataset(
    *,
    env_config_path: Path,
    teacher_cfg: dict[str, Any],
    episodes: int,
    max_steps: int,
    seed: int,
) -> tuple[EpisodeBuffer, np.ndarray, np.ndarray]:
    env = build_simulation_env(env_config_path)
    teacher = build_teacher(teacher_cfg, env)
    buffer = EpisodeBuffer.empty()
    progress = tqdm(total=episodes, desc="Generating dataset", unit="episode")
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + episode)
            del info
            reset_observer_before_sample = True
            for step in range(max_steps):
                action = teacher.predict(observation)
                next_observation, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated or step + 1 >= max_steps)
                buffer.append(
                    observation=observation,
                    action=action,
                    reward=float(reward),
                    episode_id=episode,
                    timestep=step,
                    terminal=done,
                    observer_reset_flag=reset_observer_before_sample,
                )
                observation = next_observation
                reset_observer_before_sample = bool(info.get("target_retargeted", False))
                if done:
                    break
            progress.update(1)
    finally:
        progress.close()
        env.close()
    return (
        buffer,
        np.asarray(env.action_space.low, dtype=np.float64),
        np.asarray(env.action_space.high, dtype=np.float64),
    )


def generate_batched_dataset(
    *,
    env_config_path: Path,
    teacher_cfg: dict[str, Any],
    episodes: int,
    max_steps: int,
    seed: int,
    n_envs: int,
) -> tuple[EpisodeBuffer, np.ndarray, np.ndarray]:
    n_envs = max(1, min(int(n_envs), int(episodes)))
    env = build_batched_tensor_vec_env(
        env_config_path,
        num_envs=n_envs,
        seed=seed,
        normalize_action=False,
    )
    teacher = build_teacher(teacher_cfg, env)
    buffers: dict[int, EpisodeBuffer] = {}
    active_episode_ids: list[int | None] = []
    next_episode_id = 0
    for _ in range(n_envs):
        active_episode_ids.append(next_episode_id)
        buffers[next_episode_id] = EpisodeBuffer.empty()
        next_episode_id += 1
    timesteps = np.zeros(n_envs, dtype=np.int32)
    reset_flags = np.ones(n_envs, dtype=np.bool_)
    observations = env.reset()
    completed = 0
    progress = tqdm(total=episodes, desc="Generating dataset", unit="episode")
    try:
        while completed < episodes:
            active_mask = np.asarray([episode_id is not None for episode_id in active_episode_ids], dtype=bool)
            if not np.any(active_mask):
                break
            actions = teacher.predict_batch(observations)
            next_observations, rewards, dones, infos = env.step(actions.astype(np.float32))
            forced_dones = np.logical_and(active_mask, timesteps + 1 >= max_steps)
            done_mask = np.logical_or(dones, forced_dones)

            for env_index, episode_id in enumerate(active_episode_ids):
                if episode_id is None:
                    continue
                done = bool(done_mask[env_index])
                buffers[episode_id].append(
                    observation=observations[env_index],
                    action=actions[env_index],
                    reward=float(rewards[env_index]),
                    episode_id=episode_id,
                    timestep=int(timesteps[env_index]),
                    terminal=done,
                    observer_reset_flag=bool(reset_flags[env_index]),
                )
                reset_flags[env_index] = bool(infos[env_index].get("target_retargeted", False))
                timesteps[env_index] += 1
                if done:
                    completed += 1
                    progress.update(1)
                    if next_episode_id < episodes:
                        active_episode_ids[env_index] = next_episode_id
                        buffers[next_episode_id] = EpisodeBuffer.empty()
                        next_episode_id += 1
                        timesteps[env_index] = 0
                        reset_flags[env_index] = True
                    else:
                        active_episode_ids[env_index] = None
                        timesteps[env_index] = 0
                        reset_flags[env_index] = False

            manual_reset = np.logical_and(forced_dones, np.logical_not(dones))
            if np.any(manual_reset):
                reset_batched_env_indices(env, np.flatnonzero(manual_reset))
                next_observations = env._obs_numpy()
            observations = next_observations

        merged = EpisodeBuffer.empty()
        for episode_id in range(episodes):
            merged.extend(buffers[episode_id])
    finally:
        progress.close()
        env.close()
    return (
        merged,
        np.asarray(env._physical_low, dtype=np.float64),
        np.asarray(env._physical_high, dtype=np.float64),
    )


def reset_batched_env_indices(env: BatchedTensorFlightVecEnv, indices: np.ndarray) -> None:
    if indices.size == 0:
        return
    tensor = torch.as_tensor(indices, dtype=torch.long, device=env.device)
    env._reset_indices(tensor, use_options=False)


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
