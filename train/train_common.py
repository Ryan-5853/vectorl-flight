"""Shared Stable-Baselines3 training entry points."""

from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization

from .callbacks import ExperimentCallback
from .env_factory import load_training_config, make_vector_env
from .experiment import create_experiment, write_json


ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
}


def train_from_config(config_path: str | Path, *, algorithm_name: str | None = None):
    config_path = Path(config_path)
    config = load_training_config(config_path)
    algorithm_cfg = dict(config.get("algorithm", {}))
    resolved_algorithm_name = algorithm_name or str(algorithm_cfg.get("name", "PPO"))
    resolved_algorithm_name = resolved_algorithm_name.upper()
    if resolved_algorithm_name not in ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {resolved_algorithm_name}")

    seed = int(config.get("seed", 0))
    set_global_seed(seed)
    paths = create_experiment(config_path, config)
    write_json(paths.run_dir / "resolved_config.json", config)

    train_env = make_vector_env(config, run_dir=paths.run_dir, eval_env=False)
    eval_env = make_vector_env(config, run_dir=paths.run_dir, eval_env=True)
    resume_cfg = dict(config.get("resume", {}))
    if resume_cfg.get("vecnormalize"):
        load_vecnormalize_stats(train_env, resume_cfg["vecnormalize"])
    sync_vecnormalize(train_env, eval_env)

    train_cfg = config.get("train", {})
    device = str(train_cfg.get("device", "auto"))
    tensorboard_log = paths.logs_dir / "tensorboard"
    if resume_cfg.get("checkpoint"):
        model = load_model(
            resolved_algorithm_name,
            checkpoint_path=resume_cfg["checkpoint"],
            env=train_env,
            tensorboard_log=tensorboard_log,
            device=device,
        )
    else:
        model = build_model(
            resolved_algorithm_name,
            policy=str(algorithm_cfg.pop("policy", "MlpPolicy")),
            env=train_env,
            algorithm_cfg=algorithm_cfg,
            tensorboard_log=tensorboard_log,
            seed=seed,
            device=device,
        )
    callback = ExperimentCallback(
        run_dir=paths.run_dir,
        train_env=train_env,
        eval_env=eval_env,
        eval_freq=int(train_cfg.get("eval_freq", 10000)),
        save_freq=int(train_cfg.get("save_freq", 50000)),
        eval_episodes=int(train_cfg.get("eval_episodes", 5)),
        timelapse_seeds=list(train_cfg.get("timelapse_seeds", [0, 1, 2])),
    )
    total_timesteps = int(train_cfg.get("total_timesteps", 500000))
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=bool(train_cfg.get("progress_bar", False)),
        tb_log_name=config.get("experiment_name", resolved_algorithm_name.lower()),
        reset_num_timesteps=bool(train_cfg.get("reset_num_timesteps", True)),
    )
    final_path = paths.models_dir / "final_model"
    model.save(str(final_path))
    if isinstance(train_env, VecNormalize):
        train_env.save(str(paths.models_dir / "vecnormalize.pkl"))
    train_env.close()
    eval_env.close()
    write_json(
        paths.run_dir / "complete.json",
        {
            "status": "complete",
            "total_timesteps": total_timesteps,
            "final_model": str(final_path.with_suffix(".zip")),
        },
    )
    return paths


def build_model(
    algorithm_name: str,
    *,
    policy: str,
    env,
    algorithm_cfg: dict[str, Any],
    tensorboard_log: Path,
    seed: int,
    device: str,
):
    algorithm_cls = ALGORITHMS[algorithm_name]
    sanitized_cfg = {
        key: value
        for key, value in algorithm_cfg.items()
        if key not in {"name", "policy"}
    }
    return algorithm_cls(
        policy,
        env,
        tensorboard_log=str(tensorboard_log),
        seed=seed,
        device=device,
        verbose=1,
        **sanitized_cfg,
    )


def load_model(
    algorithm_name: str,
    *,
    checkpoint_path: str | Path,
    env,
    tensorboard_log: Path,
    device: str,
):
    algorithm_cls = ALGORITHMS[algorithm_name]
    return algorithm_cls.load(
        str(checkpoint_path),
        env=env,
        tensorboard_log=str(tensorboard_log),
        device=device,
        verbose=1,
    )


def load_vecnormalize_stats(env, path: str | Path) -> None:
    if not isinstance(env, VecNormalize):
        return
    with Path(path).open("rb") as file:
        loaded = pickle.load(file)
    env.obs_rms = loaded.obs_rms
    env.ret_rms = loaded.ret_rms
    env.clip_obs = loaded.clip_obs
    env.epsilon = loaded.epsilon


def sync_vecnormalize(train_env, eval_env) -> None:
    if isinstance(train_env, VecNormalize) and isinstance(eval_env, VecNormalize):
        sync_envs_normalization(train_env, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args(default_config: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config)
    return parser.parse_args()
