"""Training callbacks for logging, checkpoints, and timelapse rollouts."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import sync_envs_normalization

from .experiment import append_jsonl


class ExperimentCallback(BaseCallback):
    """Record training metadata, checkpoints, eval rollouts, and progress traces."""

    def __init__(
        self,
        *,
        run_dir: Path,
        train_env,
        eval_env,
        eval_freq: int,
        save_freq: int,
        eval_episodes: int,
        timelapse_seeds: list[int] | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.run_dir = run_dir
        self.train_env = train_env
        self.eval_env = eval_env
        self.eval_freq = max(1, eval_freq)
        self.save_freq = max(1, save_freq)
        self.eval_episodes = max(1, eval_episodes)
        self.timelapse_seeds = timelapse_seeds or [0]
        self.metrics_jsonl = run_dir / "logs" / "metrics.jsonl"
        self.metrics_csv = run_dir / "logs" / "metrics.csv"
        self.start_time = time.perf_counter()
        self._csv_initialized = False

    def _on_training_start(self) -> None:
        append_jsonl(
            self.run_dir / "logs" / "events.jsonl",
            {
                "event": "training_start",
                "timesteps": self.num_timesteps,
                "elapsed_sec": 0.0,
            },
        )

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            self._save_checkpoint()
        if self.num_timesteps % self.eval_freq == 0:
            metrics = self._evaluate()
            self._write_metrics(metrics)
            self._save_timelapse_rollouts()
        return True

    def _on_training_end(self) -> None:
        self._save_checkpoint(name="final")
        metrics = self._evaluate()
        metrics["event"] = "training_end"
        self._write_metrics(metrics)
        self._save_timelapse_rollouts(label="final")

    def _save_checkpoint(self, name: str | None = None) -> None:
        label = name or f"step_{self.num_timesteps}"
        checkpoint_path = self.run_dir / "checkpoints" / label
        self.model.save(str(checkpoint_path))
        append_jsonl(
            self.run_dir / "logs" / "events.jsonl",
            {
                "event": "checkpoint",
                "timesteps": self.num_timesteps,
                "path": str(checkpoint_path.with_suffix(".zip")),
                "elapsed_sec": time.perf_counter() - self.start_time,
            },
        )

    def _evaluate(self) -> dict[str, Any]:
        self._sync_eval_normalization()
        episode_rewards = []
        episode_lengths = []
        final_errors = []
        for episode in range(self.eval_episodes):
            obs = self.eval_env.reset()
            done = np.array([False])
            episode_reward = 0.0
            episode_length = 0
            last_info: dict[str, Any] = {}
            while not bool(done[0]):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, rewards, done, infos = self.eval_env.step(action)
                episode_reward += float(rewards[0])
                episode_length += 1
                last_info = dict(infos[0])
                if episode_length >= 5000:
                    break
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            final_errors.append(
                {
                    "position_error": float(last_info.get("position_error", np.nan)),
                    "velocity_error": float(last_info.get("velocity_error", np.nan)),
                    "attitude_error": float(last_info.get("attitude_error", np.nan)),
                    "angular_rate_error": float(last_info.get("angular_rate_error", np.nan)),
                    "success": bool(last_info.get("success", False)),
                }
            )
        return {
            "event": "eval",
            "timesteps": self.num_timesteps,
            "elapsed_sec": time.perf_counter() - self.start_time,
            "reward_mean": float(np.mean(episode_rewards)),
            "reward_std": float(np.std(episode_rewards)),
            "episode_length_mean": float(np.mean(episode_lengths)),
            "reward_per_step_mean": float(
                np.mean(
                    [
                        reward / max(length, 1)
                        for reward, length in zip(episode_rewards, episode_lengths)
                    ]
                )
            ),
            "success_rate": float(np.mean([item["success"] for item in final_errors])),
            "final_errors": final_errors,
        }

    def _write_metrics(self, metrics: dict[str, Any]) -> None:
        append_jsonl(self.metrics_jsonl, metrics)
        row = {
            "timesteps": metrics["timesteps"],
            "elapsed_sec": metrics["elapsed_sec"],
            "reward_mean": metrics["reward_mean"],
            "reward_std": metrics["reward_std"],
            "episode_length_mean": metrics["episode_length_mean"],
            "reward_per_step_mean": metrics["reward_per_step_mean"],
            "success_rate": metrics["success_rate"],
        }
        with self.metrics_csv.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row.keys()))
            if not self._csv_initialized:
                writer.writeheader()
                self._csv_initialized = True
            writer.writerow(row)

    def _save_timelapse_rollouts(self, label: str | None = None) -> None:
        self._sync_eval_normalization()
        label = label or f"step_{self.num_timesteps}"
        for seed in self.timelapse_seeds:
            rollout = self._collect_rollout(seed=seed)
            path = self.run_dir / "timelapse" / f"{label}_seed_{seed}.npz"
            np.savez_compressed(
                path,
                observations=rollout["observations"],
                actions=rollout["actions"],
                physical_actions=rollout["physical_actions"],
                rewards=rollout["rewards"],
                infos=np.asarray(rollout["infos"], dtype=object),
                timesteps=np.asarray([self.num_timesteps], dtype=np.int64),
                seed=np.asarray([seed], dtype=np.int64),
            )

    def _collect_rollout(self, *, seed: int) -> dict[str, Any]:
        try:
            self.eval_env.seed(seed)
        except Exception:
            pass
        obs = self.eval_env.reset()
        observations = []
        actions = []
        physical_actions = []
        rewards = []
        infos = []
        done = np.array([False])
        while not bool(done[0]) and len(observations) < 1200:
            raw_obs = self._raw_observation(obs)
            action, _ = self.model.predict(obs, deterministic=True)
            physical_action = self._physical_action(action)
            next_obs, reward, done, info = self.eval_env.step(action)
            observations.append(np.asarray(raw_obs[0], dtype=np.float32))
            actions.append(np.asarray(action[0], dtype=np.float32))
            physical_actions.append(np.asarray(physical_action, dtype=np.float32))
            rewards.append(float(reward[0]))
            infos.append(dict(info[0]))
            obs = next_obs
        return {
            "observations": np.asarray(observations, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "physical_actions": np.asarray(physical_actions, dtype=np.float32),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "infos": infos,
        }

    def _raw_observation(self, obs):
        getter = getattr(self.eval_env, "get_original_obs", None)
        if getter is not None:
            original = getter()
            if original is not None:
                return original
        return obs

    def _physical_action(self, action):
        try:
            physical = self.eval_env.env_method("physical_action", action[0])
            if physical:
                return physical[0]
        except Exception:
            pass
        return action[0]

    def _sync_eval_normalization(self) -> None:
        try:
            sync_envs_normalization(self.train_env, self.eval_env)
        except Exception:
            pass
