"""Serial train/evaluate sweep for differentiated student model sizes."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers import ControllerRouter
from controllers.imitation_policy import DifferentiatedStudentCheckpointController
from sim import build_simulation_env
from sim.tasks import thrust_axis_angle_error
from train.env_factory import load_training_config


@dataclass(frozen=True)
class EpisodeMetrics:
    alpha: float
    architecture: str
    model_size: str
    seed: int
    steps: int
    survived: bool
    terminated: bool
    truncated: bool
    success_ever: bool
    success_final: bool
    total_reward: float
    mean_reward: float
    fuel_impulse: float
    gimbal_path: float
    gimbal_integral: float
    distance_integral: float
    mean_distance: float
    final_distance: float
    final_velocity_error: float
    final_attitude_error: float
    final_angular_rate_error: float
    mean_gimbal_saturation: float
    mean_action_delta: float
    mean_thrust: float
    max_distance: float


DEFAULT_SWEEP_CONFIG: dict[str, Any] = {
    "alpha": 1.0,
    "architectures": ["mlp", "rnn"],
    "dataset": "datasets/target_recovery_teacher_ppo.npz",
    "output_dir": "runs/differentiated_student_model_size_sweep",
    "force": False,
    "observer": {
        "dt": 0.02,
        "reset_to_truth": False,
    },
    "model_sizes": {
        "mlp": {
            "small": {
                "hidden_sizes": [128, 128],
                "activation": "relu",
            },
            "base": {
                "hidden_sizes": [256, 256, 128],
                "activation": "relu",
            },
            "large": {
                "hidden_sizes": [512, 512, 256],
                "activation": "relu",
            },
        },
        "rnn": {
            "small": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 64,
                "num_layers": 1,
                "dropout": 0.0,
            },
            "base": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.0,
            },
            "large": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 256,
                "num_layers": 1,
                "dropout": 0.0,
            },
        },
    },
    "train": {
        "mlp": {
            "epochs": 80,
            "batch_size": 16384,
            "learning_rate": 1.0e-3,
            "weight_decay": 1.0e-5,
            "validation_fraction": 0.1,
            "action_loss_weight": 1.0,
            "observation_loss_weight": 1.0,
            "num_workers": 2,
            "pin_memory": True,
            "device": "cuda:0",
        },
        "rnn": {
            "epochs": 80,
            "batch_size": 2048,
            "learning_rate": 5.0e-4,
            "weight_decay": 1.0e-5,
            "validation_fraction": 0.1,
            "action_loss_weight": 1.0,
            "observation_loss_weight": 1.0,
            "num_workers": 2,
            "pin_memory": True,
            "device": "cuda:0",
        },
    },
    "evaluation": {
        "env_config": "configs/env_hover_3d_target_recovery_step_large.yaml",
        "episodes": 32,
        "seed_start": 10000,
        "max_steps": None,
    },
}


def main() -> None:
    args = parse_args()
    sweep_config = build_sweep_config(args)
    output_dir = resolve_path(sweep_config["output_dir"])
    config_dir = output_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot_path = output_dir / "sweep_config_resolved.yaml"
    config_snapshot_path.write_text(yaml.safe_dump(sweep_config, sort_keys=False), encoding="utf-8")

    alpha = float(sweep_config["alpha"])
    architectures = [str(item).strip().lower() for item in sweep_config["architectures"] if str(item).strip()]
    evaluation_cfg = sweep_config["evaluation"]
    seeds = list(
        range(
            int(evaluation_cfg["seed_start"]),
            int(evaluation_cfg["seed_start"]) + int(evaluation_cfg["episodes"]),
        )
    )
    all_summaries: list[dict[str, Any]] = []
    all_episodes: list[EpisodeMetrics] = []

    for architecture in architectures:
        model_size_cfgs = dict(sweep_config["model_sizes"][architecture])
        for model_size, model_cfg_raw in model_size_cfgs.items():
            model_size = str(model_size).strip()
            model_cfg = dict(model_cfg_raw)
            run_name = f"{architecture}_{slugify(model_size)}_alpha{alpha_tag(alpha)}"
            train_output_dir = output_dir / "runs" / run_name
            config_path = config_dir / f"{run_name}.yaml"
            train_cfg = sweep_config["train"][architecture]
            write_train_config(
                config_path,
                architecture=architecture,
                model_size=model_size,
                alpha=alpha,
                dataset_path=sweep_config["dataset"],
                output_dir=train_output_dir,
                observer_dt=float(sweep_config["observer"]["dt"]),
                reset_to_truth=bool(sweep_config["observer"]["reset_to_truth"]),
                model_cfg=model_cfg,
                train_cfg=train_cfg,
            )
            checkpoint_path = train_output_dir / "best_model.pt"
            if bool(sweep_config["force"]) or not checkpoint_path.is_file():
                run_training(config_path)
            else:
                print(f"Skipping existing training output: {checkpoint_path}")
            episode_metrics = evaluate_checkpoint(
                checkpoint_path=checkpoint_path,
                eval_env_config=resolve_path(evaluation_cfg["env_config"]),
                alpha=alpha,
                architecture=architecture,
                model_size=model_size,
                seeds=seeds,
                max_steps=evaluation_cfg.get("max_steps"),
            )
            all_episodes.extend(episode_metrics)
            summary = summarize_episode_metrics(alpha, architecture, model_size, episode_metrics)
            all_summaries.append(summary)
            write_json(results_dir / f"{run_name}_episodes.json", [asdict(item) for item in episode_metrics])
            write_json(results_dir / f"{run_name}_summary.json", summary)
            write_csv(results_dir / f"{run_name}_episodes.csv", [asdict(item) for item in episode_metrics])
            print_summary(summary)

    write_json(results_dir / "all_episodes.json", [asdict(item) for item in all_episodes])
    write_json(results_dir / "summary.json", all_summaries)
    write_csv(results_dir / "all_episodes.csv", [asdict(item) for item in all_episodes])
    write_csv(results_dir / "summary.csv", all_summaries)
    print(f"Wrote sweep results to {results_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Sweep YAML config path.")
    parser.add_argument("--alpha", type=float, default=None, help="Fixed observer filter_alpha.")
    parser.add_argument("--architectures", default=None, help="Comma-separated architectures.")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--eval-env-config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--action-loss-weight", type=float, default=None)
    parser.add_argument("--observation-loss-weight", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--eval-seed-start", type=int, default=None)
    parser.add_argument("--eval-max-steps", type=int, default=None)
    parser.add_argument("--force", action="store_true", default=None, help="Retrain even when best_model.pt exists.")
    return parser.parse_args()


def build_sweep_config(args: argparse.Namespace) -> dict[str, Any]:
    config = deep_copy(DEFAULT_SWEEP_CONFIG)
    if args.config:
        loaded = load_sweep_config(resolve_path(args.config))
        config = deep_merge(config, loaded)
    apply_cli_overrides(config, args)
    validate_sweep_config(config)
    return config


def load_sweep_config(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected sweep config mapping at {path}")
    return loaded


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.alpha is not None:
        config["alpha"] = args.alpha
    if args.architectures is not None:
        config["architectures"] = [
            item.strip().lower() for item in args.architectures.split(",") if item.strip()
        ]
    if args.dataset is not None:
        config["dataset"] = args.dataset
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.force is True:
        config["force"] = True
    if args.eval_env_config is not None:
        config.setdefault("evaluation", {})["env_config"] = args.eval_env_config
    if args.eval_episodes is not None:
        config.setdefault("evaluation", {})["episodes"] = args.eval_episodes
    if args.eval_seed_start is not None:
        config.setdefault("evaluation", {})["seed_start"] = args.eval_seed_start
    if args.eval_max_steps is not None:
        config.setdefault("evaluation", {})["max_steps"] = args.eval_max_steps

    architectures = ["mlp", "rnn"]
    if args.device is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})["device"] = args.device
    if args.epochs is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})["epochs"] = args.epochs
    if args.weight_decay is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})["weight_decay"] = args.weight_decay
    if args.action_loss_weight is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})["action_loss_weight"] = args.action_loss_weight
    if args.observation_loss_weight is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})[
                "observation_loss_weight"
            ] = args.observation_loss_weight
    if args.num_workers is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})["num_workers"] = args.num_workers
    if args.pin_memory is not None:
        for architecture in architectures:
            config.setdefault("train", {}).setdefault(architecture, {})["pin_memory"] = args.pin_memory


def validate_sweep_config(config: dict[str, Any]) -> None:
    alpha = float(config.get("alpha", 1.0))
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be within [0, 1], got {alpha}.")
    architectures = [str(item).lower() for item in config.get("architectures", [])]
    if not architectures:
        raise ValueError("sweep config requires at least one architecture.")
    for architecture in architectures:
        if architecture not in {"mlp", "rnn"}:
            raise ValueError(f"Unsupported architecture in sweep config: {architecture}")
        if architecture not in config.get("model_sizes", {}):
            raise ValueError(f"Missing model_sizes.{architecture} config.")
        if not dict(config["model_sizes"][architecture]):
            raise ValueError(f"model_sizes.{architecture} must define at least one size.")
        if architecture not in config.get("train", {}):
            raise ValueError(f"Missing train.{architecture} config.")


def deep_copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deep_copy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def write_train_config(
    path: Path,
    *,
    architecture: str,
    model_size: str,
    alpha: float,
    dataset_path: str,
    output_dir: Path,
    observer_dt: float,
    reset_to_truth: bool,
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
) -> None:
    model: dict[str, Any]
    if architecture == "rnn":
        model = {
            "architecture": "rnn",
            "sequence_length": int(model_cfg.get("sequence_length", 32)),
            "stride": int(model_cfg.get("stride", 4)),
            "hidden_size": int(model_cfg.get("hidden_size", 128)),
            "num_layers": int(model_cfg.get("num_layers", 1)),
            "dropout": float(model_cfg.get("dropout", 0.0)),
        }
    elif architecture == "mlp":
        model = {
            "architecture": "mlp",
            "hidden_sizes": [int(value) for value in model_cfg.get("hidden_sizes", [256, 256, 128])],
            "activation": str(model_cfg.get("activation", "relu")),
        }
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    config = {
        "experiment_name": (
            f"differentiated_student_{architecture}_{slugify(model_size)}_alpha{alpha_tag(alpha)}"
        ),
        "seed": int(train_cfg.get("seed", 42)),
        "dataset": {"path": dataset_path},
        "observer": {
            "dt": float(observer_dt),
            "filter_alpha": float(alpha),
            "reset_to_truth": bool(reset_to_truth),
        },
        "model_size": model_size,
        "model": model,
        "train": {
            "output_dir": str(output_dir),
            "epochs": int(train_cfg["epochs"]),
            "batch_size": int(train_cfg["batch_size"]),
            "learning_rate": float(train_cfg["learning_rate"]),
            "weight_decay": float(train_cfg["weight_decay"]),
            "validation_fraction": float(train_cfg["validation_fraction"]),
            "action_loss_weight": float(train_cfg["action_loss_weight"]),
            "observation_loss_weight": float(train_cfg["observation_loss_weight"]),
            "num_workers": int(train_cfg["num_workers"]),
            "pin_memory": bool(train_cfg["pin_memory"]),
            "device": str(train_cfg["device"]),
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def run_training(config_path: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "train.train_differentiated_student",
        "--config",
        str(config_path),
    ]
    print(f"Training: {' '.join(command)}")
    started = time.perf_counter()
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    print(f"Training finished in {(time.perf_counter() - started) / 60.0:.2f} min")


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    eval_env_config: Path,
    alpha: float,
    architecture: str,
    model_size: str,
    seeds: list[int],
    max_steps: int | None,
) -> list[EpisodeMetrics]:
    env_config_payload = load_training_config(eval_env_config)
    env_observation_mode = str(env_config_payload.get("observation", {}).get("mode", "absolute"))
    controller_observation_mode = "absolute" if env_observation_mode == "target_relative" else "target_relative"
    metrics: list[EpisodeMetrics] = []
    for seed in seeds:
        env = build_simulation_env(eval_env_config)
        controller = DifferentiatedStudentCheckpointController(
            checkpoint_path=checkpoint_path,
            name=f"{architecture}_{slugify(model_size)}_alpha{alpha_tag(alpha)}",
            observation_mode=controller_observation_mode,
            device="cpu",
        )
        router = ControllerRouter(env, controller)
        metrics.append(
            rollout_metrics(
                router=router,
                alpha=alpha,
                architecture=architecture,
                model_size=model_size,
                seed=seed,
                max_steps=max_steps,
            )
        )
        env.close()
    return metrics


def rollout_metrics(
    *,
    router: ControllerRouter,
    alpha: float,
    architecture: str,
    model_size: str,
    seed: int,
    max_steps: int | None,
) -> EpisodeMetrics:
    router.reset(seed=seed)
    limit = int(max_steps if max_steps is not None else router.context.max_steps)
    dt = float(router.context.dt)
    previous_gimbal = np.zeros(2, dtype=np.float64)
    rewards: list[float] = []
    distances: list[float] = []
    velocity_errors: list[float] = []
    attitude_errors: list[float] = []
    angular_rate_errors: list[float] = []
    action_deltas: list[float] = []
    gimbal_saturations: list[float] = []
    thrusts: list[float] = []
    fuel_impulse = 0.0
    gimbal_path = 0.0
    gimbal_integral = 0.0
    success_ever = False
    terminated = False
    truncated = False

    for _ in range(limit):
        step = router.step()
        action = np.asarray(step.action, dtype=np.float64)
        thrust = max(float(action[0]), 0.0)
        gimbal = np.asarray(action[1:3], dtype=np.float64)
        target_position = np.asarray(
            step.info.get("target_position", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        state = router.env.state
        distance = float(np.linalg.norm(state.position - target_position))
        target_velocity = np.asarray(
            getattr(router.env.task, "task_config").target.get("velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_attitude = np.asarray(
            getattr(router.env.task, "task_config").target.get("attitude", [1.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        target_omega = np.asarray(
            getattr(router.env.task, "task_config").target.get("angular_velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        fuel_impulse += thrust * dt
        gimbal_path += float(np.linalg.norm(gimbal - previous_gimbal))
        gimbal_integral += float(np.linalg.norm(gimbal)) * dt
        previous_gimbal = gimbal.copy()
        rewards.append(float(step.reward))
        distances.append(distance)
        velocity_errors.append(float(np.linalg.norm(state.velocity - target_velocity)))
        attitude_errors.append(thrust_axis_angle_error(target_attitude, state.attitude))
        angular_rate_errors.append(float(np.linalg.norm(state.angular_velocity - target_omega)))
        action_deltas.append(float(step.info.get("action_delta", 0.0)))
        gimbal_saturations.append(float(step.info.get("gimbal_saturation", 0.0)))
        thrusts.append(thrust)
        success_ever = success_ever or bool(step.info.get("success", False))
        terminated = bool(step.terminated)
        truncated = bool(step.truncated)
        if step.terminated or step.truncated:
            break

    steps = len(rewards)
    survived = not terminated and steps >= limit
    return EpisodeMetrics(
        alpha=float(alpha),
        architecture=architecture,
        model_size=model_size,
        seed=int(seed),
        steps=steps,
        survived=bool(survived),
        terminated=bool(terminated),
        truncated=bool(truncated),
        success_ever=bool(success_ever),
        success_final=bool(success_ever and distances and distances[-1] <= 0.12),
        total_reward=float(np.sum(rewards)) if rewards else 0.0,
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        fuel_impulse=float(fuel_impulse),
        gimbal_path=float(gimbal_path),
        gimbal_integral=float(gimbal_integral),
        distance_integral=float(np.sum(distances) * dt) if distances else 0.0,
        mean_distance=float(np.mean(distances)) if distances else float("nan"),
        final_distance=float(distances[-1]) if distances else float("nan"),
        final_velocity_error=float(velocity_errors[-1]) if velocity_errors else float("nan"),
        final_attitude_error=float(attitude_errors[-1]) if attitude_errors else float("nan"),
        final_angular_rate_error=float(angular_rate_errors[-1]) if angular_rate_errors else float("nan"),
        mean_gimbal_saturation=float(np.mean(gimbal_saturations)) if gimbal_saturations else 0.0,
        mean_action_delta=float(np.mean(action_deltas)) if action_deltas else 0.0,
        mean_thrust=float(np.mean(thrusts)) if thrusts else 0.0,
        max_distance=float(np.max(distances)) if distances else float("nan"),
    )


def summarize_episode_metrics(
    alpha: float,
    architecture: str,
    model_size: str,
    episodes: list[EpisodeMetrics],
) -> dict[str, Any]:
    rows = [asdict(item) for item in episodes]
    summary: dict[str, Any] = {
        "alpha": float(alpha),
        "architecture": architecture,
        "model_size": model_size,
        "episodes": len(episodes),
    }
    for key in [
        "survived",
        "terminated",
        "truncated",
        "success_ever",
        "success_final",
    ]:
        summary[f"{key}_rate"] = float(np.mean([float(row[key]) for row in rows])) if rows else 0.0
    for key in [
        "steps",
        "total_reward",
        "mean_reward",
        "fuel_impulse",
        "gimbal_path",
        "gimbal_integral",
        "distance_integral",
        "mean_distance",
        "final_distance",
        "final_velocity_error",
        "final_attitude_error",
        "final_angular_rate_error",
        "mean_gimbal_saturation",
        "mean_action_delta",
        "mean_thrust",
        "max_distance",
    ]:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.nanmean(values)) if values.size else float("nan")
        summary[f"{key}_std"] = float(np.nanstd(values)) if values.size else float("nan")
    survived_rows = [row for row in rows if row["survived"]]
    if survived_rows:
        values = np.asarray([row["distance_integral"] for row in survived_rows], dtype=np.float64)
        summary["survived_distance_integral_mean"] = float(np.nanmean(values))
        summary["survived_distance_integral_std"] = float(np.nanstd(values))
    else:
        summary["survived_distance_integral_mean"] = float("nan")
        summary["survived_distance_integral_std"] = float("nan")
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    print(
        "SUMMARY "
        f"arch={summary['architecture']} size={summary['model_size']} "
        f"alpha={summary['alpha']:.4g} "
        f"survival={summary['survived_rate']:.3f} "
        f"fuel={summary['fuel_impulse_mean']:.3f} "
        f"gimbal_path={summary['gimbal_path_mean']:.3f} "
        f"distance_int={summary['distance_integral_mean']:.3f} "
        f"final_dist={summary['final_distance_mean']:.3f}"
    )


def alpha_tag(alpha: float) -> str:
    return f"{alpha:.4f}".rstrip("0").rstrip(".").replace(".", "p")


def slugify(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
