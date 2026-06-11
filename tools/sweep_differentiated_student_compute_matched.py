"""Sweep differentiated students with MLP/RNN matched by per-step MACs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.sweep_differentiated_student_model_sizes import (
    alpha_tag,
    deep_copy,
    deep_merge,
    evaluate_checkpoint,
    load_sweep_config,
    print_summary,
    resolve_path,
    run_training,
    slugify,
    summarize_episode_metrics,
    write_csv,
    write_json,
    write_train_config,
)


DEFAULT_SWEEP_CONFIG: dict[str, Any] = {
    "alphas": [0.08, 0.12, 0.20, 0.35, 1.0],
    "architectures": ["mlp", "rnn"],
    "dataset": "datasets/target_recovery_teacher_ppo.npz",
    "output_dir": "runs/differentiated_student_compute_matched_sweep",
    "force": False,
    "observation_dim": 13,
    "action_dim": 3,
    "observer": {
        "dt": 0.02,
        "reset_to_truth": False,
    },
    "compute_budgets": {
        "mac4k": {
            "expected_macs": 4832,
            "mlp": {"hidden_sizes": [56, 57], "activation": "relu"},
            "rnn": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 32,
                "num_layers": 1,
                "dropout": 0.0,
            },
        },
        "mac16k": {
            "expected_macs": 15808,
            "mlp": {"hidden_sizes": [127, 99], "activation": "relu"},
            "rnn": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 64,
                "num_layers": 1,
                "dropout": 0.0,
            },
        },
        "mac56k": {
            "expected_macs": 56192,
            "mlp": {"hidden_sizes": [224, 222], "activation": "relu"},
            "rnn": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.0,
            },
        },
        "mac121k": {
            "expected_macs": 121152,
            "mlp": {"hidden_sizes": [354, 315], "activation": "relu"},
            "rnn": {
                "sequence_length": 32,
                "stride": 4,
                "hidden_size": 192,
                "num_layers": 1,
                "dropout": 0.0,
            },
        },
        "mac211k": {
            "expected_macs": 210688,
            "mlp": {"hidden_sizes": [522, 379], "activation": "relu"},
            "rnn": {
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
    (output_dir / "sweep_config_resolved.yaml").write_text(
        yaml.safe_dump(sweep_config, sort_keys=False),
        encoding="utf-8",
    )

    alphas = [float(value) for value in sweep_config["alphas"]]
    architectures = [str(item).strip().lower() for item in sweep_config["architectures"] if str(item).strip()]
    compute_budgets = dict(sweep_config["compute_budgets"])
    evaluation_cfg = sweep_config["evaluation"]
    seeds = list(
        range(
            int(evaluation_cfg["seed_start"]),
            int(evaluation_cfg["seed_start"]) + int(evaluation_cfg["episodes"]),
        )
    )
    all_summaries: list[dict[str, Any]] = []
    all_episode_rows: list[dict[str, Any]] = []

    for alpha in alphas:
        for budget_name, budget_cfg_raw in compute_budgets.items():
            budget_name = str(budget_name)
            budget_cfg = dict(budget_cfg_raw)
            compute_macs = int(budget_cfg["expected_macs"])
            for architecture in architectures:
                model_cfg = dict(budget_cfg[architecture])
                run_name = f"{architecture}_{slugify(budget_name)}_alpha{alpha_tag(alpha)}"
                train_output_dir = output_dir / "runs" / run_name
                config_path = config_dir / f"{run_name}.yaml"
                write_train_config(
                    config_path,
                    architecture=architecture,
                    model_size=budget_name,
                    alpha=alpha,
                    dataset_path=sweep_config["dataset"],
                    output_dir=train_output_dir,
                    observer_dt=float(sweep_config["observer"]["dt"]),
                    reset_to_truth=bool(sweep_config["observer"]["reset_to_truth"]),
                    model_cfg=model_cfg,
                    train_cfg=sweep_config["train"][architecture],
                )
                checkpoint_path = train_output_dir / "best_model.pt"
                if bool(sweep_config["force"]) or not checkpoint_path.is_file():
                    run_training(config_path)
                else:
                    print(f"Skipping existing training output: {checkpoint_path}")
                episodes = evaluate_checkpoint(
                    checkpoint_path=checkpoint_path,
                    eval_env_config=resolve_path(evaluation_cfg["env_config"]),
                    alpha=alpha,
                    architecture=architecture,
                    model_size=budget_name,
                    seeds=seeds,
                    max_steps=evaluation_cfg.get("max_steps"),
                )
                summary = summarize_episode_metrics(alpha, architecture, budget_name, episodes)
                summary["compute_macs"] = compute_macs
                all_summaries.append(summary)
                episode_rows = [
                    dict(asdict(item), compute_macs=compute_macs)
                    for item in episodes
                ]
                all_episode_rows.extend(episode_rows)
                write_json(results_dir / f"{run_name}_episodes.json", episode_rows)
                write_json(results_dir / f"{run_name}_summary.json", summary)
                write_csv(results_dir / f"{run_name}_episodes.csv", episode_rows)
                print_summary(summary)

    write_json(results_dir / "all_episodes.json", all_episode_rows)
    write_json(results_dir / "summary.json", all_summaries)
    write_csv(results_dir / "all_episodes.csv", all_episode_rows)
    write_csv(results_dir / "summary.csv", all_summaries)
    print(f"Wrote sweep results to {results_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Sweep YAML config path.")
    parser.add_argument("--alphas", default=None, help="Comma-separated observer filter_alpha values.")
    parser.add_argument("--architectures", default=None, help="Comma-separated architectures.")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--eval-env-config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--eval-seed-start", type=int, default=None)
    parser.add_argument("--eval-max-steps", type=int, default=None)
    parser.add_argument("--force", action="store_true", default=None)
    return parser.parse_args()


def build_sweep_config(args: argparse.Namespace) -> dict[str, Any]:
    config = deep_copy(DEFAULT_SWEEP_CONFIG)
    if args.config:
        config = deep_merge(config, load_sweep_config(resolve_path(args.config)))
    apply_cli_overrides(config, args)
    validate_sweep_config(config)
    return config


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.alphas is not None:
        config["alphas"] = [float(item.strip()) for item in args.alphas.split(",") if item.strip()]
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
    if args.device is not None:
        for architecture in ["mlp", "rnn"]:
            config.setdefault("train", {}).setdefault(architecture, {})["device"] = args.device
    if args.epochs is not None:
        for architecture in ["mlp", "rnn"]:
            config.setdefault("train", {}).setdefault(architecture, {})["epochs"] = args.epochs


def validate_sweep_config(config: dict[str, Any]) -> None:
    observation_dim = int(config.get("observation_dim", 13))
    action_dim = int(config.get("action_dim", 3))
    architectures = [str(item).lower() for item in config.get("architectures", [])]
    if not architectures:
        raise ValueError("sweep config requires at least one architecture.")
    for architecture in architectures:
        if architecture not in {"mlp", "rnn"}:
            raise ValueError(f"Unsupported architecture in sweep config: {architecture}")
        if architecture not in config.get("train", {}):
            raise ValueError(f"Missing train.{architecture} config.")
    for alpha in config.get("alphas", []):
        value = float(alpha)
        if value < 0.0 or value > 1.0:
            raise ValueError(f"alpha must be within [0, 1], got {value}.")
    for budget_name, budget_cfg_raw in dict(config.get("compute_budgets", {})).items():
        budget_cfg = dict(budget_cfg_raw)
        expected_macs = int(budget_cfg["expected_macs"])
        mlp_cfg = dict(budget_cfg["mlp"])
        rnn_cfg = dict(budget_cfg["rnn"])
        actual_mlp_macs = mlp_macs(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_sizes=[int(value) for value in mlp_cfg["hidden_sizes"]],
        )
        actual_rnn_macs = rnn_macs(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_size=int(rnn_cfg["hidden_size"]),
            num_layers=int(rnn_cfg.get("num_layers", 1)),
        )
        if actual_mlp_macs != expected_macs or actual_rnn_macs != expected_macs:
            raise ValueError(
                f"Budget {budget_name!r} is not compute-matched: "
                f"expected={expected_macs}, mlp={actual_mlp_macs}, rnn={actual_rnn_macs}."
            )


def mlp_macs(*, observation_dim: int, action_dim: int, hidden_sizes: list[int]) -> int:
    if not hidden_sizes:
        raise ValueError("MLP hidden_sizes must not be empty.")
    previous = int(observation_dim)
    total = 0
    for hidden_size in hidden_sizes:
        hidden = int(hidden_size)
        total += previous * hidden
        previous = hidden
    total += previous * (int(action_dim) + int(observation_dim))
    return int(total)


def rnn_macs(*, observation_dim: int, action_dim: int, hidden_size: int, num_layers: int) -> int:
    hidden = int(hidden_size)
    layers = int(num_layers)
    if hidden <= 0 or layers <= 0:
        raise ValueError("RNN hidden_size and num_layers must be positive.")
    total = 0
    input_dim = int(observation_dim)
    for _ in range(layers):
        total += 3 * hidden * input_dim + 3 * hidden * hidden
        input_dim = hidden
    total += hidden * (int(action_dim) + int(observation_dim))
    return int(total)


if __name__ == "__main__":
    main()
