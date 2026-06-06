"""Experiment run directory and metadata utilities."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ExperimentPaths:
    run_dir: Path
    configs_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    eval_dir: Path
    rollouts_dir: Path
    timelapse_dir: Path
    models_dir: Path


def create_experiment(
    train_config_path: str | Path,
    train_config: dict[str, Any],
) -> ExperimentPaths:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    experiment_name = str(train_config.get("experiment_name", "experiment"))
    run_name = f"{timestamp}_{experiment_name}"
    run_dir = PROJECT_ROOT / "runs" / run_name
    paths = ExperimentPaths(
        run_dir=run_dir,
        configs_dir=run_dir / "configs",
        checkpoints_dir=run_dir / "checkpoints",
        logs_dir=run_dir / "logs",
        eval_dir=run_dir / "eval",
        rollouts_dir=run_dir / "rollouts",
        timelapse_dir=run_dir / "timelapse",
        models_dir=run_dir / "models",
    )
    for path in paths.__dict__.values():
        path.mkdir(parents=True, exist_ok=True)

    train_config_path = Path(train_config_path)
    frozen_train_config = paths.configs_dir / "train.yaml"
    shutil.copy2(train_config_path, frozen_train_config)
    env_config = train_config.get("env", {}).get("config")
    if env_config:
        shutil.copy2(PROJECT_ROOT / env_config, paths.configs_dir / "env.yaml")

    write_json(paths.run_dir / "metadata.json", build_metadata(train_config_path, train_config))
    write_json(paths.run_dir / "manifest.json", build_manifest(paths, train_config))
    return paths


def build_metadata(
    train_config_path: Path,
    train_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "train_config_path": str(train_config_path),
        "experiment_name": train_config.get("experiment_name"),
        "seed": train_config.get("seed"),
        "git": git_metadata(),
        "packages": package_metadata(),
    }


def build_manifest(paths: ExperimentPaths, train_config: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_dir": str(paths.run_dir),
        "configs": {
            "train": str(paths.configs_dir / "train.yaml"),
            "env": str(paths.configs_dir / "env.yaml"),
        },
        "outputs": {
            "checkpoints": str(paths.checkpoints_dir),
            "models": str(paths.models_dir),
            "logs": str(paths.logs_dir),
            "eval": str(paths.eval_dir),
            "rollouts": str(paths.rollouts_dir),
            "timelapse": str(paths.timelapse_dir),
        },
        "algorithm": train_config.get("algorithm", {}),
        "train": train_config.get("train", {}),
        "env": train_config.get("env", {}),
    }


def git_metadata() -> dict[str, Any]:
    return {
        "commit": run_command(["git", "rev-parse", "HEAD"]),
        "status": run_command(["git", "status", "--short"]),
    }


def package_metadata() -> dict[str, str]:
    packages = ["gymnasium", "stable_baselines3", "torch", "numpy", "scipy"]
    versions: dict[str, str] = {}
    for package in packages:
        try:
            module = __import__(package)
            versions[package] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            versions[package] = f"unavailable: {exc}"
    return versions


def run_command(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

