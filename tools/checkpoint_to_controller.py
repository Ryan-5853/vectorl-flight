"""Register an SB3 checkpoint as a WebUI controller.

This script does not rewrite SB3 model weights. It validates the `.zip`
checkpoint, records the paths and normalization metadata in a small registry,
and the WebUI loads that registry at startup.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers.sb3_policy import ALGORITHMS, SB3CheckpointController
from sim import build_simulation_env
from train.env_factory import load_training_config


DEFAULT_REGISTRY = PROJECT_ROOT / "webui" / "controller_registry.json"


def main() -> None:
    args = parse_args()
    checkpoint_path = resolve_path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    run_dir = resolve_run_dir(args.run_dir, checkpoint_path)
    train_config_path = resolve_optional_path(args.train_config)
    if train_config_path is None and run_dir is not None:
        candidate = run_dir / "configs" / "train.yaml"
        if candidate.is_file():
            train_config_path = candidate

    train_config = load_training_config(train_config_path) if train_config_path else {}
    algorithm = resolve_algorithm(args.algorithm, train_config)
    normalize_action = resolve_normalize_action(args.normalize_action, train_config)
    action_low, action_high, observation_mode, observation_feedback = resolve_training_env_metadata(
        train_config,
        run_dir,
    )
    feedback_override_path = resolve_optional_path(args.observation_feedback_config)
    if feedback_override_path is not None:
        observation_feedback = resolve_observation_feedback_override(feedback_override_path)
    vecnormalize_path = resolve_optional_path(args.vecnormalize)
    if vecnormalize_path is None and run_dir is not None:
        candidate = run_dir / "models" / "vecnormalize.pkl"
        if candidate.is_file():
            vecnormalize_path = candidate

    controller_id = args.id or default_controller_id(checkpoint_path, run_dir)
    label = args.label or default_label(controller_id, algorithm, checkpoint_path)

    spec = {
        "id": controller_id,
        "label": label,
        "type": "sb3",
        "algorithm": algorithm,
        "checkpoint_path": str(checkpoint_path),
        "vecnormalize_path": str(vecnormalize_path) if vecnormalize_path else None,
        "normalize_action": normalize_action,
        "action_low": action_low,
        "action_high": action_high,
        "observation_mode": observation_mode,
        "observation_feedback": observation_feedback,
        "deterministic": not args.stochastic,
        "device": args.device,
        "source_run_dir": str(run_dir) if run_dir else None,
        "train_config_path": str(train_config_path) if train_config_path else None,
    }

    validate_controller(spec)
    registry_path = resolve_path(args.registry)
    registry = load_registry(registry_path)
    upsert_controller(registry, spec)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Registered controller '{controller_id}' in {registry_path}")
    print(f"Restart WebUI and select '{label}' from the controller dropdown.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="SB3 .zip checkpoint path")
    parser.add_argument("--id", help="Stable controller id used by the WebUI")
    parser.add_argument("--label", help="Human-readable label in the WebUI dropdown")
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS), help="SB3 algorithm")
    parser.add_argument("--run-dir", help="Training run directory; inferred from runs/<run>/... when possible")
    parser.add_argument("--train-config", help="Training config yaml; defaults to <run>/configs/train.yaml")
    parser.add_argument("--vecnormalize", help="VecNormalize pickle; defaults to <run>/models/vecnormalize.pkl")
    parser.add_argument(
        "--observation-feedback-config",
        help=(
            "Environment yaml whose observation.differentiated_feedback is applied "
            "to the registered controller, overriding the source run."
        ),
    )
    parser.add_argument(
        "--normalize-action",
        choices=["auto", "true", "false"],
        default="auto",
        help="Whether the policy outputs normalized [-1, 1] actions",
    )
    parser.add_argument("--device", default="cpu", help="Torch device for WebUI inference")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy actions")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="WebUI controller registry path")
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def resolve_optional_path(path: str | None) -> Path | None:
    return resolve_path(path) if path else None


def resolve_run_dir(argument: str | None, checkpoint_path: Path) -> Path | None:
    if argument:
        return resolve_path(argument)
    for parent in checkpoint_path.parents:
        if parent.parent.name == "runs":
            return parent
    return None


def resolve_algorithm(argument: str | None, train_config: dict[str, Any]) -> str:
    value = argument or train_config.get("algorithm", {}).get("name", "PPO")
    algorithm = str(value).upper()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return algorithm


def resolve_normalize_action(argument: str, train_config: dict[str, Any]) -> bool:
    if argument == "true":
        return True
    if argument == "false":
        return False
    return bool(train_config.get("env", {}).get("normalize_action", True))


def default_controller_id(checkpoint_path: Path, run_dir: Path | None) -> str:
    stem = checkpoint_path.stem
    if run_dir is not None:
        stem = f"{run_dir.name}_{stem}"
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_").lower()
    return f"sb3_{safe}" if not safe.startswith("sb3_") else safe


def default_label(controller_id: str, algorithm: str, checkpoint_path: Path) -> str:
    del controller_id
    return f"{algorithm} {checkpoint_path.stem}"


def validate_controller(spec: dict[str, Any]) -> None:
    controller = SB3CheckpointController(
        checkpoint_path=spec["checkpoint_path"],
        algorithm=spec["algorithm"],
        name=spec["id"],
        label=spec["label"],
        vecnormalize_path=spec["vecnormalize_path"],
        normalize_action=spec["normalize_action"],
        action_low=spec.get("action_low"),
        action_high=spec.get("action_high"),
        observation_mode=str(spec.get("observation_mode", "absolute")),
        observation_feedback=spec.get("observation_feedback"),
        deterministic=spec["deterministic"],
        device=spec["device"],
    )
    del controller


def load_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"controllers": []}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("controllers"), list):
        raise ValueError(f"Invalid controller registry: {path}")
    return loaded


def upsert_controller(registry: dict[str, Any], spec: dict[str, Any]) -> None:
    controllers = registry.setdefault("controllers", [])
    controllers[:] = [item for item in controllers if item.get("id") != spec["id"]]
    controllers.append(spec)


def resolve_training_env_metadata(
    train_config: dict[str, Any],
    run_dir: Path | None,
) -> tuple[list[float] | None, list[float] | None, str, dict[str, Any] | None]:
    frozen_env_config = run_dir / "configs" / "env.yaml" if run_dir else None
    env_config = (
        frozen_env_config
        if frozen_env_config is not None and frozen_env_config.is_file()
        else train_config.get("env", {}).get("config")
    )
    if not env_config:
        return None, None, "absolute", None
    env_config_payload = load_training_config(env_config)
    env = build_simulation_env(env_config)
    observation_feedback = dict(
        env_config_payload.get("observation", {}).get("differentiated_feedback", {})
    )
    if not bool(observation_feedback.get("enabled", False)):
        observation_feedback = None
    else:
        observation_feedback.update(
            {
                "true_weight_start": 0.0,
                "true_weight_end": 0.0,
                "warmup_steps": 0,
                "decay_steps": 1,
                "reset_to_truth": False,
            }
        )
    return (
        [float(value) for value in env.action_space.low],
        [float(value) for value in env.action_space.high],
        str(env_config_payload.get("observation", {}).get("mode", "absolute")),
        observation_feedback,
    )


def resolve_observation_feedback_override(env_config: Path) -> dict[str, Any] | None:
    env_config_payload = load_training_config(env_config)
    observation_feedback = dict(
        env_config_payload.get("observation", {}).get("differentiated_feedback", {})
    )
    if not bool(observation_feedback.get("enabled", False)):
        return None
    observation_feedback.update(
        {
            "true_weight_start": 0.0,
            "true_weight_end": 0.0,
            "warmup_steps": 0,
            "decay_steps": 1,
            "reset_to_truth": False,
        }
    )
    return observation_feedback


if __name__ == "__main__":
    main()
