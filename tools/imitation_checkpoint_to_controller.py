"""Register a supervised imitation checkpoint as a WebUI controller."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers.imitation_policy import (
    DifferentiatedStudentCheckpointController,
    ImitationCheckpointController,
)
from train.env_factory import load_training_config


DEFAULT_REGISTRY = PROJECT_ROOT / "webui" / "controller_registry.json"


def main() -> None:
    args = parse_args()
    checkpoint_path = resolve_path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint_type = resolve_checkpoint_type(checkpoint_path, args.type)
    controller_id = args.id or default_controller_id(checkpoint_path)
    label = args.label or default_label(checkpoint_path)
    observation_mode = args.observation_mode
    if observation_mode == "auto":
        observation_mode = infer_observation_mode(checkpoint_path)
    spec = {
        "id": controller_id,
        "label": label,
        "type": checkpoint_type,
        "checkpoint_path": str(checkpoint_path),
        "observation_mode": observation_mode,
        "device": args.device,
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
    parser.add_argument("checkpoint", help="Supervised imitation .pt checkpoint path")
    parser.add_argument("--id", help="Stable controller id used by the WebUI")
    parser.add_argument("--label", help="Human-readable label in the WebUI dropdown")
    parser.add_argument(
        "--type",
        choices=["auto", "imitation", "differentiated_student"],
        default="auto",
        help="Checkpoint/controller type; auto detects from checkpoint fields",
    )
    parser.add_argument(
        "--observation-mode",
        choices=["auto", "absolute", "target_relative"],
        default="auto",
        help="Controller observation mode; auto infers from dataset/env metadata when available",
    )
    parser.add_argument("--device", default="cpu", help="Torch device for WebUI inference")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="WebUI controller registry path")
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def default_controller_id(checkpoint_path: Path) -> str:
    run_name = checkpoint_path.parent.name
    if checkpoint_path.parent.parent.name == "runs":
        run_name = checkpoint_path.parent.name
    elif checkpoint_path.parent.parent.parent.name == "runs":
        run_name = checkpoint_path.parent.parent.name
    stem = f"{run_name}_{checkpoint_path.stem}"
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_").lower()
    return f"imitation_{safe}" if not safe.startswith("imitation_") else safe


def default_label(checkpoint_path: Path) -> str:
    return f"Imitation {checkpoint_path.parent.name} {checkpoint_path.stem}"


def resolve_checkpoint_type(checkpoint_path: Path, argument: str) -> str:
    if argument != "auto":
        return argument
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "student_observation_mean" in payload and "teacher_action_mean" in payload:
        return "differentiated_student"
    return "imitation"


def infer_observation_mode(checkpoint_path: Path) -> str:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = dict(payload.get("metadata", {}))
    dataset_path = metadata.get("dataset_path")
    if dataset_path:
        try:
            dataset = np.load(resolve_path(dataset_path), allow_pickle=False)
            dataset_metadata = json.loads(str(dataset["metadata"]))
            env_config = dataset_metadata.get("env_config")
            if env_config:
                env_config_payload = load_training_config(resolve_path(env_config))
                return str(env_config_payload.get("observation", {}).get("mode", "absolute"))
        except (FileNotFoundError, KeyError, ValueError, TypeError, json.JSONDecodeError):
            pass
    full_config = dict(metadata.get("config", {}))
    train_dataset_path = full_config.get("dataset", {}).get("path")
    if train_dataset_path:
        try:
            dataset = np.load(resolve_path(train_dataset_path), allow_pickle=False)
            dataset_metadata = json.loads(str(dataset["metadata"]))
            env_config = dataset_metadata.get("env_config")
            if env_config:
                env_config_payload = load_training_config(resolve_path(env_config))
                return str(env_config_payload.get("observation", {}).get("mode", "absolute"))
        except (FileNotFoundError, KeyError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return "absolute"


def validate_controller(spec: dict[str, str]) -> None:
    controller_cls = (
        DifferentiatedStudentCheckpointController
        if spec["type"] == "differentiated_student"
        else ImitationCheckpointController
    )
    controller = controller_cls(
        checkpoint_path=spec["checkpoint_path"],
        name=spec["id"],
        label=spec["label"],
        observation_mode=spec.get("observation_mode", "absolute"),
        device=spec["device"],
    )
    del controller


def load_registry(path: Path) -> dict:
    if not path.is_file():
        return {"controllers": []}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("controllers"), list):
        raise ValueError(f"Invalid controller registry: {path}")
    return loaded


def upsert_controller(registry: dict, spec: dict) -> None:
    controllers = registry.setdefault("controllers", [])
    controllers[:] = [item for item in controllers if item.get("id") != spec["id"]]
    controllers.append(spec)


if __name__ == "__main__":
    main()
