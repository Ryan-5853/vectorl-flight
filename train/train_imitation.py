"""Train supervised imitation policies from generated control datasets."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from .env_factory import load_training_config
    from .experiment import PROJECT_ROOT
except ImportError:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(PROJECT_ROOT))
    from train.env_factory import load_training_config
    from train.experiment import PROJECT_ROOT

from imitation.models import GRUImitationPolicy, MLPImitationPolicy


class FlatImitationDataset(Dataset):
    def __init__(self, observations: np.ndarray, actions: np.ndarray) -> None:
        self.observations = torch.as_tensor(observations, dtype=torch.float32)
        self.actions = torch.as_tensor(actions, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.observations.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.observations[index], self.actions[index]


class SequenceImitationDataset(Dataset):
    def __init__(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        episode_ids: np.ndarray,
        *,
        sequence_length: int,
        stride: int,
    ) -> None:
        self.observations = torch.as_tensor(observations, dtype=torch.float32)
        self.actions = torch.as_tensor(actions, dtype=torch.float32)
        self.windows: list[tuple[int, int]] = []
        sequence_length = int(sequence_length)
        stride = max(1, int(stride))
        for episode in np.unique(episode_ids):
            indices = np.flatnonzero(episode_ids == episode)
            if len(indices) < sequence_length:
                continue
            first = int(indices[0])
            last = int(indices[-1]) + 1
            for start in range(first, last - sequence_length + 1, stride):
                self.windows.append((start, start + sequence_length))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start, stop = self.windows[index]
        return self.observations[start:stop], self.actions[start:stop]


@dataclass
class NormalizedArrays:
    observations: np.ndarray
    actions: np.ndarray
    observation_mean: np.ndarray
    observation_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    config = load_training_config(config_path)
    seed = int(config.get("seed", 0))
    set_global_seed(seed)
    dataset_cfg = dict(config.get("dataset", {}))
    model_cfg = dict(config.get("model", {}))
    train_cfg = dict(config.get("train", {}))

    dataset_path = resolve_path(dataset_cfg["path"])
    loaded = np.load(dataset_path, allow_pickle=False)
    observations = np.asarray(loaded["observations"], dtype=np.float32)
    actions = np.asarray(loaded["actions"], dtype=np.float32)
    episode_ids = np.asarray(loaded["episode_ids"], dtype=np.int32)
    arrays = normalize_arrays(observations, actions)
    architecture = str(model_cfg.get("architecture", "mlp")).lower()
    if architecture == "rnn":
        dataset: Dataset = SequenceImitationDataset(
            arrays.observations,
            arrays.actions,
            episode_ids,
            sequence_length=int(model_cfg.get("sequence_length", 32)),
            stride=int(model_cfg.get("stride", 4)),
        )
    else:
        dataset = FlatImitationDataset(arrays.observations, arrays.actions)
    if len(dataset) == 0:
        raise ValueError("Imitation dataset is empty after windowing.")

    validation_fraction = float(train_cfg.get("validation_fraction", 0.1))
    validation_size = max(1, int(round(len(dataset) * validation_fraction)))
    train_size = max(1, len(dataset) - validation_size)
    if train_size + validation_size > len(dataset):
        validation_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=generator,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg.get("batch_size", 1024)),
        shuffle=True,
        drop_last=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=bool(train_cfg.get("pin_memory", False)),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(train_cfg.get("batch_size", 1024)),
        shuffle=False,
        drop_last=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=bool(train_cfg.get("pin_memory", False)),
    )

    observation_dim = int(observations.shape[1])
    action_dim = int(actions.shape[1])
    model = build_model(model_cfg, observation_dim, action_dim)
    device = resolve_device(str(train_cfg.get("device", "cpu")))
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1.0e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-5)),
    )
    loss_fn = nn.MSELoss()
    best_validation = float("inf")
    output_dir = resolve_path(train_cfg.get("output_dir", "runs/imitation_model"))
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(train_cfg.get("epochs", 50))
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            non_blocking=bool(train_cfg.get("pin_memory", False)),
        )
        validation_loss = run_epoch(
            model,
            validation_loader,
            loss_fn=loss_fn,
            optimizer=None,
            device=device,
            non_blocking=bool(train_cfg.get("pin_memory", False)),
        )
        print(
            f"epoch={epoch:04d} train_loss={train_loss:.6f} "
            f"validation_loss={validation_loss:.6f}"
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            save_checkpoint(
                output_dir / "best_model.pt",
                model,
                arrays,
                config_path=config_path,
                dataset_path=dataset_path,
                model_cfg=model_cfg,
                observation_dim=observation_dim,
                action_dim=action_dim,
                validation_loss=validation_loss,
            )
    save_checkpoint(
        output_dir / "final_model.pt",
        model,
        arrays,
        config_path=config_path,
        dataset_path=dataset_path,
        model_cfg=model_cfg,
        observation_dim=observation_dim,
        action_dim=action_dim,
        validation_loss=validation_loss,
    )
    print(f"Wrote imitation checkpoints to {output_dir}")


def build_model(config: dict[str, Any], observation_dim: int, action_dim: int) -> nn.Module:
    architecture = str(config.get("architecture", "mlp")).lower()
    if architecture == "rnn":
        return GRUImitationPolicy(
            observation_dim,
            action_dim,
            hidden_size=int(config.get("hidden_size", 128)),
            num_layers=int(config.get("num_layers", 1)),
            dropout=float(config.get("dropout", 0.0)),
        )
    return MLPImitationPolicy(
        observation_dim,
        action_dim,
        hidden_sizes=list(config.get("hidden_sizes", [256, 256])),
        activation=str(config.get("activation", "relu")),
    )


def normalize_arrays(observations: np.ndarray, actions: np.ndarray) -> NormalizedArrays:
    observation_mean = observations.mean(axis=0, keepdims=True).astype(np.float32)
    observation_std = observations.std(axis=0, keepdims=True).astype(np.float32)
    action_mean = actions.mean(axis=0, keepdims=True).astype(np.float32)
    action_std = actions.std(axis=0, keepdims=True).astype(np.float32)
    observation_std = np.maximum(observation_std, 1e-6)
    action_std = np.maximum(action_std, 1e-6)
    return NormalizedArrays(
        observations=(observations - observation_mean) / observation_std,
        actions=(actions - action_mean) / action_std,
        observation_mean=observation_mean.reshape(-1),
        observation_std=observation_std.reshape(-1),
        action_mean=action_mean.reshape(-1),
        action_std=action_std.reshape(-1),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    non_blocking: bool,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0
    for observations, actions in loader:
        observations = observations.to(device, non_blocking=non_blocking)
        actions = actions.to(device, non_blocking=non_blocking)
        if training:
            optimizer.zero_grad(set_to_none=True)
        predictions = model(observations)
        loss = loss_fn(predictions, actions)
        if training:
            loss.backward()
            optimizer.step()
        batch_items = int(observations.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_items
        total_items += batch_items
    return total_loss / max(total_items, 1)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    arrays: NormalizedArrays,
    *,
    config_path: Path,
    dataset_path: Path,
    model_cfg: dict[str, Any],
    observation_dim: int,
    action_dim: int,
    validation_loss: float,
) -> None:
    metadata = {
        "config_path": str(config_path),
        "dataset_path": str(dataset_path),
        "model": model_cfg,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "validation_loss": float(validation_loss),
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "observation_mean": arrays.observation_mean,
            "observation_std": arrays.observation_std,
            "action_mean": arrays.action_mean,
            "action_std": arrays.action_std,
            "metadata": metadata,
        },
        path,
    )


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Configured train.device={name!r}, but torch.cuda.is_available() is false."
        )
    return device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/imitation_train_mlp.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    main()
