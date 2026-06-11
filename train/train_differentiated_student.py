"""Train students that act from differentiated observations and predict true observations."""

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

from sim.config import DifferentiatedFeedbackSpec
from sim.differentiated_feedback import DifferentiatedFeedbackObserver


class MultiTaskMLP(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_sizes: list[int],
        activation: str,
    ) -> None:
        super().__init__()
        activation_cls = activation_class(activation)
        layers: list[nn.Module] = []
        input_dim = observation_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, int(hidden_size)))
            layers.append(activation_cls())
            input_dim = int(hidden_size)
        self.encoder = nn.Sequential(*layers)
        self.action_head = nn.Linear(input_dim, action_dim)
        self.observation_head = nn.Linear(input_dim, observation_dim)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(observation)
        return self.action_head(encoded), self.observation_head(encoded)


class MultiTaskGRU(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=observation_dim,
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.action_head = nn.Linear(int(hidden_size), action_dim)
        self.observation_head = nn.Linear(int(hidden_size), observation_dim)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output, _ = self.gru(observation)
        return self.action_head(output), self.observation_head(output)


class FlatStudentDataset(Dataset):
    def __init__(
        self,
        student_observations: np.ndarray,
        teacher_actions: np.ndarray,
        true_observations: np.ndarray,
    ) -> None:
        self.student_observations = torch.as_tensor(student_observations, dtype=torch.float32)
        self.teacher_actions = torch.as_tensor(teacher_actions, dtype=torch.float32)
        self.true_observations = torch.as_tensor(true_observations, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.student_observations.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.student_observations[index],
            self.teacher_actions[index],
            self.true_observations[index],
        )


class SequenceStudentDataset(Dataset):
    def __init__(
        self,
        student_observations: np.ndarray,
        teacher_actions: np.ndarray,
        true_observations: np.ndarray,
        episode_ids: np.ndarray,
        *,
        sequence_length: int,
        stride: int,
    ) -> None:
        self.student_observations = torch.as_tensor(student_observations, dtype=torch.float32)
        self.teacher_actions = torch.as_tensor(teacher_actions, dtype=torch.float32)
        self.true_observations = torch.as_tensor(true_observations, dtype=torch.float32)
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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start, stop = self.windows[index]
        return (
            self.student_observations[start:stop],
            self.teacher_actions[start:stop],
            self.true_observations[start:stop],
        )


@dataclass
class PreparedData:
    student_observations: np.ndarray
    teacher_actions: np.ndarray
    true_observations: np.ndarray
    episode_ids: np.ndarray
    student_observation_mean: np.ndarray
    student_observation_std: np.ndarray
    teacher_action_mean: np.ndarray
    teacher_action_std: np.ndarray
    true_observation_mean: np.ndarray
    true_observation_std: np.ndarray


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    config = load_training_config(config_path)
    seed = int(config.get("seed", 0))
    set_global_seed(seed)
    dataset_cfg = dict(config.get("dataset", {}))
    observer_cfg = dict(config.get("observer", {}))
    model_cfg = dict(config.get("model", {}))
    train_cfg = dict(config.get("train", {}))

    dataset_path = resolve_path(dataset_cfg["path"])
    raw = np.load(dataset_path, allow_pickle=False)
    true_observations = np.asarray(raw["observations"], dtype=np.float32)
    teacher_actions = np.asarray(raw["actions"], dtype=np.float32)
    episode_ids = np.asarray(raw["episode_ids"], dtype=np.int32)
    reset_flags = np.asarray(
        raw["observer_reset_flags"]
        if "observer_reset_flags" in raw.files
        else raw["timesteps"] == 0,
        dtype=np.bool_,
    )
    student_observations = make_differentiated_observations(
        true_observations,
        reset_flags,
        dt=float(observer_cfg.get("dt", 0.02)),
        filter_alpha=float(observer_cfg.get("filter_alpha", 0.08)),
        reset_to_truth=bool(observer_cfg.get("reset_to_truth", False)),
    )
    data = prepare_data(student_observations, teacher_actions, true_observations, episode_ids)
    architecture = str(model_cfg.get("architecture", "mlp")).lower()
    if architecture == "rnn":
        dataset: Dataset = SequenceStudentDataset(
            data.student_observations,
            data.teacher_actions,
            data.true_observations,
            data.episode_ids,
            sequence_length=int(model_cfg.get("sequence_length", 32)),
            stride=int(model_cfg.get("stride", 4)),
        )
    else:
        dataset = FlatStudentDataset(
            data.student_observations,
            data.teacher_actions,
            data.true_observations,
        )
    if len(dataset) == 0:
        raise ValueError("Student dataset is empty after windowing.")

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
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=bool(train_cfg.get("pin_memory", False)),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(train_cfg.get("batch_size", 1024)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=bool(train_cfg.get("pin_memory", False)),
    )

    observation_dim = int(true_observations.shape[1])
    action_dim = int(teacher_actions.shape[1])
    model = build_model(model_cfg, observation_dim, action_dim)
    device = resolve_device(str(train_cfg.get("device", "cpu")))
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1.0e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-5)),
    )
    output_dir = resolve_path(train_cfg.get("output_dir", "runs/differentiated_student"))
    output_dir.mkdir(parents=True, exist_ok=True)
    action_loss_weight = float(train_cfg.get("action_loss_weight", 1.0))
    observation_loss_weight = float(train_cfg.get("observation_loss_weight", 1.0))
    best_validation = float("inf")
    final_metrics: dict[str, float] = {}
    for epoch in range(1, int(train_cfg.get("epochs", 80)) + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=device,
            action_loss_weight=action_loss_weight,
            observation_loss_weight=observation_loss_weight,
            non_blocking=bool(train_cfg.get("pin_memory", False)),
        )
        validation_metrics = run_epoch(
            model,
            validation_loader,
            optimizer=None,
            device=device,
            action_loss_weight=action_loss_weight,
            observation_loss_weight=observation_loss_weight,
            non_blocking=bool(train_cfg.get("pin_memory", False)),
        )
        final_metrics = validation_metrics
        print(
            f"epoch={epoch:04d} "
            f"train_total={train_metrics['total']:.6f} "
            f"train_action={train_metrics['action']:.6f} "
            f"train_observation={train_metrics['observation']:.6f} "
            f"validation_total={validation_metrics['total']:.6f} "
            f"validation_action={validation_metrics['action']:.6f} "
            f"validation_observation={validation_metrics['observation']:.6f}"
        )
        if validation_metrics["total"] < best_validation:
            best_validation = validation_metrics["total"]
            save_checkpoint(
                output_dir / "best_model.pt",
                model,
                data,
                config_path=config_path,
                dataset_path=dataset_path,
                config=config,
                metrics=validation_metrics,
                observation_dim=observation_dim,
                action_dim=action_dim,
            )
    save_checkpoint(
        output_dir / "final_model.pt",
        model,
        data,
        config_path=config_path,
        dataset_path=dataset_path,
        config=config,
        metrics=final_metrics,
        observation_dim=observation_dim,
        action_dim=action_dim,
    )
    print(f"Wrote differentiated student checkpoints to {output_dir}")


def make_differentiated_observations(
    observations: np.ndarray,
    reset_flags: np.ndarray,
    *,
    dt: float,
    filter_alpha: float,
    reset_to_truth: bool,
) -> np.ndarray:
    spec = DifferentiatedFeedbackSpec(
        enabled=True,
        true_weight_start=0.0,
        true_weight_end=0.0,
        decay_steps=1,
        warmup_steps=0,
        reset_to_truth=reset_to_truth,
        filter_alpha=filter_alpha,
    )
    observer = DifferentiatedFeedbackObserver(spec=spec, dt=dt)
    outputs = np.zeros_like(observations, dtype=np.float32)
    for index, observation in enumerate(observations):
        if bool(reset_flags[index]):
            observer.reset()
        outputs[index] = observer.apply(np.asarray(observation, dtype=np.float64)).astype(np.float32)
    return outputs


def prepare_data(
    student_observations: np.ndarray,
    teacher_actions: np.ndarray,
    true_observations: np.ndarray,
    episode_ids: np.ndarray,
) -> PreparedData:
    student_mean, student_std = mean_std(student_observations)
    action_mean, action_std = mean_std(teacher_actions)
    true_mean, true_std = mean_std(true_observations)
    return PreparedData(
        student_observations=(student_observations - student_mean) / student_std,
        teacher_actions=(teacher_actions - action_mean) / action_std,
        true_observations=(true_observations - true_mean) / true_std,
        episode_ids=episode_ids,
        student_observation_mean=student_mean.reshape(-1),
        student_observation_std=student_std.reshape(-1),
        teacher_action_mean=action_mean.reshape(-1),
        teacher_action_std=action_std.reshape(-1),
        true_observation_mean=true_mean.reshape(-1),
        true_observation_std=true_std.reshape(-1),
    )


def mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0, keepdims=True).astype(np.float32)
    std = values.std(axis=0, keepdims=True).astype(np.float32)
    return mean, np.maximum(std, 1e-6)


def build_model(config: dict[str, Any], observation_dim: int, action_dim: int) -> nn.Module:
    architecture = str(config.get("architecture", "mlp")).lower()
    if architecture == "rnn":
        return MultiTaskGRU(
            observation_dim,
            action_dim,
            hidden_size=int(config.get("hidden_size", 128)),
            num_layers=int(config.get("num_layers", 1)),
            dropout=float(config.get("dropout", 0.0)),
        )
    return MultiTaskMLP(
        observation_dim,
        action_dim,
        hidden_sizes=list(config.get("hidden_sizes", [256, 256])),
        activation=str(config.get("activation", "relu")),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    action_loss_weight: float,
    observation_loss_weight: float,
    non_blocking: bool,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.MSELoss()
    totals = {"total": 0.0, "action": 0.0, "observation": 0.0}
    total_items = 0
    for student_observations, teacher_actions, true_observations in loader:
        student_observations = student_observations.to(device, non_blocking=non_blocking)
        teacher_actions = teacher_actions.to(device, non_blocking=non_blocking)
        true_observations = true_observations.to(device, non_blocking=non_blocking)
        if training:
            optimizer.zero_grad(set_to_none=True)
        predicted_actions, predicted_observations = model(student_observations)
        action_loss = loss_fn(predicted_actions, teacher_actions)
        observation_loss = loss_fn(predicted_observations, true_observations)
        total_loss = action_loss_weight * action_loss + observation_loss_weight * observation_loss
        if training:
            total_loss.backward()
            optimizer.step()
        batch_size = int(student_observations.shape[0])
        totals["total"] += float(total_loss.detach().cpu()) * batch_size
        totals["action"] += float(action_loss.detach().cpu()) * batch_size
        totals["observation"] += float(observation_loss.detach().cpu()) * batch_size
        total_items += batch_size
    return {key: value / max(total_items, 1) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    data: PreparedData,
    *,
    config_path: Path,
    dataset_path: Path,
    config: dict[str, Any],
    metrics: dict[str, float],
    observation_dim: int,
    action_dim: int,
) -> None:
    metadata = {
        "config_path": str(config_path),
        "dataset_path": str(dataset_path),
        "config": json_safe(config),
        "metrics": metrics,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "student_observation_mean": data.student_observation_mean,
            "student_observation_std": data.student_observation_std,
            "teacher_action_mean": data.teacher_action_mean,
            "teacher_action_std": data.teacher_action_std,
            "true_observation_mean": data.true_observation_mean,
            "true_observation_std": data.true_observation_std,
            "metadata": metadata,
        },
        path,
    )


def activation_class(name: str) -> type[nn.Module]:
    normalized = name.lower()
    if normalized == "tanh":
        return nn.Tanh
    if normalized == "gelu":
        return nn.GELU
    if normalized == "silu":
        return nn.SiLU
    return nn.ReLU


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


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
    parser.add_argument("--config", default="configs/differentiated_student_mlp_alpha008.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    main()
