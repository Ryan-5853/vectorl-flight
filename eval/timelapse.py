"""Inspect and render saved timelapse rollout archives.

Training callbacks write ``run_dir/timelapse/*.npz`` archives during evaluation.
Each archive contains one deterministic rollout from a checkpoint:

- observations: ``[position(3), velocity(3), quaternion(qw,qx,qy,qz), omega(3)]``
- actions: policy-space actions
- physical_actions: ``[thrust, alpha, beta]`` when available
- rewards: reward per environment step
- infos: dictionaries with target/error diagnostics
- timesteps/seed: checkpoint step and rollout seed

Use ``summary`` for quick inspection and ``render`` to sparsely sample archives
and export a GIF/MP4 training timelapse.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

Axes = Any
Line3DCollection = Any
_RENDER_DEPS: tuple[Any, Any, Any] | None = None


STEP_RE = re.compile(r"(?:^|_)step_(\d+)(?:_|$)")
SEED_RE = re.compile(r"(?:^|_)seed_(\d+)(?:\.|_|$)")


@dataclass(frozen=True)
class ArchiveInfo:
    path: Path
    timesteps: int
    seed: int
    reward_sum: float
    frames: int


@dataclass(frozen=True)
class RenderConfig:
    output: Path
    samples: int
    seed: int | None
    max_frames_per_rollout: int
    stride: int
    fps: int
    dpi: int
    width: float
    height: float
    trail: int
    elev: float
    azim: float


@dataclass(frozen=True)
class WebUIExportConfig:
    output: Path
    samples: int
    seed: int | None
    max_frames_per_rollout: int
    stride: int
    fps: int
    trail: int


def summarize_archive(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        observations = data["observations"]
        actions = data["actions"]
        physical_actions = data.get("physical_actions")
        rewards = data["rewards"]
        info = _archive_info_from_data(path, data)
        return {
            "path": str(path),
            "frames": int(observations.shape[0]),
            "observation_dim": int(observations.shape[1]) if observations.ndim == 2 else None,
            "action_dim": int(actions.shape[1]) if actions.ndim == 2 else None,
            "has_physical_actions": physical_actions is not None,
            "reward_sum": float(np.sum(rewards)),
            "reward_mean": float(np.mean(rewards)) if rewards.size else 0.0,
            "timesteps": info.timesteps,
            "seed": info.seed,
        }


def summarize_directory(path: Path) -> list[dict[str, Any]]:
    archives = _find_archives(path)
    return [summarize_archive(archive) for archive in archives]


def render_timelapse(path: Path, config: RenderConfig) -> list[ArchiveInfo]:
    plt, imageio, _ = _load_render_dependencies()
    selected = select_archives(path, samples=config.samples, seed=config.seed)
    if not selected:
        raise ValueError(f"No timelapse .npz archives found under {path}.")

    fig = plt.figure(figsize=(config.width, config.height), dpi=config.dpi)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.03, right=0.84, bottom=0.06, top=0.94)

    bounds = _compute_bounds(selected)
    writer = imageio.get_writer(config.output, mode="I", fps=config.fps)
    try:
        for index, archive in enumerate(selected, start=1):
            with np.load(archive.path, allow_pickle=True) as data:
                observations = np.asarray(data["observations"], dtype=np.float64)
                rewards = np.asarray(data["rewards"], dtype=np.float64)
                physical_actions = data.get("physical_actions")
                if physical_actions is not None:
                    physical_actions = np.asarray(physical_actions, dtype=np.float64)
                infos = list(data["infos"]) if "infos" in data else []

            indices = _sample_frame_indices(
                len(observations),
                max_frames=config.max_frames_per_rollout,
                stride=config.stride,
            )
            for frame_index in indices:
                _draw_frame(
                    ax=ax,
                    archive=archive,
                    archive_index=index,
                    archive_count=len(selected),
                    observations=observations,
                    physical_actions=physical_actions,
                    rewards=rewards,
                    infos=infos,
                    frame_index=frame_index,
                    bounds=bounds,
                    config=config,
                )
                fig.canvas.draw()
                frame = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()
                writer.append_data(frame)
    finally:
        writer.close()
        plt.close(fig)
    return selected


def export_webui_timelapse(path: Path, config: WebUIExportConfig) -> list[ArchiveInfo]:
    selected = select_archives(path, samples=config.samples, seed=config.seed)
    if not selected:
        raise ValueError(f"No timelapse .npz archives found under {path}.")
    payload = {
        "fps": config.fps,
        "trail": config.trail,
        "archives": [_archive_payload(archive, config) for archive in selected],
    }
    assets_dir = _copy_webui_assets(config.output)
    script_src = f"{assets_dir.name}/timelapse_viewer.js"
    config.output.write_text(_webui_html(payload, script_src), encoding="utf-8")
    return selected


def select_archives(path: Path, *, samples: int, seed: int | None) -> list[ArchiveInfo]:
    archives = [_read_archive_info(archive) for archive in _find_archives(path)]
    if seed is not None:
        archives = [archive for archive in archives if archive.seed == seed]
    archives = sorted(archives, key=lambda item: (item.timesteps, item.seed, str(item.path)))

    by_step: dict[int, list[ArchiveInfo]] = {}
    for archive in archives:
        by_step.setdefault(archive.timesteps, []).append(archive)

    one_per_step = [sorted(items, key=lambda item: (item.seed, str(item.path)))[0] for items in by_step.values()]
    one_per_step = sorted(one_per_step, key=lambda item: item.timesteps)
    return _sparse_sample(one_per_step, samples)


def _archive_payload(archive: ArchiveInfo, config: WebUIExportConfig) -> dict[str, Any]:
    with np.load(archive.path, allow_pickle=True) as data:
        observations = np.asarray(data["observations"], dtype=np.float64)
        rewards = np.asarray(data["rewards"], dtype=np.float64)
        physical_actions = data.get("physical_actions")
        if physical_actions is not None:
            physical_actions = np.asarray(physical_actions, dtype=np.float64)
        infos = list(data["infos"]) if "infos" in data else []

    indices = _sample_frame_indices(
        len(observations),
        max_frames=config.max_frames_per_rollout,
        stride=config.stride,
    )
    reward_prefix = np.cumsum(rewards) if rewards.size else np.zeros(len(observations), dtype=np.float64)
    frames = []
    for frame_index in indices:
        info = _info_at(infos, frame_index)
        target = _target_at(infos, frame_index)
        if target is None:
            target = np.zeros(3, dtype=np.float64)
        frame: dict[str, Any] = {
            "index": int(frame_index),
            "position": _round_list(observations[frame_index, 0:3]),
            "velocity": _round_list(observations[frame_index, 3:6]),
            "attitude": _round_list(observations[frame_index, 6:10]),
            "angularVelocity": _round_list(observations[frame_index, 10:13]),
            "reward": float(rewards[frame_index]) if rewards.size else 0.0,
            "returnSoFar": float(reward_prefix[frame_index]) if rewards.size else 0.0,
            "target": _round_list(target),
            "errors": {
                "position": _optional_float(info.get("position_error")),
                "velocity": _optional_float(info.get("velocity_error")),
                "attitude": _optional_float(info.get("attitude_error")),
                "angularRate": _optional_float(info.get("angular_rate_error")),
                "success": bool(info.get("success", False)),
            },
        }
        if physical_actions is not None and len(physical_actions) > frame_index:
            frame["physicalAction"] = _round_list(physical_actions[frame_index, 0:3])
        else:
            frame["physicalAction"] = [0.0, 0.0, 0.0]
        frames.append(frame)

    return {
        "path": str(archive.path),
        "timesteps": archive.timesteps,
        "seed": archive.seed,
        "rewardSum": archive.reward_sum,
        "sourceFrames": archive.frames,
        "frames": frames,
    }


def _copy_webui_assets(output: Path) -> Path:
    static_root = Path(__file__).resolve().parents[1] / "webui" / "static"
    assets_dir = output.with_name(f"{output.stem}_assets")
    vendor_dir = assets_dir / "vendor"
    vendor_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(static_root / "timelapse_viewer.js", assets_dir / "timelapse_viewer.js")
    for filename in ("three.module.js", "three.core.js", "OrbitControls.js"):
        shutil.copy2(static_root / "vendor" / filename, vendor_dir / filename)
    return assets_dir


def _webui_html(payload: dict[str, Any], script_src: str) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Training Timelapse</title>
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      overflow: hidden;
      background: #151719;
      color: #dfe5ec;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    #sceneCanvas {{
      width: 100vw;
      height: 100vh;
      display: block;
    }}
    .hud {{
      position: fixed;
      left: 16px;
      right: 16px;
      bottom: 16px;
      display: grid;
      grid-template-columns: minmax(260px, 1fr) minmax(320px, 1.5fr);
      gap: 12px;
      align-items: end;
      pointer-events: none;
    }}
    .panel {{
      background: rgba(20, 23, 26, 0.86);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 8px;
      padding: 12px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.28);
      backdrop-filter: blur(8px);
    }}
    .title {{
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0;
      margin-bottom: 8px;
      color: #ffffff;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px 12px;
      font: 12px/1.35 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: #c8d0d8;
    }}
    .timeline {{
      height: 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.16);
      overflow: hidden;
      margin-top: 10px;
    }}
    .timeline > div {{
      width: 0;
      height: 100%;
      background: #4f8cff;
    }}
    .controls {{
      display: flex;
      gap: 8px;
      pointer-events: auto;
      margin-top: 10px;
    }}
    button {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.18);
      background: rgba(255, 255, 255, 0.08);
      color: #f5f8fb;
      border-radius: 6px;
      height: 32px;
      padding: 0 12px;
      font-size: 13px;
      cursor: pointer;
    }}
    button:hover {{
      background: rgba(255, 255, 255, 0.14);
    }}
    @media (max-width: 760px) {{
      .hud {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <canvas id="sceneCanvas"></canvas>
  <div class="hud">
    <div class="panel">
      <div class="title" id="checkpointTitle">Training Timelapse</div>
      <div class="metrics">
        <div id="stepReadout">step -</div>
        <div id="seedReadout">seed -</div>
        <div id="frameReadout">frame -</div>
        <div id="returnReadout">return -</div>
      </div>
      <div class="timeline"><div id="timelineFill"></div></div>
      <div class="controls">
        <button id="pauseButton" type="button">暂停</button>
        <button id="resetButton" type="button">重播</button>
        <button id="recordButton" type="button">录制 WebM</button>
      </div>
    </div>
    <div class="panel">
      <div class="title">State</div>
      <div class="metrics">
        <div id="positionReadout">pos -</div>
        <div id="velocityReadout">vel -</div>
        <div id="targetReadout">target -</div>
        <div id="actionReadout">action -</div>
        <div id="errorReadout">error -</div>
        <div id="successReadout">success -</div>
      </div>
    </div>
  </div>
  <script id="timelapse-data" type="application/json">{html.escape(data, quote=False)}</script>
  <script type="module" src="{script_src}"></script>
</body>
</html>
"""


def _archive_info_from_data(path: Path, data: Any) -> ArchiveInfo:
    rewards = np.asarray(data["rewards"], dtype=np.float64)
    observations = np.asarray(data["observations"])
    timestep = _scalar_from_data(data, "timesteps")
    seed = _scalar_from_data(data, "seed")
    if timestep is None:
        match = STEP_RE.search(path.name)
        timestep = int(match.group(1)) if match else -1
    if seed is None:
        match = SEED_RE.search(path.name)
        seed = int(match.group(1)) if match else -1
    return ArchiveInfo(
        path=path,
        timesteps=int(timestep),
        seed=int(seed),
        reward_sum=float(np.sum(rewards)),
        frames=int(observations.shape[0]),
    )


def _read_archive_info(path: Path) -> ArchiveInfo:
    with np.load(path, allow_pickle=True) as data:
        return _archive_info_from_data(path, data)


def _scalar_from_data(data: Any, key: str) -> int | None:
    if key not in data:
        return None
    value = np.asarray(data[key]).reshape(-1)
    if value.size == 0:
        return None
    return int(value[0])


def _find_archives(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if (path / "timelapse").is_dir():
        path = path / "timelapse"
    return sorted(path.glob("*.npz"))


def _sparse_sample(items: list[ArchiveInfo], samples: int) -> list[ArchiveInfo]:
    if samples <= 0 or samples >= len(items):
        return items
    positions = np.linspace(0, len(items) - 1, samples)
    indices = sorted({int(round(position)) for position in positions})
    return [items[index] for index in indices]


def _sample_frame_indices(length: int, *, max_frames: int, stride: int) -> list[int]:
    if length <= 0:
        return []
    indices = list(range(0, length, max(1, stride)))
    if indices[-1] != length - 1:
        indices.append(length - 1)
    if max_frames > 0 and len(indices) > max_frames:
        positions = np.linspace(0, len(indices) - 1, max_frames)
        indices = [indices[int(round(position))] for position in positions]
    return indices


def _compute_bounds(archives: Iterable[ArchiveInfo]) -> tuple[np.ndarray, np.ndarray]:
    points = []
    for archive in archives:
        with np.load(archive.path, allow_pickle=True) as data:
            observations = np.asarray(data["observations"], dtype=np.float64)
            if observations.size:
                points.append(observations[:, 0:3])
            if "infos" in data:
                targets = _targets_from_infos(list(data["infos"]))
                if targets.size:
                    points.append(targets)
    if not points:
        return np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    stacked = np.concatenate(points, axis=0)
    lower = np.nanmin(stacked, axis=0)
    upper = np.nanmax(stacked, axis=0)
    center = (lower + upper) / 2.0
    span = np.max(upper - lower)
    half = max(0.75, float(span) * 0.58)
    return center - half, center + half


def _targets_from_infos(infos: list[Any]) -> np.ndarray:
    targets = []
    for info in infos:
        if isinstance(info, np.ndarray) and info.shape == ():
            info = info.item()
        if not isinstance(info, dict) or "target_position" not in info:
            continue
        target = np.asarray(info["target_position"], dtype=np.float64)
        if target.shape == (3,):
            targets.append(target)
    if not targets:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(targets)


def _info_at(infos: list[Any], frame_index: int) -> dict[str, Any]:
    if frame_index >= len(infos):
        return {}
    info = infos[frame_index]
    if isinstance(info, np.ndarray) and info.shape == ():
        info = info.item()
    return dict(info) if isinstance(info, dict) else {}


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _round_list(values: np.ndarray, digits: int = 6) -> list[float]:
    return [round(float(value), digits) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def _draw_frame(
    *,
    ax: Axes,
    archive: ArchiveInfo,
    archive_index: int,
    archive_count: int,
    observations: np.ndarray,
    physical_actions: np.ndarray | None,
    rewards: np.ndarray,
    infos: list[Any],
    frame_index: int,
    bounds: tuple[np.ndarray, np.ndarray],
    config: RenderConfig,
) -> None:
    ax.clear()
    lower, upper = bounds
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=config.elev, azim=config.azim)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_zlabel("z / m")
    ax.grid(True, alpha=0.25)

    positions = observations[:, 0:3]
    attitudes = observations[:, 6:10]
    current = positions[frame_index]
    target = _target_at(infos, frame_index)

    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], color="#9aa3ad", alpha=0.22, linewidth=1.0)
    _draw_recent_trail(ax, positions, frame_index, config.trail)
    ax.scatter([current[0]], [current[1]], [current[2]], color="#ff7a2f", s=48, depthshade=True)
    if target is not None:
        ax.scatter([target[0]], [target[1]], [target[2]], color="#1c9f7a", s=70, marker="*", depthshade=False)
        ax.plot(
            [current[0], target[0]],
            [current[1], target[1]],
            [current[2], target[2]],
            color="#1c9f7a",
            alpha=0.45,
            linewidth=1.0,
            linestyle="--",
        )

    _draw_body_axes(ax, current, attitudes[frame_index], bounds)
    _draw_thrust(ax, current, attitudes[frame_index], physical_actions, frame_index, bounds)
    _draw_ground_shadow(ax, current, lower)

    reward_sum = float(np.sum(rewards[: frame_index + 1])) if rewards.size else 0.0
    error_text = _error_text(infos, frame_index)
    title = (
        f"Training timelapse {archive_index}/{archive_count} | "
        f"step {archive.timesteps:,} | seed {archive.seed} | "
        f"rollout frame {frame_index + 1}/{len(observations)}"
    )
    ax.set_title(title, fontsize=12, pad=16)
    text = f"return so far: {reward_sum:.2f}\ncheckpoint return: {archive.reward_sum:.2f}"
    if error_text:
        text += f"\n{error_text}"
    ax.text2D(
        1.02,
        0.92,
        text,
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        family="monospace",
    )


def _draw_recent_trail(ax: Axes, positions: np.ndarray, frame_index: int, trail: int) -> None:
    plt, _, Line3DCollection = _load_render_dependencies()
    start = max(0, frame_index - max(1, trail))
    segment_points = positions[start : frame_index + 1]
    if len(segment_points) < 2:
        return
    segments = np.stack([segment_points[:-1], segment_points[1:]], axis=1)
    colors = plt.cm.viridis(np.linspace(0.25, 1.0, len(segments)))
    collection = Line3DCollection(segments, colors=colors, linewidths=2.6)
    ax.add_collection3d(collection)


def _draw_body_axes(ax: Axes, position: np.ndarray, quaternion: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> None:
    rotation = _quat_to_matrix(quaternion)
    scale = max(0.12, float(np.max(bounds[1] - bounds[0])) * 0.07)
    colors = ("#d62728", "#2ca02c", "#1f77b4")
    for axis, color in enumerate(colors):
        vector = rotation[:, axis] * scale
        ax.quiver(
            position[0],
            position[1],
            position[2],
            vector[0],
            vector[1],
            vector[2],
            color=color,
            linewidth=1.8,
            arrow_length_ratio=0.25,
        )


def _draw_thrust(
    ax: Axes,
    position: np.ndarray,
    quaternion: np.ndarray,
    physical_actions: np.ndarray | None,
    frame_index: int,
    bounds: tuple[np.ndarray, np.ndarray],
) -> None:
    if physical_actions is None or len(physical_actions) <= frame_index or physical_actions.shape[1] < 3:
        return
    thrust, alpha, beta = physical_actions[frame_index, 0:3]
    direction_body = np.array([math.sin(beta), -math.sin(alpha), math.cos(alpha) * math.cos(beta)])
    norm = np.linalg.norm(direction_body)
    if norm <= 1e-8:
        return
    direction_body /= norm
    direction_world = _quat_to_matrix(quaternion) @ direction_body
    scale = max(0.12, float(np.max(bounds[1] - bounds[0])) * min(0.18, max(0.05, thrust / 130.0)))
    vector = direction_world * scale
    ax.quiver(
        position[0],
        position[1],
        position[2],
        vector[0],
        vector[1],
        vector[2],
        color="#4f8cff",
        linewidth=2.4,
        arrow_length_ratio=0.22,
    )


def _draw_ground_shadow(ax: Axes, position: np.ndarray, lower: np.ndarray) -> None:
    ax.scatter([position[0]], [position[1]], [lower[2]], color="black", alpha=0.16, s=34, depthshade=False)
    ax.plot([position[0], position[0]], [position[1], position[1]], [lower[2], position[2]], color="black", alpha=0.12)


def _target_at(infos: list[Any], frame_index: int) -> np.ndarray | None:
    if frame_index >= len(infos):
        return None
    info = infos[frame_index]
    if isinstance(info, np.ndarray) and info.shape == ():
        info = info.item()
    if not isinstance(info, dict):
        return None
    target = info.get("target_position")
    if target is None:
        return None
    target = np.asarray(target, dtype=np.float64)
    return target if target.shape == (3,) else None


def _error_text(infos: list[Any], frame_index: int) -> str:
    if frame_index >= len(infos):
        return ""
    info = infos[frame_index]
    if isinstance(info, np.ndarray) and info.shape == ():
        info = info.item()
    if not isinstance(info, dict):
        return ""
    parts = []
    for label, key in (("pos", "position_error"), ("vel", "velocity_error"), ("att", "attitude_error")):
        value = info.get(key)
        if value is not None and np.isfinite(value):
            parts.append(f"{label}: {float(value):.3f}")
    success = info.get("success")
    if success is not None:
        parts.append(f"success: {bool(success)}")
    return "\n".join(parts)


def _quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm <= 0.0:
        return np.eye(3)
    qw, qx, qy, qz = q / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _load_render_dependencies() -> tuple[Any, Any, Any]:
    global _RENDER_DEPS
    if _RENDER_DEPS is not None:
        return _RENDER_DEPS
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        import imageio.v2 as imageio
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Rendering requires matplotlib and imageio. Install project dependencies with "
            "`pip install -r requirements.txt` in the active environment."
        ) from exc
    _RENDER_DEPS = (plt, imageio, Line3DCollection)
    return _RENDER_DEPS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    summary = subparsers.add_parser("summary", help="Summarize a timelapse .npz file or directory.")
    summary.add_argument("path", help="A timelapse .npz file, timelapse directory, or run directory.")
    summary.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    render = subparsers.add_parser("render", help="Render sparsely sampled rollout archives as a GIF/MP4.")
    render.add_argument("path", help="A timelapse directory or run directory.")
    render.add_argument("-o", "--output", default=None, help="Output path, e.g. timelapse.gif or timelapse.mp4.")
    render.add_argument("--samples", type=int, default=12, help="Number of training checkpoints to sample.")
    render.add_argument("--seed", type=int, default=None, help="Only render archives from this rollout seed.")
    render.add_argument("--max-frames-per-rollout", type=int, default=48, help="Maximum rendered frames per sampled rollout.")
    render.add_argument("--stride", type=int, default=8, help="Environment-frame stride before max-frame downsampling.")
    render.add_argument("--fps", type=int, default=18, help="Output frames per second.")
    render.add_argument("--dpi", type=int, default=120, help="Matplotlib render DPI.")
    render.add_argument("--width", type=float, default=9.5, help="Figure width in inches.")
    render.add_argument("--height", type=float, default=6.2, help="Figure height in inches.")
    render.add_argument("--trail", type=int, default=120, help="Number of recent rollout frames shown as a bright trail.")
    render.add_argument("--elev", type=float, default=24.0, help="3D camera elevation.")
    render.add_argument("--azim", type=float, default=-58.0, help="3D camera azimuth.")

    render_webui = subparsers.add_parser(
        "render-webui",
        help="Export a WebUI/Three.js timelapse page using the physical rocket model.",
    )
    render_webui.add_argument("path", help="A timelapse directory or run directory.")
    render_webui.add_argument("-o", "--output", default=None, help="Output HTML path.")
    render_webui.add_argument("--samples", type=int, default=12, help="Number of training checkpoints to sample.")
    render_webui.add_argument("--seed", type=int, default=None, help="Only render archives from this rollout seed.")
    render_webui.add_argument("--max-frames-per-rollout", type=int, default=90, help="Maximum browser frames per sampled rollout.")
    render_webui.add_argument("--stride", type=int, default=4, help="Environment-frame stride before max-frame downsampling.")
    render_webui.add_argument("--fps", type=int, default=30, help="Browser playback frames per second.")
    render_webui.add_argument("--trail", type=int, default=180, help="Number of recent sampled frames shown as a bright trail.")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command is None:
        args.command = "summary"

    path = Path(args.path)
    if args.command == "summary":
        summaries = summarize_directory(path)
        if args.json:
            print(json.dumps(summaries, ensure_ascii=False, indent=2))
            return
        for item in summaries:
            print(
                f"{item['path']}: frames={item['frames']} "
                f"timesteps={item['timesteps']} seed={item['seed']} "
                f"reward_sum={item['reward_sum']:.3f}"
            )
        return

    if args.command == "render":
        output = Path(args.output) if args.output else _default_output(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        selected = render_timelapse(
            path,
            RenderConfig(
                output=output,
                samples=args.samples,
                seed=args.seed,
                max_frames_per_rollout=args.max_frames_per_rollout,
                stride=args.stride,
                fps=args.fps,
                dpi=args.dpi,
                width=args.width,
                height=args.height,
                trail=args.trail,
                elev=args.elev,
                azim=args.azim,
            ),
        )
        print(f"Rendered {len(selected)} sampled checkpoints to {output}")
        for archive in selected:
            print(
                f"  step={archive.timesteps:<10} seed={archive.seed:<3} "
                f"frames={archive.frames:<5} reward_sum={archive.reward_sum:.3f} "
                f"path={archive.path}"
            )
        return

    if args.command == "render-webui":
        output = Path(args.output) if args.output else _default_webui_output(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        selected = export_webui_timelapse(
            path,
            WebUIExportConfig(
                output=output,
                samples=args.samples,
                seed=args.seed,
                max_frames_per_rollout=args.max_frames_per_rollout,
                stride=args.stride,
                fps=args.fps,
                trail=args.trail,
            ),
        )
        print(f"Exported WebUI timelapse with {len(selected)} sampled checkpoints to {output}")
        for archive in selected:
            print(
                f"  step={archive.timesteps:<10} seed={archive.seed:<3} "
                f"frames={archive.frames:<5} reward_sum={archive.reward_sum:.3f} "
                f"path={archive.path}"
            )
        return

    parser.error(f"Unknown command: {args.command}")


def _default_output(path: Path) -> Path:
    run_dir = path if path.is_dir() and path.name != "timelapse" else path.parent
    return run_dir / "timelapse_animation.gif"


def _default_webui_output(path: Path) -> Path:
    run_dir = path if path.is_dir() and path.name != "timelapse" else path.parent
    return run_dir / "timelapse_webui.html"


if __name__ == "__main__":
    main()
