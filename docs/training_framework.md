# 强化学习训练框架

训练框架位于 `train/`，负责把公共仿真组件、任务配置、算法参数和实验产物组织成一次可复现的训练运行。每次启动训练都会创建独立的 `runs/<timestamp>_<experiment_name>/` 目录，后续报告、绘图、模型对比和延时摄影渲染都应从该目录读取数据。

## 入口

```bash
.venv/bin/python -m train.train_ppo --config configs/ppo_baseline.yaml
.venv/bin/python -m train.train_sac --config configs/sac_baseline.yaml
```

脚本文件也可以直接运行：

```bash
.venv/bin/python train/train_ppo.py --config configs/ppo_baseline.yaml
```

快速检查训练链路可使用：

```bash
.venv/bin/python -m train.train_ppo --config configs/ppo_smoke.yaml
```

## 配置边界

- `configs/env_hover_3d.yaml`: 仿真、动力学、任务、奖励、终止和成功条件。
- `configs/env_hover_3d_disturbed.yaml`: 原点悬停任务，带小幅随机外力和外力矩扰动。
- `configs/ppo_baseline.yaml`: PPO 模型参数和训练参数。
- `configs/ppo_hover_disturbed.yaml`: 带扰动原点悬停任务的 PPO 训练参数。
- `configs/env_hover_3d_target_relative.yaml`: 目标点追踪任务，观测前 3 维为当前位置相对目标位置。
- `configs/ppo_target_tracking_from_hover.yaml`: 从悬停 checkpoint 继续训练目标点追踪策略的 PPO 配置模板。
- `configs/sac_baseline.yaml`: SAC 模型参数和训练参数。
- `env.normalize_action`: 训练策略看到 `[-1, 1]^3` 动作，环境 wrapper 映射到物理动作 `[thrust, alpha, beta]`。
- `env.normalize_observation`: 使用 Stable-Baselines3 `VecNormalize` 归一化观测；评估和 timelapse 采样前会同步训练环境的归一化统计。
- `env.use_gpu_sampling`: 使用 `sim.torch_backend.TensorFlightSimulationEnv`，reset 采样、动力学更新、扰动和 reward/termination 计算走 Torch 张量；有 CUDA 时使用 `cuda:0`。
- `env.use_gpu_vecenv`: 使用 `sim.torch_vec_env.BatchedTensorFlightVecEnv`，把所有 env 的状态一次性堆成批量张量在 GPU 上推进；这是 GPU 训练下更合适的路径。

## 运行目录

一次训练会生成如下结构：

```text
runs/<timestamp>_<experiment_name>/
  configs/
    train.yaml
    env.yaml
  checkpoints/
    step_<timesteps>.zip
    final.zip
  logs/
    events.jsonl
    metrics.jsonl
    metrics.csv
    tensorboard/
  eval/
  rollouts/
  timelapse/
    step_<timesteps>_seed_<seed>.npz
    final_seed_<seed>.npz
  models/
    final_model.zip
    vecnormalize.pkl
  metadata.json
  manifest.json
  resolved_config.json
  complete.json
```

## 日志和元数据

- `metadata.json`: 创建时间、命令行、Python/平台信息、随机种子、git 信息和关键包版本。
- `manifest.json`: 记录本次运行的配置、输出目录和算法/训练/环境设置。
- `resolved_config.json`: 训练入口实际读取到的配置。
- `logs/events.jsonl`: 训练开始、检查点保存等过程事件。
- `logs/metrics.jsonl`: 每次评估的完整指标，包含每个评估 episode 的最终误差。
- `logs/metrics.csv`: 便于快速画图的扁平化指标表。
- `logs/tensorboard/`: Stable-Baselines3 TensorBoard 日志。

## Timelapse 数据

训练过程中会按 `train.eval_freq` 评估，并为 `train.timelapse_seeds` 中的每个 seed 保存一段 deterministic rollout。`.npz` 文件包含：

- `observations`: 原始 13 维观测，姿态为四元数。
- `actions`: 策略输出动作；启用 `normalize_action` 时为 `[-1, 1]^3`。
- `physical_actions`: 仿真实际使用的 `[thrust, alpha, beta]`。
- `rewards`: 每步奖励。
- `infos`: 每步诊断信息，包括位置误差、速度误差、姿态误差、角速度误差和成功状态。
- `timesteps`: 保存该 rollout 时的训练步数。
- `seed`: rollout 使用的随机种子。

可以用下面命令检查一个 timelapse 目录：

```bash
.venv/bin/python -m eval.timelapse runs/<run>/timelapse
```

后续视频渲染应以 `observations` 驱动火箭位姿，以 `physical_actions` 驱动喷嘴偏转和推力可视化。相同任务、相同 seed、不同训练步数的文件可以按 `timesteps` 排序，拼接成“同一任务下模型快速进步”的延时摄影素材。

## 从 Checkpoint 继续训练

训练配置可以包含 `resume` 段，从已有 Stable-Baselines3 checkpoint 初始化模型：

```yaml
resume:
  checkpoint: runs/<hover_run>/models/final_model.zip
  vecnormalize: runs/<hover_run>/models/vecnormalize.pkl
```

如果使用了观测归一化，建议同时提供 `vecnormalize`，这样继续训练时会继承旧模型训练期间的观测统计，并在新任务上继续更新。

目标追踪配置 `configs/ppo_target_tracking_from_hover.yaml` 使用 `target_relative` 观测模式，保持观测维度仍为 13：

```text
[p - p_target, v - v_target, q, omega - omega_target]
```

当目标是原点时，这个观测和原点悬停模型看到的观测一致，因此可以直接从 hover checkpoint 继续训练，不需要改网络输入层。
