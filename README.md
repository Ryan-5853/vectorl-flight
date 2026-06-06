# vectorl-flight

`vectorl-flight` 是面向三维矢量推力飞行器控制研究的仿真、训练和可视化工程。工程从二维 `rl_vector_flight` 实验代码演进而来，现在重点支持三维刚体动力学、目标追踪、微分观测器、强化学习、监督模仿学习和 WebUI 交互评估。

## 目标

这个工程的定位是把二维矢量飞行器实验扩展到三维版本，并形成一套便于对比控制器、观测器和学习架构的实验平台：

- 自定义 Gymnasium 环境
- Stable-Baselines3 训练入口
- 监督模仿学习训练入口
- 配置文件驱动实验
- 微分观测器和观测器混合训练
- 评估、回放、曲线和视频产物目录
- 经典控制基线的预留位置

## 当前状态

现在包含下面这些内容：

- 3D 工程目录骨架
- 独立的 Python 虚拟环境
- 依赖清单
- PPO / SAC 强化学习训练入口
- MLP / GRU 监督模仿学习入口
- 3D 环境配置文件
- 3D 悬停任务的接口和任务定义
- 独立的 `sim` 公共仿真组件
- 独立的 `controllers` 控制器路由层
- 可交互 3D WebUI
- 独立 run 存档、详细日志、评估指标、数据集和 timelapse rollout 记录

更完整的控制器库、评估图表和视频渲染脚本仍留到后续阶段继续扩展。

## 目录结构

- `sim/`: 独立公共仿真组件，包含状态、配置、任务接口、动力学接口和 Gymnasium 适配层
- `controllers/`: 控制器抽象、控制器路由、PID 示例控制器
- `webui/`: 本地可交互 3D 可视化界面和后端 API
- `envs/`: 旧导入路径的兼容层和 wrappers 预留位置
- `configs/`: 3D 环境和训练配置
- `train/`: PPO / SAC 训练入口
- `eval/`: 评估、回放、曲线绘制、视频导出
- `baselines/`: 经典控制器基线
- `docs/`: 接口文档和设计说明
- `logs/tensorboard/`: TensorBoard 日志
- `checkpoints/`: 模型和中间检查点
- `videos/`: 回放视频
- `figures/`: 绘图结果
- `report/`: 实验记录或报告
- `runs/`: 每次强化学习训练的独立存档目录

## 独立环境

推荐单独使用这个工程自己的虚拟环境：

```bash
cd vectorl-flight
source .venv/bin/activate
python -V
```

默认依赖使用 CPU 版 PyTorch，避免 pip 拉到需要更新 NVIDIA driver 的 CUDA 13.0 wheel：

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

当前机器的 NVIDIA driver 暴露的是 CUDA driver 12.2，不能运行 `torch 2.12.0+cu130` 这类 CUDA 13.0 构建。如果后续要启用 GPU，可以尝试 CUDA 12.1 依赖文件：

```bash
pip install --upgrade pip
pip install -r requirements-cuda121.txt
```

如果 CUDA 12.1 wheel 在 Python 3.13 下不可用，建议重建 Python 3.12 虚拟环境后再安装 `requirements-cuda121.txt`。

可编辑安装用于本地开发。先通过 `requirements.txt` 安装依赖，再用 `--no-deps` 安装本地包，避免 pip 在 editable install 阶段重新解析 PyTorch wheel：

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

## 公共仿真组件

仿真环境已经从具体任务和学习参数中剥离出来，公共接口位于 `sim/`。训练脚本、评估脚本、经典控制器和后续新任务都应通过同一个组件调用仿真。

核心边界如下：

- `sim.state.RigidBodyState`: 统一的 13 维刚体状态，姿态使用单位四元数。
- `sim.config.SimulationConfig`: 只保存仿真层参数，例如 `dt`、`max_steps`、质量、惯量、重力和执行机构边界。
- `sim.interfaces.DynamicsModel`: 动力学传播接口，只负责 `state + action -> next_state`。
- `sim.interfaces.TaskSpec`: 任务接口，只负责 reset、reward、success、termination 和诊断信息。
- `sim.env.FlightSimulationEnv`: Gymnasium 适配层，由 `SimulationConfig`、`TaskSpec` 和 `DynamicsModel` 组装而成。
- `sim.torch_backend.TensorFlightSimulationEnv`: 可选的 Torch/Tensor 适配层，reset 采样、动力学更新、扰动和奖励计算都在 `torch` 张量上执行；有 CUDA 时默认使用 `cuda:0`。
- `sim.dynamics.RigidBody3DDynamics`: 默认三维刚体动力学实现。
- `sim.factory.build_simulation_env`: 从 YAML 配置组装环境。
- `sim.torch_vec_env.BatchedTensorFlightVecEnv`: 批量 GPU VecEnv，适合训练时把多个环境状态一次性留在 GPU 上推进。

学习参数仍放在 `configs/ppo_baseline.yaml`、`configs/sac_baseline.yaml` 这类算法配置中，不进入 `sim`。任务定义放在环境配置中，例如 `configs/env_hover_3d.yaml`。详细接口文档见 [docs/simulation_component.md](docs/simulation_component.md)。

示例：

```python
from sim import build_simulation_env

env = build_simulation_env("configs/env_hover_3d.yaml", dynamics=my_dynamics)
obs, info = env.reset(seed=42)
```

如果不传入 `dynamics`，组件会使用默认的 `RigidBody3DDynamics`。
如果要使用 Torch/GPU 采样路径，调用时传入 `use_gpu_sampling=True`：

```python
env = build_simulation_env("configs/env_hover_3d.yaml", use_gpu_sampling=True)
```

训练配置中也可以在 `env` 段加入 `use_gpu_sampling: true`。
如果要跑真正的批量 GPU VecEnv，则加入 `use_gpu_vecenv: true`，并保留 `vector_env: dummy`。

## 控制器路由层

控制器路由层位于 `controllers/`，用于把仿真环境和控制算法解耦。仿真环境通过 `env.control_interface()` 向控制器暴露：

- `observation_space` / `action_space`
- 观测字段名称、切片、单位和说明
- 动作字段名称、切片、单位和说明
- `dt`、`max_steps` 和仿真配置

控制器统一实现 `reset(context)` 和 `compute_action(observation, context)`。控制器内部可以是 PID、LQR、神经网络策略或普通 Python callable。路由器负责 reset、动作裁剪、step 和 rollout 记录，后续可直接给可视化、评估或日志模块调用。

示例：

```python
from controllers import ControllerRouter, HoverPIDController
from sim import build_simulation_env

env = build_simulation_env("configs/env_hover_3d.yaml")
router = ControllerRouter(env, HoverPIDController())

obs, info = router.reset(seed=42)
step = router.step()
steps = router.rollout(seed=42)
```

详细接口文档见 [docs/controller_router.md](docs/controller_router.md)。

## 可交互 WebUI

本地 WebUI 用 Python 标准库提供后端 API，用 Three.js 渲染三维空间。界面支持自由旋转、平移和缩放视角，用简单几何体显示火箭姿态、喷嘴偏转和推力输出；目标点可以在地面平面上拖动，前端选择的控制器会随仿真 step 请求传给后端并自动切换。

启动：

```bash
.venv/bin/python -m webui.server --host 127.0.0.1 --port 8765
```

打开：

```text
http://127.0.0.1:8765
```

当前提供 `PID`、`PID Soft`、`PID Aggressive` 三个控制器预设。Stable-Baselines3 训练得到的 PPO / SAC checkpoint 也可以注册为前端可选控制器。详细说明见 [docs/webui.md](docs/webui.md)。

## 强化学习训练框架

训练入口位于 `train/`，当前支持 Stable-Baselines3 的 PPO 和 SAC。每一次训练都会单独创建 `runs/<timestamp>_<experiment_name>/`，并冻结本次训练配置、环境/奖励/任务配置、模型参数、训练参数、元数据、检查点、评估指标和 timelapse rollout 数据。

启动 PPO：

```bash
.venv/bin/python -m train.train_ppo --config configs/ppo_baseline.yaml
```

启动 SAC：

```bash
.venv/bin/python -m train.train_sac --config configs/sac_baseline.yaml
```

快速验证训练链路：

```bash
.venv/bin/python -m train.train_ppo --config configs/ppo_smoke.yaml
```

每个 run 的主要产物：

- `configs/train.yaml`: 本次训练配置快照，包含算法和训练参数。
- `configs/env.yaml`: 本次环境配置快照，包含任务、奖励、动力学和终止条件。
- `metadata.json`: 创建时间、命令行、Python/平台、随机种子、git 信息和关键包版本。
- `manifest.json`: run 目录结构和配置索引。
- `logs/events.jsonl`: 训练开始、检查点等过程事件。
- `logs/metrics.jsonl` / `logs/metrics.csv`: 每次评估的奖励、长度、成功率和最终误差。
- `logs/tensorboard/`: TensorBoard 日志。
- `checkpoints/`: 周期性模型检查点。
- `models/final_model.zip`: 最终模型。
- `models/vecnormalize.pkl`: 启用观测归一化时保存的归一化统计。
- `timelapse/*.npz`: 同一任务 seed 下不同训练阶段的 deterministic rollout。

timelapse 文件包含原始 13 维观测、策略动作、真实物理动作 `[thrust, alpha, beta]`、奖励、诊断信息、训练步数和 seed。可以按训练步数稀疏抽样，把同一 seed 的 rollout 重新渲染成“同一个任务下模型快速进步”的延时摄影动画。

检查 timelapse 数据：

```bash
.venv/bin/python -m eval.timelapse summary runs/<run>/timelapse
```

也可以直接传 run 目录，脚本会自动读取其中的 `timelapse/`：

```bash
.venv/bin/python -m eval.timelapse summary runs/<run> --json
```

推荐使用 WebUI/Three.js 物理模型渲染训练延时摄影。这个模式读取训练时保存的 `.npz` rollout 元数据，但画面使用 WebUI 同款火箭几何体、喷嘴、火焰、目标点、轨迹、推力和相机交互：

```bash
.venv/bin/python -m eval.timelapse render-webui \
  runs/<run> \
  --samples 12 \
  --seed 0 \
  --max-frames-per-rollout 90 \
  --stride 4 \
  --fps 30 \
  -o runs/<run>/timelapse_webui.html
```

命令会同时生成 `timelapse_webui_assets/`，里面包含 Three.js vendor 文件和播放器脚本。打开输出的 HTML 后会自动播放动画。页面中的“录制 WebM”按钮可以把 Three.js canvas 录成浏览器下载的 `training_timelapse.webm`。

如果只需要离线生成一个轻量示意 GIF，也可以使用 Matplotlib 渲染路径。这个模式主要用于快速报告，不使用 WebUI 火箭模型：

```bash
.venv/bin/python -m eval.timelapse render \
  runs/<run> \
  --samples 12 \
  --seed 0 \
  --max-frames-per-rollout 48 \
  --stride 8 \
  --fps 18 \
  -o runs/<run>/timelapse_animation.gif
```

Matplotlib 模式渲染 MP4 时只需要把输出路径改成 `.mp4`：

```bash
.venv/bin/python -m eval.timelapse render \
  runs/<run> \
  --samples 16 \
  --seed 0 \
  -o videos/training_timelapse.mp4
```

常用参数：

- `--samples`: 从不同训练步数中抽样多少个 checkpoint。
- `--seed`: 只渲染指定 rollout seed；不指定时，每个训练步数默认选 seed 最小的一条 rollout。
- `--max-frames-per-rollout`: 每个 checkpoint 的 rollout 最多渲染多少帧。
- `--stride`: 在单条 rollout 内按环境帧间隔抽样，数值越大动画越短。
- `--fps`: 输出动画帧率。
- `--trail`: 画面中高亮保留的近期轨迹长度。

WebUI 模式画面会显示火箭物理外观、喷嘴偏转、火焰缩放、3D 轨迹、当前机体位置、目标点、目标连线、推力方向、近期轨迹、累计 reward、checkpoint return 和位置/速度/姿态误差。Matplotlib 模式依赖 `matplotlib` 和 `imageio`；推荐使用项目 `.venv` 运行，依赖已列在 `requirements.txt` 中。

详细说明见 [docs/training_framework.md](docs/training_framework.md)。

## 将训练模型用于 WebUI 控制

训练完成后，Stable-Baselines3 的 `.zip` 模型可以注册成 WebUI 控制器。注册过程不会改写模型权重，而是把 checkpoint 路径、算法类型、观测归一化文件和动作归一化设置写入 `webui/controller_registry.json`。WebUI 启动时读取这个 registry，并把模型显示到控制器下拉框中。

注册最终模型：

```bash
.venv/bin/python -m tools.checkpoint_to_controller \
  runs/<run>/models/final_model.zip \
  --label "PPO Hover" \
  --device cpu
```

注册某个中间 checkpoint：

```bash
.venv/bin/python -m tools.checkpoint_to_controller \
  runs/<run>/checkpoints/step_500000.zip \
  --label "PPO 500k" \
  --device cpu
```

如果训练 run 目录中存在 `models/vecnormalize.pkl`，脚本会自动记录它，WebUI 推理时会对观测使用训练期间相同的归一化统计。如果训练配置中使用了：

```yaml
env:
  normalize_action: true
```

注册后的控制器会把神经网络输出的 `[-1, 1]^3` 动作映射回真实物理动作：

```text
[thrust, alpha, beta]
```

注册后重启 WebUI：

```bash
.venv/bin/python -m webui.server --host 127.0.0.1 --port 8765
```

然后在浏览器中打开：

```text
http://127.0.0.1:8765
```

如果 8765 被占用，可以换端口：

```bash
.venv/bin/python -m webui.server --host 127.0.0.1 --port 8766
```

查看当前 WebUI 可用控制器：

```bash
curl http://127.0.0.1:8765/api/controllers
```

当前悬停任务的观测只有 13 维刚体状态，不包含前端拖动的目标点位置。因此，用“原点悬停”任务训练出来的模型会继续尝试回到原点悬停；如果要让神经网络跟随 WebUI 中拖动的目标点，需要定义包含目标位置或相对目标位置的新观测，并用随机目标重新训练。

## 监督模仿学习

除了 PPO/SAC 强化学习入口，工程里也提供一套离线监督学习流程，用已有 SB3 MLP 控制器在仿真环境中批量生成 `(observation, action)` 数据集，再训练 MLP 或 GRU/RNN 模仿模型。

生成普通目标追踪数据集：

```bash
.venv/bin/python -m train.generate_imitation_dataset \
  --config configs/imitation_dataset_target_recovery.yaml
```

生成带微分观测器配置的数据集：

```bash
.venv/bin/python -m train.generate_imitation_dataset \
  --config configs/imitation_dataset_target_recovery_differentiated.yaml
```

输出默认写入：

```text
datasets/target_recovery_teacher_ppo.npz
datasets/target_recovery_differentiated_teacher_ppo.npz
```

数据集中包含：

```text
observations: [N, 13]
actions: [N, 3]
rewards: [N]
episode_ids: [N]
timesteps: [N]
terminals: [N]
metadata: JSON string
```

训练 MLP 模仿模型：

```bash
.venv/bin/python -m train.train_imitation \
  --config configs/imitation_train_mlp.yaml
```

训练 GRU/RNN 模仿模型：

```bash
.venv/bin/python -m train.train_imitation \
  --config configs/imitation_train_rnn.yaml
```

训练输出为 PyTorch checkpoint：

```text
runs/imitation_mlp_target_recovery/best_model.pt
runs/imitation_mlp_target_recovery/final_model.pt
runs/imitation_rnn_target_recovery/best_model.pt
runs/imitation_rnn_target_recovery/final_model.pt
```

这些 checkpoint 保存模型权重、输入归一化统计、动作归一化统计和训练元数据。代码中提供了 `controllers.ImitationCheckpointController`，可以把 `.pt` 模仿模型作为普通控制器加载；后续如果需要接入 WebUI registry，可以按 `tools/checkpoint_to_controller.py` 的方式再加一个 `.pt` 注册脚本。

### 微分观测器 Student 实验

针对“微分观测器下的模型表现”，推荐把实验拆成两层：

```text
teacher 数据层:
  使用效果最好的即时观测 MLP/PPO teacher 跑仿真，保存即时观测和 teacher 动作。

student 训练层:
  读取同一份 teacher 数据集，按固定 filter_alpha 离线合成微分观测。
  Student 输入微分观测，同时学习 teacher 动作和真实即时观测。
```

这样探索不同 `filter_alpha` 时不需要重新生成 teacher 数据集，只需要复制 student 配置并修改：

```yaml
observer:
  filter_alpha: 0.08
```

第一层：生成 teacher 数据集：

```bash
.venv/bin/python -m train.generate_imitation_dataset \
  --config configs/imitation_dataset_target_recovery.yaml
```

第二层：固定 `alpha=0.08` 训练 MLP student：

```bash
.venv/bin/python -m train.train_differentiated_student \
  --config configs/differentiated_student_mlp_alpha008.yaml
```

第二层：固定 `alpha=0.08` 训练 RNN student：

```bash
.venv/bin/python -m train.train_differentiated_student \
  --config configs/differentiated_student_rnn_alpha008.yaml
```

Student 训练目标是多任务损失：

```text
loss = action_loss_weight * MSE(predicted_action, teacher_action)
     + observation_loss_weight * MSE(predicted_true_observation, true_observation)
```

其中：

```text
student input: 微分观测器输出 observation_diff
action target: teacher 控制输出 action_teacher
observation target: 即时/真实观测 observation_true
```

数据集中额外保存 `observer_reset_flags`，用于在 episode 开始和目标 retarget 后重置离线微分器，避免目标点跳变被误分成速度尖峰。

## 3D 悬停任务定义

本工程的首个三维任务定义为 `vector_hover_3d / spatial_hover`。目标是在世界系原点附近完成稳定悬停，并让位置、速度、姿态和角速度收敛到零。

### 坐标系

- 世界系 `W`: 右手系，`x` 和 `y` 为水平轴，`z` 为竖直轴；重力方向为 `-z`。
- 机体系 `B`: 右手系，原点位于飞行器质心；未偏转时推力沿机体系 `+z_B` 方向作用。
- 姿态参数化：全部使用单位四元数 `q = [qw, qx, qy, qz]`，表示机体系 `B` 到世界系 `W` 的旋转。实现动力学时应由四元数生成旋转矩阵 `R_BW`，并在积分后重新归一化四元数。

### 状态表示

环境观测使用 13 维连续状态：

```text
obs = [
  px, py, pz,
  vx, vy, vz,
  qw, qx, qy, qz,
  wx, wy, wz,
]
```

- `p = [px, py, pz]`: 世界系位置，单位 m。
- `v = [vx, vy, vz]`: 世界系速度，单位 m/s。
- `q = [qw, qx, qy, qz]`: 单位四元数，表示机体系到世界系的姿态旋转。
- `omega = [wx, wy, wz]`: 机体系角速度，单位 rad/s。

目标状态为：

```text
p_target = [0, 0, 0]
v_target = [0, 0, 0]
q_target = [1, 0, 0, 0]
omega_target = [0, 0, 0]
```

悬停任务的奖励、成功条件和失败姿态阈值只使用不含偏航的倾斜误差，即当前机体系 `+z_B` 推力轴与目标机体系 `+z_B` 推力轴在世界系中的夹角。四元数状态仍保留完整姿态，动力学也继续积分偏航。

### 动作表示

动作使用 3 维连续控制量：

```text
action = [thrust, alpha, beta]
```

- `thrust`: 总推力，单位 N，范围由配置给出，默认 `[0.0, 30.0]`。
- `alpha`: 矢量推力单元绕机体系第一个偏转轴的角度，单位 rad。
- `beta`: 矢量推力单元绕机体系第二个偏转轴的角度，单位 rad。

两个偏转轴固定为机体系中互相正交、且都垂直于未偏转推力方向 `+z_B` 的轴。第一版实现可取绕 `x_B` 和 `y_B` 的小角度偏转。偏转角默认逐轴限制为 `[-0.35, 0.35]`。

第一版实现应保持动作空间为 `Box(low=[0, -limit, -limit], high=[thrust_max, limit, limit])`，其中 `limit = actuation.control_limit`。动力学实现中应由 `[alpha, beta]` 计算机体系推力方向，再乘以 `thrust` 得到机体系推力向量。

默认动力学使用 `vehicle.thrust_arm` 表示推力作用点相对质心的位置，当前配置为 `[0.0, 0.0, -0.25]`。姿态力矩按 `tau_B = thrust_arm x F_B` 计算。

### 重置分布

每个 episode 开始时从原点附近采样初始状态：

- 位置：`p_i ~ Uniform(-reset.position_limit, reset.position_limit)`，默认 `0.4 m`。
- 速度：第一版默认置零；如果后续配置 `reset.velocity_limit > 0`，可按同样方式均匀采样。
- 姿态：围绕单位四元数 `q = [1, 0, 0, 0]` 采样一个小角度扰动，扰动角上限默认 `reset.attitude_limit = 0.2 rad`。
- 角速度：第一版默认置零。

### 终止条件

episode 在下面任一条件满足时失败终止：

- `||p||_2 > termination.position_limit`，默认 `4.0 m`。
- `||v||_2 > termination.velocity_limit`，默认 `8.0 m/s`。
- 不含偏航的倾斜误差角 `tilt_angle(q_target, q) > termination.attitude_limit`，默认 `1.2 rad`。
- `||omega||_2 > termination.angular_rate_limit`，默认 `6.0 rad/s`。

episode 达到 `env.max_steps` 时截断，默认 `800` 步。按默认 `dt = 0.02 s` 计算，最长 episode 时长为 `16 s`。

### 成功条件

一个状态被视为成功悬停需要同时满足：

- `||p - p_target||_2 <= success.position_tolerance`，默认 `0.05 m`。
- `||v - v_target||_2 <= success.velocity_tolerance`，默认 `0.10 m/s`。
- 不含偏航的倾斜误差角 `tilt_angle(q_target, q) <= success.attitude_tolerance`，默认 `0.05 rad`。
- `||omega - omega_target||_2 <= success.angular_rate_tolerance`，默认 `0.15 rad/s`。

### 奖励结构

奖励以收敛、稳定和控制平滑为主，建议第一版实现为：

```text
r =
  reward.alive
  - wp * ||p - p_target||_2
  - wv * ||v - v_target||_2
  - wa * tilt_angle(q_target, q)
  - ww * ||omega - omega_target||_2
  - wu * ||[alpha, beta]||_2
  - wd * ||action_t - action_{t-1}||_2
```

其中：

- `reward.alive` 默认 `1.0`，鼓励 episode 保持可控。
- 成功状态可额外加 `reward.success_bonus`，默认 `5.0`。
- 失败终止时加 `reward.failure_penalty`，默认 `-5.0`。
- 第一版建议权重：`wp = 2.0`、`wv = 0.5`、`wa = 1.0`、`ww = 0.1`、`wu = 0.01`、`wd = 0.02`。后续可把这些权重写入 `configs/env_hover_3d.yaml`。

### 实现边界

当前 README 固定的是任务接口、动力学语义和评估语义。下一阶段实现代码时，应优先补齐：

- `train/env_factory.py`: 面向 Stable-Baselines3 的环境构造、向量化和 wrapper 组装。
- `train/train_ppo.py` / `train/train_sac.py`: Stable-Baselines3 训练入口。
