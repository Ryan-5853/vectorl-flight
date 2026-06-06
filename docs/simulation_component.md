# Simulation Component

`sim` is the reusable 3D flight simulation component. It is intentionally
separated from task definitions and reinforcement-learning parameters so the
same simulator can be called by PPO, SAC, evaluation scripts, controllers, or
future non-hover tasks.

## Package Boundary

- `sim.state`: shared 3D rigid-body state representation.
- `sim.config`: simulator-level configuration such as `dt`, `max_steps`,
  vehicle mass, inertia, gravity, actuator limits, and optional disturbance.
- `sim.interfaces`: `TaskSpec` and `DynamicsModel` contracts.
- `sim.env`: `FlightSimulationEnv`, the Gymnasium adapter assembled from a
  config, task, and dynamics model.
- `sim.tasks`: task-specific reset, reward, success, and termination logic.
- `sim.dynamics`: physical propagation models, including the default
  `RigidBody3DDynamics` implementation.
- `sim.factory`: YAML-based assembly helpers.

The `envs` package is now a compatibility layer for older imports. New code
should depend on `sim`.

## Core Interfaces

### State

All tasks use the same 13-dimensional rigid-body observation:

```text
[px, py, pz, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz]
```

Quaternion order is always `[qw, qx, qy, qz]`, and the quaternion represents the
body-to-world rotation.

### DynamicsModel

A dynamics model owns only physical propagation:

```python
def step(
    state: RigidBodyState,
    action: np.ndarray,
    config: SimulationConfig,
) -> RigidBodyState:
    ...
```

It should not compute reward, success, or algorithm-specific normalization.

### TaskSpec

A task owns only episode semantics:

```python
def reset_state(rng, options=None) -> RigidBodyState:
    ...

def evaluate(previous_state, action, state, step_count) -> StepResult:
    ...
```

This is where reward, termination, truncation, success flags, and diagnostic
metrics belong.

### FlightSimulationEnv

`FlightSimulationEnv` is a small Gymnasium adapter:

```python
env = FlightSimulationEnv(
    config=sim_config,
    task=task,
    dynamics=dynamics_model,
)
```

The environment does not know which RL algorithm is being used.

## YAML Assembly

For config-driven experiments:

```python
from sim import build_simulation_env

env = build_simulation_env("configs/env_hover_3d.yaml", dynamics=my_dynamics)
obs, info = env.reset(seed=42)
```

If `dynamics` is omitted, the factory uses `RigidBody3DDynamics`.
Pass `use_gpu_sampling=True` to use the Torch-backed path, which keeps reset
sampling, dynamics updates, disturbances, reward, and termination calculations
on tensors and chooses `cuda:0` when CUDA is available:

```python
env = build_simulation_env("configs/env_hover_3d.yaml", use_gpu_sampling=True)
```

Environment YAML files may include an optional `disturbance` block:

```yaml
disturbance:
  force_bias: [0.0, 0.0, 0.0]
  force_std: [0.08, 0.08, 0.04]
  torque_bias: [0.0, 0.0, 0.0]
  torque_std: [0.003, 0.003, 0.001]
```

`force_*` is a world-frame force in newtons. `torque_*` is a body-frame torque
in N*m. The Gym adapter samples these values once per step from the environment
RNG, applies them after nominal rigid-body propagation, and records the sampled
values in `info["disturbance_force_world"]` and
`info["disturbance_torque_body"]`.

## Adding A New Task

1. Add a task config dataclass or parser.
2. Implement `TaskSpec` with task-specific reset and evaluation logic.
3. Register it in `sim.factory.build_task`.
4. Point an environment YAML file at the new `env.task` name.

Learning parameters remain in files such as `configs/ppo_baseline.yaml` and
`configs/sac_baseline.yaml`; they should not be read by `sim`.

## Adding A New Dynamics Model

1. Implement the `DynamicsModel.step` signature.
2. Keep the model deterministic for a given state/action/config unless explicit
   disturbance modeling is added.
3. Normalize quaternions after integration.
4. Return `RigidBodyState`; do not return reward or termination flags.

## Current Hover Task

The existing hover task uses:

```text
action = [thrust, alpha, beta]
```

`alpha` and `beta` are vector-thrust deflection angles on two orthogonal body
axes. Task-level success, reward, reset, and failure limits are read from
`configs/env_hover_3d.yaml`.

Hover reward and attitude thresholds intentionally ignore yaw around the thrust
axis. They use the angle between the target and current body `+z_B` axes, while
the state and dynamics still carry the full quaternion.

The default rigid-body model computes:

```text
F_B = thrust * direction(alpha, beta)
F_W = R_BW(q) * F_B
a_W = F_W / mass + [0, 0, -gravity]
tau_B = thrust_arm x F_B
omega_dot = I^-1 * (tau_B - omega x (I * omega))
q_dot = 0.5 * q * [0, omega]
```

The integrator uses semi-implicit Euler for translation and angular velocity,
and renormalizes the quaternion after each step.
