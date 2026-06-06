# Controller Router

`controllers` is the routing layer between simulation environments and control
algorithms. A controller can be a PID implementation, an LQR policy, a neural
network, or any callable that maps observation to action.

## Environment Interface

Simulation environments expose controller-facing metadata through:

```python
interface = env.control_interface()
```

The returned mapping includes:

- `observation_space`: Gymnasium observation space.
- `action_space`: Gymnasium action space.
- `observation_fields`: field names, slices, units, and descriptions.
- `action_fields`: action names, slices, units, and descriptions.
- `dt`: simulator time step.
- `max_steps`: episode step limit.
- `config`: simulator config object.

For the hover task, observations are:

```text
position:         obs[0:3]   m
velocity:         obs[3:6]   m/s
attitude:         obs[6:10]  [qw, qx, qy, qz]
angular_velocity: obs[10:13] rad/s
```

Actions are:

```text
thrust: action[0:1] N
alpha:  action[1:2] rad
beta:   action[2:3] rad
```

## Controller Contract

Controllers implement:

```python
def reset(context: ControllerContext) -> None:
    ...

def compute_action(observation: np.ndarray, context: ControllerContext) -> np.ndarray:
    ...
```

`ControllerContext` carries the observation/action spaces and field metadata, so
controllers do not need to import task-specific environment classes.

## Router Usage

```python
from controllers import ControllerRouter, HoverPIDController
from sim import build_simulation_env

env = build_simulation_env("configs/env_hover_3d.yaml")
router = ControllerRouter(env, HoverPIDController())

obs, info = router.reset(seed=42)
step = router.step()
```

For batch evaluation:

```python
steps = router.rollout(seed=42)
```

Each `ControllerStep` stores:

- observation after the step
- action applied for the step
- reward
- terminated/truncated flags
- info dictionary

This structure is intended to be consumed by visualization, logging, evaluation,
or comparison tools.

## Wrapping Neural Policies

Use `CallableController` for policies that already expose a callable:

```python
from controllers import CallableController

controller = CallableController(
    lambda obs, ctx: model.predict(obs, deterministic=True)[0],
    name="sb3_policy",
)
```

## Hover PID Baseline

The built-in hover PID controller is a cascaded controller:

- outer loop: position and velocity error to desired thrust axis
- inner loop: thrust-axis error and angular-rate damping to gimbal angles

This prevents the nozzle deflection from continuously spinning the vehicle up
and is the default baseline used by the WebUI.
