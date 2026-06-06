# Interactive WebUI

The WebUI provides a local browser interface for inspecting the 3D simulator,
switching controllers, and moving the hover target interactively.

## Run

```bash
.venv/bin/python -m webui.server --host 127.0.0.1 --port 8765
```

Open:

```text
http://127.0.0.1:8765
```

The server uses the Python standard library for HTTP and the existing local
Three.js package for the frontend renderer. It does not require a separate Node
dev server.

## Features

- Free orbit, pan, and zoom camera controls.
- Rocket body rendered as simple 3D geometry.
- Nozzle deflection visualized from `alpha` and `beta`.
- Thrust output visualized with a force arrow and engine flame scale.
- Draggable target marker on the ground plane.
- Controller selection routed through the backend.
- PID, soft PID, and aggressive PID controller presets.
- Registered Stable-Baselines3 checkpoint controllers.
- JSON state API for visualization or external tools.
- Binary step API used by the frontend realtime loop.

## API

```text
GET  /api/state
GET  /api/controllers
POST /api/reset
POST /api/step
```

`POST /api/step` accepts:

```json
{
  "controller": "pid",
  "target": [0.0, 0.0, 0.0],
  "substeps": 2
}
```

The response contains position, velocity, quaternion attitude, angular velocity,
action, thrust direction, thrust vector, reward, controller id, target, and
field metadata.

The frontend realtime loop uses a compact binary endpoint:

```text
POST /api/step.bin
```

The request is five `float32` values:

```text
[controller_numeric_id, target_x, target_y, target_z, substeps]
```

The response is 31 `float32` values containing observation, target, action,
thrust vector, reward, timing metrics, step count, flags, and substep count.

## SB3 Checkpoint Controllers

Trained Stable-Baselines3 `.zip` checkpoints can be exposed in the WebUI as
controllers. Register a checkpoint with:

```bash
.venv/bin/python -m tools.checkpoint_to_controller \
  runs/<run>/models/final_model.zip \
  --label "PPO Final" \
  --device cpu
```

For an intermediate checkpoint:

```bash
.venv/bin/python -m tools.checkpoint_to_controller \
  runs/<run>/checkpoints/step_500000.zip \
  --label "PPO 500k" \
  --device cpu
```

The script validates the checkpoint and writes
`webui/controller_registry.json`. When the WebUI server starts, it reads this
registry and appends those policies to the controller dropdown. If the run has
`models/vecnormalize.pkl`, the script records it automatically so observations
are normalized exactly as they were during training. If the training config used
`env.normalize_action: true`, the controller maps the policy output from
`[-1, 1]^3` back to the physical action `[thrust, alpha, beta]`.

After registering, restart the WebUI:

```bash
.venv/bin/python -m webui.server --host 127.0.0.1 --port 8765
```

The current hover observation does not include a target position field. A policy
trained for origin hover will therefore keep trying to hover at the origin even
if the frontend target marker is dragged elsewhere. Target-following policies
need a task/observation definition that includes the desired target.
