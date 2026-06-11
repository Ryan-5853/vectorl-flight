"""Local WebUI server for interactive 3D simulation and controller routing."""

from __future__ import annotations

import argparse
import json
import struct
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from controllers import ControllerRouter, HoverPIDController, HoverPIDGains
from controllers.imitation_policy import (
    make_differentiated_student_controller_factory,
    make_imitation_controller_factory,
)
from controllers.sb3_policy import make_sb3_controller_factory
from sim import build_simulation_env
from sim.dynamics import quaternion_to_rotation_matrix, thrust_direction_body


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = PROJECT_ROOT / "webui" / "static"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "env_hover_3d_observer_disturbed.yaml"
CONTROLLER_REGISTRY_PATH = PROJECT_ROOT / "webui" / "controller_registry.json"
THREE_ROOT = STATIC_ROOT / "vendor"
BINARY_STEP_FORMAT = "<44f"
BINARY_STEP_SIZE = struct.calcsize(BINARY_STEP_FORMAT)


def sim_to_json_array(values) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float64).ravel()]


def json_safe(value):
    if isinstance(value, np.ndarray):
        return sim_to_json_array(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class WebSimulation:
    """Stateful simulation session used by the WebUI HTTP API."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        self.lock = threading.Lock()
        self.config_path = Path(config_path)
        self.env = build_simulation_env(self.config_path)
        self.target = np.zeros(3, dtype=np.float64)
        self.controllers = {
            "pid": lambda: HoverPIDController(HoverPIDGains()),
            "pid_soft": lambda: HoverPIDController(
                HoverPIDGains(kp_z=2.0, kd_z=2.0, kp_xy=0.35, kd_xy=0.8)
            ),
            "pid_aggressive": lambda: HoverPIDController(
                HoverPIDGains(kp_z=7.0, kd_z=4.5, kp_xy=1.5, kd_xy=2.0)
            ),
        }
        self.controller_labels = {
            "pid": "PID",
            "pid_soft": "PID Soft",
            "pid_aggressive": "PID Aggressive",
        }
        self.controller_observation_sources = {
            "pid": "measured",
            "pid_soft": "measured",
            "pid_aggressive": "measured",
        }
        self._load_registered_controllers()
        self.controller_id_to_name = {
            index: name for index, name in enumerate(self.controllers.keys())
        }
        self.controller_name_to_id = {
            name: index for index, name in self.controller_id_to_name.items()
        }
        self.controller_id = "pid"
        self.router = ControllerRouter(self.env, self.controllers[self.controller_id]())
        self.observation, self.info = self.router.reset(seed=42)
        self.last_action = np.zeros(3, dtype=np.float64)
        self.last_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.performance = self._empty_performance()

    def controller_metadata(self) -> list[dict[str, str | int]]:
        return [
            {
                "id": controller_id,
                "numeric_id": self.controller_name_to_id[controller_id],
                "label": self.controller_labels.get(controller_id, controller_id),
                "observation_source": self.controller_observation_sources.get(
                    controller_id,
                    "measured",
                ),
            }
            for controller_id in self.controllers
        ]

    def reset(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        with self.lock:
            self.target = np.asarray(payload.get("target", self.target), dtype=np.float64)
            controller_id = str(payload.get("controller", self.controller_id))
            self._set_controller(controller_id)
            self._sync_task_target()
            self.observation, self.info = self.router.reset(seed=payload.get("seed", 42))
            self.last_action = np.zeros(3, dtype=np.float64)
            self.last_reward = 0.0
            self.terminated = False
            self.truncated = False
            self.performance = self._empty_performance()
            return self.snapshot()

    def step(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        with self.lock:
            request_started = time.perf_counter()
            if "target" in payload:
                self.target = np.asarray(payload["target"], dtype=np.float64)
            if "controller" in payload:
                self._set_controller(str(payload["controller"]))
            if self.terminated or self.truncated:
                self.observation, self.info = self.router.reset()
                self.terminated = False
                self.truncated = False
            substeps = max(1, min(10, int(payload.get("substeps", 1))))
            controller_seconds = 0.0
            physics_seconds = 0.0
            executed_substeps = 0
            self._sync_task_target()
            self._sync_controller_target()
            for _ in range(substeps):
                controller_started = time.perf_counter()
                action = self.router.compute_action()
                controller_seconds += time.perf_counter() - controller_started
                physics_started = time.perf_counter()
                step = self.router.step(action)
                physics_seconds += time.perf_counter() - physics_started
                executed_substeps += 1
                self.observation = step.observation
                self.last_action = step.action
                self.last_reward = step.reward
                self.info = step.info
                self.terminated = step.terminated
                self.truncated = step.truncated
                if self.terminated or self.truncated:
                    break
            total_seconds = time.perf_counter() - request_started
            self.performance = {
                "substeps": executed_substeps,
                "controller_ms": controller_seconds * 1000.0,
                "controller_ms_per_step": self._per_step_ms(
                    controller_seconds, executed_substeps
                ),
                "physics_ms": physics_seconds * 1000.0,
                "physics_ms_per_step": self._per_step_ms(
                    physics_seconds, executed_substeps
                ),
                "backend_total_ms": total_seconds * 1000.0,
                "backend_overhead_ms": max(
                    0.0,
                    (total_seconds - controller_seconds - physics_seconds) * 1000.0,
                ),
            }
            return self.snapshot(include_static=False)

    def step_binary(self, body: bytes) -> bytes:
        if len(body) < 20:
            raise ValueError("Binary step request must contain five float32 values.")
        controller_id, target_x, target_y, target_z, substeps = struct.unpack(
            "<5f",
            body[:20],
        )
        controller = self.controller_id_to_name.get(int(controller_id))
        if controller is None:
            raise ValueError(f"Unknown binary controller id: {controller_id}")
        state = self.step(
            {
                "controller": controller,
                "target": [target_x, target_y, target_z],
                "substeps": int(substeps),
            }
        )
        return self.pack_binary_state(state)

    def pack_binary_state(self, state: dict[str, Any]) -> bytes:
        observation = state["observation"]
        chart_observation = state["chart_observation"]
        action = state["action"]
        performance = state["performance"]
        flags = 0
        if state["terminated"]:
            flags |= 1
        if state["truncated"]:
            flags |= 2
        values = [
            *observation["position"],
            *observation["velocity"],
            *observation["attitude"],
            *observation["angular_velocity"],
            *state["target"],
            *action["values"],
            *action["thrust_vector_world"],
            float(state["reward"]),
            float(state["dt"]),
            float(performance["controller_ms_per_step"]),
            float(performance["physics_ms_per_step"]),
            float(performance["backend_total_ms"]),
            float(performance["backend_overhead_ms"]),
            float(state["step_count"]),
            float(flags),
            float(performance["substeps"]),
            *chart_observation["position"],
            *chart_observation["velocity"],
            *chart_observation["attitude"],
            *chart_observation["angular_velocity"],
        ]
        if len(values) != 44:
            raise ValueError(f"Binary state requires 44 float values, got {len(values)}.")
        return struct.pack(BINARY_STEP_FORMAT, *values)

    def snapshot(self, *, include_static: bool = True) -> dict[str, Any]:
        obs = np.asarray(self.env.state.as_observation(), dtype=np.float64)
        measured_obs = np.asarray(self.observation, dtype=np.float64)
        chart_obs, chart_source = self._chart_observation(measured_obs)
        action = np.asarray(self.last_action, dtype=np.float64)
        rotation = quaternion_to_rotation_matrix(obs[6:10])
        thrust_direction = thrust_direction_body(float(action[1]), float(action[2]))
        thrust_vector_world = rotation @ thrust_direction * float(action[0])
        action_payload = {
            "values": sim_to_json_array(action),
            "thrust": float(action[0]),
            "alpha": float(action[1]),
            "beta": float(action[2]),
            "thrust_vector_world": sim_to_json_array(thrust_vector_world),
        }
        if include_static:
            action_payload["thrust_direction_body"] = sim_to_json_array(thrust_direction)

        payload = {
            "controller": self.controller_id,
            "target": sim_to_json_array(self.target),
            "dt": float(self.env.config.dt),
            "step_count": int(self.env.step_count),
            "reward": float(self.last_reward),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "observation": {
                "position": sim_to_json_array(obs[0:3]),
                "velocity": sim_to_json_array(obs[3:6]),
                "attitude": sim_to_json_array(obs[6:10]),
                "angular_velocity": sim_to_json_array(obs[10:13]),
            },
            "measured_observation": {
                "position": sim_to_json_array(measured_obs[0:3]),
                "velocity": sim_to_json_array(measured_obs[3:6]),
                "attitude": sim_to_json_array(measured_obs[6:10]),
                "angular_velocity": sim_to_json_array(measured_obs[10:13]),
            },
            "chart_observation": {
                "source": chart_source,
                "position": sim_to_json_array(chart_obs[0:3]),
                "velocity": sim_to_json_array(chart_obs[3:6]),
                "attitude": sim_to_json_array(chart_obs[6:10]),
                "angular_velocity": sim_to_json_array(chart_obs[10:13]),
            },
            "action": {
                **action_payload,
            },
            "performance": self.performance,
        }
        if include_static:
            payload["info"] = json_safe(self.info)
            payload["controllers"] = self.controller_metadata()
            payload["spaces"] = self.env.control_interface() | {
                "config": None,
                "observation_space": str(self.env.observation_space),
                "action_space": str(self.env.action_space),
            }
            payload["config_path"] = str(self.config_path)
        return payload

    def _set_controller(self, controller_id: str) -> None:
        if controller_id == self.controller_id:
            return
        if controller_id not in self.controllers:
            raise ValueError(f"Unknown controller: {controller_id}")
        self.controller_id = controller_id
        self.router = ControllerRouter(self.env, self.controllers[controller_id]())
        self.router.last_observation = np.asarray(self.observation, dtype=np.float64)
        self.router.last_info = dict(self.info)
        self.router.controller.reset(self.router.context)

    def _load_registered_controllers(self) -> None:
        if not CONTROLLER_REGISTRY_PATH.is_file():
            return
        registry = json.loads(CONTROLLER_REGISTRY_PATH.read_text(encoding="utf-8"))
        for spec in registry.get("controllers", []):
            controller_type = str(spec.get("type", ""))
            if controller_type not in {"sb3", "imitation", "differentiated_student"}:
                continue
            controller_id = str(spec["id"])
            if controller_id in self.controllers:
                raise ValueError(f"Duplicate controller id in registry: {controller_id}")
            if controller_type == "sb3":
                self.controllers[controller_id] = make_sb3_controller_factory(spec)
            elif controller_type == "imitation":
                self.controllers[controller_id] = make_imitation_controller_factory(spec)
            else:
                self.controllers[controller_id] = make_differentiated_student_controller_factory(spec)
            self.controller_labels[controller_id] = str(spec.get("label", controller_id))
            observation_feedback = spec.get("observation_feedback") or {}
            self.controller_observation_sources[controller_id] = (
                "controller_differentiated"
                if controller_type == "differentiated_student"
                or bool(observation_feedback.get("enabled", False))
                else "controller"
            )

    def _sync_controller_target(self) -> None:
        setter = getattr(self.router.controller, "set_target_position", None)
        if setter is not None:
            setter(self.target)

    def _sync_task_target(self) -> None:
        task_config = getattr(getattr(self.env, "task", None), "task_config", None)
        if task_config is not None:
            task_config.target["position"] = sim_to_json_array(self.target)

    def _chart_observation(self, measured_obs: np.ndarray) -> tuple[np.ndarray, str]:
        controller_obs = getattr(self.router.controller, "last_policy_observation_raw", None)
        feedback_spec = getattr(self.router.controller, "observation_feedback_spec", None)
        observer_spec = getattr(self.router.controller, "observer_spec", None)
        if controller_obs is not None:
            source = (
                "controller_differentiated"
                if bool(getattr(feedback_spec, "enabled", False))
                or bool(getattr(observer_spec, "enabled", False))
                else "controller"
            )
            return np.asarray(controller_obs, dtype=np.float64).copy(), source
        return np.asarray(measured_obs, dtype=np.float64).copy(), "measured"

    @staticmethod
    def _per_step_ms(seconds: float, steps: int) -> float:
        return seconds * 1000.0 / max(steps, 1)

    @staticmethod
    def _empty_performance() -> dict[str, float | int]:
        return {
            "substeps": 0,
            "controller_ms": 0.0,
            "controller_ms_per_step": 0.0,
            "physics_ms": 0.0,
            "physics_ms_per_step": 0.0,
            "backend_total_ms": 0.0,
            "backend_overhead_ms": 0.0,
        }


SIMULATION: WebSimulation | None = None


def get_simulation() -> WebSimulation:
    if SIMULATION is None:
        raise RuntimeError("WebSimulation has not been initialized.")
    return SIMULATION


class WebUIHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(STATIC_ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path == "/api/controllers":
            self._send_json({"controllers": get_simulation().controller_metadata()})
            return
        if self.path == "/api/state":
            self._send_json(get_simulation().snapshot())
            return
        if self.path == "/vendor/three.module.js":
            self._send_vendor_file("three.module.js", "text/javascript")
            return
        if self.path == "/vendor/three.core.js":
            self._send_vendor_file("three.core.js", "text/javascript")
            return
        if self.path == "/vendor/OrbitControls.js":
            self._send_vendor_file("OrbitControls.js", "text/javascript")
            return
        return super().do_GET()

    def do_POST(self) -> None:
        try:
            if self.path == "/api/step.bin":
                self._send_binary(get_simulation().step_binary(self._read_body()))
                return
            payload = self._read_json()
            if self.path == "/api/reset":
                self._send_json(get_simulation().reset(payload))
                return
            if self.path == "/api/step":
                self._send_json(get_simulation().step(payload))
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API endpoint.")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def _read_json(self) -> dict[str, Any]:
        raw = self._read_body().decode("utf-8")
        if not raw:
            return {}
        loaded = json.loads(raw)
        if not isinstance(loaded, dict):
            raise ValueError("Expected JSON object.")
        return loaded

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)

    def _send_binary(
        self,
        body: bytes,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)

    def _send_vendor_file(self, relative_path: str, content_type: str) -> None:
        path = THREE_ROOT / relative_path
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Vendor file not found.")
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    global SIMULATION
    parser = argparse.ArgumentParser(description="Run the interactive simulation WebUI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Simulation environment YAML used by the WebUI backend.",
    )
    args = parser.parse_args()
    SIMULATION = WebSimulation(args.config)
    server = ThreadingHTTPServer((args.host, args.port), WebUIHandler)
    print(f"WebUI running at http://{args.host}:{args.port}")
    print(f"Simulation config: {SIMULATION.config_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
