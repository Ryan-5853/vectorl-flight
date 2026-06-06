"""Reusable 3D flight simulation component."""

from .config import ActuationSpec, ObserverSpec, SimulationConfig, VehicleParams, load_simulation_config
from .dynamics import RigidBody3DDynamics, UnimplementedDynamics
from .env import FlightSimulationEnv
from .factory import build_simulation_env, build_task
from .interfaces import DynamicsModel, StepResult, TaskSpec
from .state import RigidBodyState
from .tasks import HoverTask, HoverTaskConfig
from .torch_backend import TensorFlightSimulationEnv, TensorHoverTask, TensorRigidBody3DDynamics
from .torch_vec_env import BatchedTensorFlightVecEnv, build_batched_tensor_vec_env

__all__ = [
    "ActuationSpec",
    "BatchedTensorFlightVecEnv",
    "DynamicsModel",
    "FlightSimulationEnv",
    "HoverTask",
    "HoverTaskConfig",
    "ObserverSpec",
    "RigidBodyState",
    "RigidBody3DDynamics",
    "SimulationConfig",
    "StepResult",
    "TaskSpec",
    "TensorFlightSimulationEnv",
    "TensorHoverTask",
    "TensorRigidBody3DDynamics",
    "UnimplementedDynamics",
    "VehicleParams",
    "build_simulation_env",
    "build_batched_tensor_vec_env",
    "build_task",
    "load_simulation_config",
]
