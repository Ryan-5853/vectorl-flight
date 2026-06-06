"""Field-level observation and action metadata for external callers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpaceField:
    name: str
    start: int
    stop: int
    unit: str
    description: str


OBSERVATION_FIELDS: tuple[SpaceField, ...] = (
    SpaceField("position", 0, 3, "m", "World-frame position [px, py, pz]."),
    SpaceField("velocity", 3, 6, "m/s", "World-frame velocity [vx, vy, vz]."),
    SpaceField(
        "attitude",
        6,
        10,
        "unit quaternion",
        "Body-to-world quaternion [qw, qx, qy, qz].",
    ),
    SpaceField(
        "angular_velocity",
        10,
        13,
        "rad/s",
        "Body-frame angular velocity [wx, wy, wz].",
    ),
)


HOVER_ACTION_FIELDS: tuple[SpaceField, ...] = (
    SpaceField("thrust", 0, 1, "N", "Total thrust magnitude."),
    SpaceField(
        "alpha",
        1,
        2,
        "rad",
        "Thrust-vector deflection around the first body-frame axis.",
    ),
    SpaceField(
        "beta",
        2,
        3,
        "rad",
        "Thrust-vector deflection around the second body-frame axis.",
    ),
)


def fields_to_dict(fields: tuple[SpaceField, ...]) -> list[dict[str, Any]]:
    return [
        {
            "name": field.name,
            "start": field.start,
            "stop": field.stop,
            "unit": field.unit,
            "description": field.description,
        }
        for field in fields
    ]

