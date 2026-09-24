"""
Typed configuration objects for Clumsy.

All tunable parameters live in frozen dataclasses so they can be passed around
explicitly, compared, and loaded from YAML files in ``configs/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CameraConfig:
    """
    Configuration of a single rendered camera.

    :ivar name: Camera name (used as the observation key suffix).
    :ivar width: Image width in pixels.
    :ivar height: Image height in pixels.
    :ivar fovy: Vertical field of view in degrees.
    """

    name: str
    width: int = 256
    height: int = 256
    fovy: float = 60.0


@dataclass(frozen=True)
class SceneConfig:
    """
    Geometry of the simulated workcell.

    Distances are in metres and expressed in the world frame, whose origin lies on
    the floor directly below the robot base. The robot faces the ``+x`` direction.

    :ivar table_height: Height of the table top above the floor.
    :ivar table_half_size: Half extents ``(x, y)`` of the table top.
    :ivar table_center_xy: Table centre ``(x, y)``.
    :ivar num_objects: Number of graspable objects spawned in the scene.
    :ivar object_half_size: Half edge length of the cube objects.
    :ivar object_mass: Mass of each object in kg.
    :ivar container_half_size: Inner half extents ``(x, y)`` of the container.
    :ivar container_wall_height: Height of the container walls.
    :ivar container_wall_thickness: Thickness of the container walls and floor.
    :ivar front_camera_pos: World position of the fixed front camera.
    :ivar front_camera_target: World point the front camera looks at.
    :ivar cameras: Cameras rendered as observations.
    """

    table_height: float = 0.4
    table_half_size: tuple[float, float] = (0.6, 0.6)
    table_center_xy: tuple[float, float] = (0.45, 0.0)
    num_objects: int = 3
    object_half_size: float = 0.02
    object_mass: float = 0.05
    container_half_size: tuple[float, float] = (0.08, 0.08)
    container_wall_height: float = 0.04
    container_wall_thickness: float = 0.006
    front_camera_pos: tuple[float, float, float] = (1.25, 0.0, 1.0)
    front_camera_target: tuple[float, float, float] = (0.45, 0.0, 0.4)
    cameras: tuple[CameraConfig, ...] = (
        CameraConfig(name="front"),
        CameraConfig(name="wrist", fovy=75.0),
    )


@dataclass(frozen=True)
class SimConfig:
    """
    Physics and control timing parameters.

    :ivar timestep: Physics integration step in seconds.
    :ivar control_hz: Frequency at which policy actions are applied.
    """

    timestep: float = 0.002
    control_hz: float = 20.0

    @property
    def n_substeps(self) -> int:
        """Number of physics steps executed per control step."""
        return max(1, round(1.0 / (self.control_hz * self.timestep)))


@dataclass(frozen=True)
class ClumsyConfig:
    """
    Top-level configuration bundle.

    :ivar sim: Physics/timing configuration.
    :ivar scene: Workcell geometry configuration.
    """

    sim: SimConfig = field(default_factory=SimConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)


def _scene_from_dict(data: dict[str, Any]) -> SceneConfig:
    """
    Build a :class:`SceneConfig` from a YAML mapping.

    YAML lists become tuples and ``cameras`` entries become :class:`CameraConfig`
    objects.

    :param data: Mapping of :class:`SceneConfig` field names to values.

    :returns: The scene configuration.
    """
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key == "cameras":
            kwargs[key] = tuple(CameraConfig(**cam) for cam in value)
        elif isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return SceneConfig(**kwargs)


def load_config(path: str | Path) -> ClumsyConfig:
    """
    Load a :class:`ClumsyConfig` from a YAML file.

    Keys missing from the file fall back to their dataclass defaults; unknown keys
    make the dataclass constructor raise ``TypeError``.

    :param path: Path to a YAML file with optional ``sim`` and ``scene`` sections.

    :returns: The parsed configuration.
    """
    with Path(path).open() as fh:
        data = yaml.safe_load(fh) or {}
    return ClumsyConfig(
        sim=SimConfig(**data.get("sim", {})),
        scene=_scene_from_dict(data.get("scene", {})),
    )
