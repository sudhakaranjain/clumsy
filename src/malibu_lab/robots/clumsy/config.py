"""
Typed configuration objects for Clumsy.

All tunable parameters live in frozen dataclasses so they can be passed around
explicitly, compared, and loaded from YAML files in ``configs/`` next to this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "pick_place.yaml"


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
class NamedColor:
    """
    A colour that can be referred to by name in language instructions.

    :ivar name: Colour word used in instructions, e.g. ``"red"``.
    :ivar rgba: Red, green, blue and alpha components in ``[0, 1]``.
    """

    name: str
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class TaskConfig:
    """
    Episode randomisation and success criteria of the pick-and-place task.

    Spawn ranges are ``(min, max)`` world coordinates in metres.

    :ivar colors: Palette the object colours are drawn from (without replacement).
    :ivar object_spawn_x: Range of object centre x positions.
    :ivar object_spawn_y: Range of object centre y positions.
    :ivar container_spawn_x: Range of container centre x positions.
    :ivar container_spawn_y: Range of container centre y positions.
    :ivar min_object_separation: Minimum distance between object centres.
    :ivar container_clearance: Minimum gap between an object and the container's outer walls.
    :ivar max_yaw: Objects are rotated about the vertical axis by up to this angle (radians).
    :ivar episode_seconds: Episode length before truncation.
    :ivar success_max_speed: Maximum target object speed (m/s) for it to count as placed.
    :ivar instruction_templates: Instruction phrasings; ``{color}`` is replaced by the
        target colour.
    """

    colors: tuple[NamedColor, ...] = (
        NamedColor("red", (0.85, 0.12, 0.12, 1.0)),
        NamedColor("green", (0.15, 0.7, 0.2, 1.0)),
        NamedColor("blue", (0.15, 0.3, 0.9, 1.0)),
        NamedColor("yellow", (0.95, 0.85, 0.1, 1.0)),
    )
    object_spawn_x: tuple[float, float] = (0.35, 0.65)
    object_spawn_y: tuple[float, float] = (-0.25, 0.25)
    container_spawn_x: tuple[float, float] = (0.4, 0.6)
    container_spawn_y: tuple[float, float] = (-0.3, 0.3)
    min_object_separation: float = 0.08
    container_clearance: float = 0.04
    max_yaw: float = 0.785
    episode_seconds: float = 20.0
    success_max_speed: float = 0.05
    instruction_templates: tuple[str, ...] = (
        "put the {color} cube in the box",
        "place the {color} block into the container",
        "pick up the {color} cube and drop it in the box",
    )


@dataclass(frozen=True)
class IKConfig:
    """
    Settings of the damped-least-squares inverse-kinematics solver.

    :ivar damping: Damping factor ``lambda``; larger values give smaller, safer steps near
        singular poses at the cost of slower convergence.
    :ivar max_iters: Maximum solver iterations per call.
    :ivar pos_tolerance: Position error (m) below which the solver stops.
    :ivar rot_tolerance: Orientation error (rad) below which the solver stops.
    :ivar max_step: Largest change of any joint angle (rad) in one iteration.
    :ivar nullspace_gain: Strength of the pull toward the home posture, applied only in
        joint directions that do not move the hand.
    """

    damping: float = 0.05
    max_iters: int = 100
    pos_tolerance: float = 1e-3
    rot_tolerance: float = 1e-2
    max_step: float = 0.2
    nullspace_gain: float = 0.5


@dataclass(frozen=True)
class ExpertConfig:
    """
    Waypoints and speeds of the scripted pick-and-place expert.

    Heights are offsets of the tool-centre point (TCP) in metres; speeds are in m/s.

    :ivar approach_height: Height above the cube centre where the hand lines up before
        descending.
    :ivar lift_height: Height above the grasp point the cube is lifted to and carried at.
    :ivar release_height: Height above the grasp point at which the cube is let go over the box.
    :ivar transit_speed: Hand speed for moves away from the cube (approach, transport, retreat).
    :ivar fine_speed: Hand speed for moves at the cube (descend, lift, lower); faster lifts let
        the cube slip out of the fingers.
    :ivar position_tolerance: Distance between the hand and a waypoint that counts as reached.
    :ivar grasp_steps: Control steps to wait while the fingers close before lifting.
    :ivar release_steps: Control steps to wait while the fingers open over the box.
    """

    approach_height: float = 0.10
    lift_height: float = 0.15
    release_height: float = 0.05
    transit_speed: float = 0.25
    fine_speed: float = 0.10
    position_tolerance: float = 0.005
    grasp_steps: int = 12
    release_steps: int = 10


@dataclass(frozen=True)
class DatasetConfig:
    """
    How demonstrations are stored as a LeRobot dataset.

    :ivar repo_id: Dataset name in LeRobot's ``owner/name`` form; used locally only.
    :ivar use_videos: Store camera streams as videos (compact) instead of individual images.
    :ivar vcodec: Video codec passed to LeRobot, e.g. ``"libsvtav1"`` (AV1) or ``"h264"``.
    """

    repo_id: str = "malibu-lab/clumsy_pick_place"
    use_videos: bool = True
    vcodec: str = "libsvtav1"


@dataclass(frozen=True)
class RandomizationConfig:
    """
    Per-episode visual randomisation of the scene (domain randomisation).

    :ivar enabled: Randomise the scene on every reset; off keeps the nominal look.
    :ivar light_scale: Range of the factor applied to the key light's brightness.
    :ivar light_tilt: Largest tilt (rad) of the key light's direction away from nominal.
    :ivar headlight_ambient: Range of the headlight's ambient level.
    :ivar surface_max_saturation: Largest HSV saturation of the table and floor colours; kept
        low so a surface never resembles a coloured cube.
    :ivar surface_value: Range of the HSV value (brightness) of the table and floor colours.
    :ivar camera_pos_jitter: Largest offset (m) of the front camera along each axis.
    :ivar camera_target_jitter: Largest offset (m) of the front camera's aim point per axis.
    """

    enabled: bool = False
    light_scale: tuple[float, float] = (0.6, 1.4)
    light_tilt: float = 0.4
    headlight_ambient: tuple[float, float] = (0.2, 0.4)
    surface_max_saturation: float = 0.3
    surface_value: tuple[float, float] = (0.3, 0.8)
    camera_pos_jitter: float = 0.03
    camera_target_jitter: float = 0.03


@dataclass(frozen=True)
class ActionNoiseConfig:
    """
    Noise added to the executed arm actions while recording (DART-style).

    :ivar max_std: Each episode draws its noise level uniformly from ``[0, max_std]`` (rad).
    :ivar hold_steps: Control steps each noise sample is held before a new one is drawn.
    :ivar active_fraction: Probability that a hold window is perturbed; the other windows
        are clean, so the arm gets back on course and the expert can reach its waypoints.
    """

    max_std: float = 0.03
    hold_steps: int = 5
    active_fraction: float = 0.3


@dataclass(frozen=True)
class ClumsyConfig:
    """
    Top-level configuration bundle.

    :ivar sim: Physics/timing configuration.
    :ivar scene: Workcell geometry configuration.
    :ivar task: Task randomisation and success configuration.
    :ivar ik: Inverse-kinematics solver configuration.
    :ivar expert: Scripted expert configuration.
    :ivar dataset: Dataset storage configuration.
    :ivar randomization: Visual domain randomisation configuration.
    :ivar noise: Recording-time action noise configuration.
    """

    sim: SimConfig = field(default_factory=SimConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    ik: IKConfig = field(default_factory=IKConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    noise: ActionNoiseConfig = field(default_factory=ActionNoiseConfig)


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


def _task_from_dict(data: dict[str, Any]) -> TaskConfig:
    """
    Build a :class:`TaskConfig` from a YAML mapping.

    YAML lists become tuples and ``colors`` entries become :class:`NamedColor` objects.

    :param data: Mapping of :class:`TaskConfig` field names to values.

    :returns: The task configuration.
    """
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key == "colors":
            kwargs[key] = tuple(NamedColor(name=c["name"], rgba=tuple(c["rgba"])) for c in value)
        elif isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return TaskConfig(**kwargs)


def _randomization_from_dict(data: dict[str, Any]) -> RandomizationConfig:
    """
    Build a :class:`RandomizationConfig` from a YAML mapping; YAML lists become tuples.

    :param data: Mapping of :class:`RandomizationConfig` field names to values.

    :returns: The randomisation configuration.
    """
    kwargs: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    return RandomizationConfig(**kwargs)


def load_config(path: str | Path) -> ClumsyConfig:
    """
    Load a :class:`ClumsyConfig` from a YAML file.

    Keys missing from the file fall back to their dataclass defaults; unknown keys
    make the dataclass constructor raise ``TypeError``.

    :param path: Path to a YAML file with optional ``sim``, ``scene``, ``task``, ``ik``,
        ``expert``, ``dataset``, ``randomization`` and ``noise`` sections.

    :returns: The parsed configuration.
    """
    with Path(path).open() as fh:
        data = yaml.safe_load(fh) or {}
    return ClumsyConfig(
        sim=SimConfig(**data.get("sim", {})),
        scene=_scene_from_dict(data.get("scene", {})),
        task=_task_from_dict(data.get("task", {})),
        ik=IKConfig(**data.get("ik", {})),
        expert=ExpertConfig(**data.get("expert", {})),
        dataset=DatasetConfig(**data.get("dataset", {})),
        randomization=_randomization_from_dict(data.get("randomization", {})),
        noise=ActionNoiseConfig(**data.get("noise", {})),
    )
