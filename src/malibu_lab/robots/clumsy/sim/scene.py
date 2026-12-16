"""
Procedural construction of the Clumsy workcell with :class:`mujoco.MjSpec`.

The scene consists of a floor, a table, the Franka Panda arm (from MuJoCo
Menagerie), a number of free-floating cube objects, an open-top container, and
the cameras used for observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import CameraConfig, SceneConfig, SimConfig

ROBOT_PREFIX = "panda/"
TCP_SITE = f"{ROBOT_PREFIX}tcp"
CONTAINER_BODY = "container"
WRIST_CAMERA = "wrist"
FRONT_CAMERA = "front"
TCP_OFFSET = (0.0, 0.0, 0.1034)
"""Offset of the tool-centre point (between the fingertips) in the hand frame."""


def object_body_name(index: int) -> str:
    """
    Return the body name of the ``index``-th graspable object.

    :param index: Zero-based object index.

    :returns: The body name, e.g. ``"object_0"``.
    """
    return f"object_{index}"


def object_geom_name(index: int) -> str:
    """
    Return the collision geom name of the ``index``-th graspable object.

    :param index: Zero-based object index.

    :returns: The geom name, e.g. ``"object_0_geom"``.
    """
    return f"{object_body_name(index)}_geom"


def object_joint_name(index: int) -> str:
    """
    Return the free-joint name of the ``index``-th graspable object.

    :param index: Zero-based object index.

    :returns: The joint name, e.g. ``"object_0_joint"``.
    """
    return f"{object_body_name(index)}_joint"


def look_at_quat(
    pos: tuple[float, float, float] | NDArray[np.float64],
    target: tuple[float, float, float] | NDArray[np.float64],
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> NDArray[np.float64]:
    """
    Compute a MuJoCo camera quaternion that looks from ``pos`` towards ``target``.

    MuJoCo cameras look along their local ``-z`` axis with ``+y`` pointing up.

    :param pos: Camera position.
    :param target: Point to look at.
    :param up: Approximate world up direction.

    :returns: Quaternion ``(w, x, y, z)`` of the camera frame.
    """
    forward = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    rot = np.column_stack([right, cam_up, -forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


def _panda_mjcf_path() -> str:
    """
    Return the path of the Menagerie Panda MJCF, downloading it on first use.

    :returns: Absolute path to ``panda.xml``.
    """
    from robot_descriptions import panda_mj_description

    return str(panda_mj_description.MJCF_PATH)


@dataclass(frozen=True)
class Scene:
    """
    A compiled scene together with the names needed to query it.

    :ivar model: The compiled MuJoCo model.
    :ivar config: The scene configuration it was built from.
    :ivar object_names: Body names of the graspable objects.
    :ivar container_name: Body name of the container.
    """

    model: mujoco.MjModel
    config: SceneConfig
    object_names: tuple[str, ...]
    container_name: str = CONTAINER_BODY

    @property
    def table_top_z(self) -> float:
        """World height of the table surface."""
        return self.config.table_height

    @staticmethod
    def model_camera_name(name: str) -> str:
        """
        Map a configured camera name to its name inside the compiled model.

        Cameras attached to the robot inherit the robot's name prefix.

        :param name: Camera name as used in :class:`~malibu_lab.robots.clumsy.config.CameraConfig`.

        :returns: The camera name to pass to MuJoCo lookups and renderers.
        """
        return f"{ROBOT_PREFIX}{name}" if name == WRIST_CAMERA else name


class SceneBuilder:
    """
    Builds the Clumsy workcell as a compiled :class:`mujoco.MjModel`.

    Example::

        scene = SceneBuilder(SceneConfig(), SimConfig()).build()
        data = mujoco.MjData(scene.model)
    """

    def __init__(self, scene_config: SceneConfig, sim_config: SimConfig) -> None:
        """
        Initialise the builder.

        :param scene_config: Geometry of the workcell.
        :param sim_config: Physics parameters (timestep).
        """
        self.cfg = scene_config
        self.sim_cfg = sim_config

    def build(self) -> Scene:
        """
        Compose all scene elements and compile the model.

        :returns: The compiled :class:`Scene`.
        """
        spec = mujoco.MjSpec()
        spec.modelname = "clumsy_workcell"
        self._configure_options(spec)
        self._add_environment(spec)
        self._add_robot(spec)
        object_names = self._add_objects(spec)
        self._add_container(spec)
        self._add_front_camera(spec)
        self._configure_lighting(spec)
        model = spec.compile()
        return Scene(model=model, config=self.cfg, object_names=object_names)

    def _configure_options(self, spec: mujoco.MjSpec) -> None:
        """
        Set solver options and the offscreen framebuffer size.

        :param spec: Spec being built.
        """
        spec.option.timestep = self.sim_cfg.timestep
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10.0
        max_w = max(c.width for c in self.cfg.cameras)
        max_h = max(c.height for c in self.cfg.cameras)
        spec.visual.global_.offwidth = max(640, max_w)
        spec.visual.global_.offheight = max(480, max_h)

    def _configure_lighting(self, spec: mujoco.MjSpec) -> None:
        """
        Soften all lights and remove specular highlights.

        With MuJoCo's defaults the wrist camera, which looks down along the headlight,
        sees the table washed out by a bright specular glare.

        :param spec: Spec being built, after all lights have been added.
        """
        head = spec.visual.headlight
        head.ambient = np.full(3, 0.3, dtype=np.float32)
        head.diffuse = np.full(3, 0.3, dtype=np.float32)
        head.specular = np.zeros(3, dtype=np.float32)
        for light in spec.lights:
            light.diffuse = [0.6, 0.6, 0.6]
            light.specular = [0.1, 0.1, 0.1]

    def _add_environment(self, spec: mujoco.MjSpec) -> None:
        """
        Add the floor, table and lights.

        :param spec: Spec being built.
        """
        world = spec.worldbody
        world.add_light(
            name="key_light",
            pos=[0.5, 0.0, 2.0],
            dir=[0.0, 0.0, -1.0],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        )
        world.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[3.0, 3.0, 0.05],
            rgba=[0.35, 0.35, 0.38, 1.0],
        )
        cx, cy = self.cfg.table_center_xy
        hx, hy = self.cfg.table_half_size
        h = self.cfg.table_height
        world.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx, cy, h / 2],
            size=[hx, hy, h / 2],
            rgba=[0.62, 0.5, 0.38, 1.0],
        )

    def _add_robot(self, spec: mujoco.MjSpec) -> None:
        """
        Attach the Panda arm on the table, adding a TCP site and wrist camera.

        :param spec: Spec being built.
        """
        panda = mujoco.MjSpec.from_file(_panda_mjcf_path())
        # The real Franka cancels its own weight in its controller. Without this the position
        # actuators sag under gravity and the hand settles ~1 cm below its target.
        for body in panda.bodies:
            if body is not panda.worldbody:
                body.gravcomp = 1.0
        hand = panda.body("hand")
        hand.add_site(name="tcp", pos=list(TCP_OFFSET), size=[0.005, 0.005, 0.005], group=4)
        wrist_cfg = self._camera_cfg(WRIST_CAMERA)
        if wrist_cfg is not None:
            # Hand +z points along the fingers; flip the camera so it looks down them.
            hand.add_camera(
                name=WRIST_CAMERA,
                pos=[0.07, 0.0, 0.02],
                quat=[0.0, 1.0, 0.0, 0.0],
                fovy=wrist_cfg.fovy,
            )
        frame = spec.worldbody.add_frame(pos=[0.0, 0.0, self.cfg.table_height])
        spec.attach(panda, prefix=ROBOT_PREFIX, frame=frame)

    def _add_objects(self, spec: mujoco.MjSpec) -> tuple[str, ...]:
        """
        Add free-floating cubes, initially lined up along the table's y axis.

        :param spec: Spec being built.

        :returns: Body names of the added objects.
        """
        s = self.cfg.object_half_size
        names = []
        for i in range(self.cfg.num_objects):
            name = object_body_name(i)
            body = spec.worldbody.add_body(
                name=name, pos=[0.5, -0.2 + 0.1 * i, self.cfg.table_height + s]
            )
            body.add_freejoint(name=object_joint_name(i))
            body.add_geom(
                name=object_geom_name(i),
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[s, s, s],
                mass=self.cfg.object_mass,
                rgba=[0.8, 0.1, 0.1, 1.0],
                friction=[1.5, 0.01, 0.001],
                condim=4,
            )
            names.append(name)
        return tuple(names)

    def _add_container(self, spec: mujoco.MjSpec) -> None:
        """
        Add a static open-top box that objects are placed into.

        :param spec: Spec being built.
        """
        hx, hy = self.cfg.container_half_size
        t = self.cfg.container_wall_thickness
        wh = self.cfg.container_wall_height
        body = spec.worldbody.add_body(name=CONTAINER_BODY, pos=[0.5, 0.25, self.cfg.table_height])
        # Neutral so it is never confused with a coloured object.
        rgba = [0.85, 0.85, 0.85, 1.0]
        box = mujoco.mjtGeom.mjGEOM_BOX
        body.add_geom(
            name="container_floor",
            type=box,
            pos=[0, 0, t / 2],
            size=[hx + t, hy + t, t / 2],
            rgba=rgba,
        )
        walls = {
            "container_wall_px": ([hx + t / 2, 0, wh / 2], [t / 2, hy + t, wh / 2]),
            "container_wall_nx": ([-hx - t / 2, 0, wh / 2], [t / 2, hy + t, wh / 2]),
            "container_wall_py": ([0, hy + t / 2, wh / 2], [hx, t / 2, wh / 2]),
            "container_wall_ny": ([0, -hy - t / 2, wh / 2], [hx, t / 2, wh / 2]),
        }
        for name, (pos, size) in walls.items():
            body.add_geom(name=name, type=box, pos=pos, size=size, rgba=rgba)

    def _add_front_camera(self, spec: mujoco.MjSpec) -> None:
        """
        Add the fixed scene camera if it is requested in the config.

        :param spec: Spec being built.
        """
        cfg = self._camera_cfg(FRONT_CAMERA)
        if cfg is None:
            return
        pos = self.cfg.front_camera_pos
        spec.worldbody.add_camera(
            name=FRONT_CAMERA,
            pos=list(pos),
            quat=list(look_at_quat(pos, self.cfg.front_camera_target)),
            fovy=cfg.fovy,
        )

    def _camera_cfg(self, name: str) -> CameraConfig | None:
        """
        Look up a camera configuration by name.

        :param name: Camera name.

        :returns: The matching config, or ``None`` if that camera is not requested.
        """
        return next((c for c in self.cfg.cameras if c.name == name), None)
