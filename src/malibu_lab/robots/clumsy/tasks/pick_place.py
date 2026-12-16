"""Pick a cube of a named colour and place it in the container."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import TaskConfig
from malibu_lab.robots.clumsy.sim.scene import Scene, object_geom_name, object_joint_name
from malibu_lab.robots.clumsy.tasks.base import Task

_MAX_LAYOUT_ATTEMPTS = 100
_MAX_OBJECT_ATTEMPTS = 100


class PickPlaceTask(Task):
    """
    "Put the {color} cube in the box", with the other cubes as distractors.

    Each episode the objects get distinct colours from the palette, the container and
    objects are placed at random non-overlapping positions on the table, and one
    object is chosen as the target.

    :ivar scene: The scene the task operates on.
    :ivar cfg: Randomisation and success parameters.
    """

    def __init__(self, scene: Scene, cfg: TaskConfig) -> None:
        """
        Resolve the model indices the task needs.

        :param scene: The compiled scene (its model is the one passed to the task methods).
        :param cfg: Task configuration.

        :raises ValueError: If the palette has fewer colours than there are objects, or
            there are no instruction templates.
        """
        num_objects = len(scene.object_names)
        if len(cfg.colors) < num_objects:
            raise ValueError(f"Need at least {num_objects} colours, got {len(cfg.colors)}")
        if not cfg.instruction_templates:
            raise ValueError("At least one instruction template is required")
        self.scene = scene
        self.cfg = cfg
        model = scene.model
        self._body_ids = [model.body(name).id for name in scene.object_names]
        self._geom_ids = [model.geom(object_geom_name(i)).id for i in range(num_objects)]
        joint_ids = [model.joint(object_joint_name(i)).id for i in range(num_objects)]
        self._qpos_adr = [int(model.jnt_qposadr[j]) for j in joint_ids]
        self._dof_adr = [int(model.jnt_dofadr[j]) for j in joint_ids]
        self._container_id = model.body(scene.container_name).id
        self._target = 0
        self._color_names: list[str] = []

    @property
    def target_object(self) -> str:
        """Body name of the object to be placed in this episode."""
        return self.scene.object_names[self._target]

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> str:
        """
        Recolour and re-place the objects and container, and pick a target.

        :param model: The environment's model (object colours and container position change).
        :param data: The environment's data (object poses change).
        :param rng: Seeded generator that all randomness comes from.

        :returns: The instruction for this episode.
        """
        num_objects = len(self.scene.object_names)
        color_idx = rng.choice(len(self.cfg.colors), size=num_objects, replace=False)
        self._color_names = []
        for geom_id, ci in zip(self._geom_ids, color_idx, strict=True):
            color = self.cfg.colors[int(ci)]
            model.geom_rgba[geom_id] = color.rgba
            self._color_names.append(color.name)

        container_xy, object_xy = self._sample_layout(rng)
        model.body_pos[self._container_id, :2] = container_xy

        z = self.scene.table_top_z + self.scene.config.object_half_size
        for i, xy in enumerate(object_xy):
            yaw = rng.uniform(-self.cfg.max_yaw, self.cfg.max_yaw)
            adr = self._qpos_adr[i]
            data.qpos[adr : adr + 3] = (xy[0], xy[1], z)
            data.qpos[adr + 3 : adr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
            data.qvel[self._dof_adr[i] : self._dof_adr[i] + 6] = 0.0

        self._target = int(rng.integers(num_objects))
        template = self.cfg.instruction_templates[
            int(rng.integers(len(self.cfg.instruction_templates)))
        ]
        return template.format(color=self._color_names[self._target])

    def is_success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """
        Check that the target object rests inside the container.

        :param model: The environment's model.
        :param data: The environment's data (positions must be up to date).

        :returns: ``True`` if the target's centre lies within the container's inner
            footprint, below the top of its walls, and it is (nearly) at rest.
        """
        scfg = self.scene.config
        pos = data.xpos[self._body_ids[self._target]]
        offset = np.abs(pos[:2] - data.xpos[self._container_id][:2])
        inside = bool(np.all(offset <= np.asarray(scfg.container_half_size)))
        wall_top = scfg.table_height + scfg.container_wall_thickness + scfg.container_wall_height
        dof = self._dof_adr[self._target]
        speed = float(np.linalg.norm(data.qvel[dof : dof + 3]))
        return inside and pos[2] < wall_top and speed < self.cfg.success_max_speed

    def info(self) -> dict[str, Any]:
        """
        Describe the current episode.

        :returns: ``target_object`` (body name), ``target_color`` and ``object_colors``
            (body name to colour name).
        """
        return {
            "target_object": self.target_object,
            "target_color": self._color_names[self._target] if self._color_names else None,
            "object_colors": dict(zip(self.scene.object_names, self._color_names, strict=True)),
        }

    def _sample_layout(
        self, rng: np.random.Generator
    ) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
        """
        Rejection-sample non-overlapping container and object positions.

        :param rng: Seeded generator.

        :returns: Container centre ``(x, y)`` and one ``(x, y)`` per object.

        :raises RuntimeError: If no valid layout is found, i.e. the spawn regions are
            too small for the requested objects.
        """
        scfg = self.scene.config
        # Half-diagonal covers any yaw of the cube.
        object_radius = scfg.object_half_size * np.sqrt(2.0)
        keepout = (
            np.asarray(scfg.container_half_size)
            + scfg.container_wall_thickness
            + self.cfg.container_clearance
            + object_radius
        )
        for _ in range(_MAX_LAYOUT_ATTEMPTS):
            container = self._uniform_xy(
                rng, self.cfg.container_spawn_x, self.cfg.container_spawn_y
            )
            objects: list[NDArray[np.float64]] = []
            for _ in range(_MAX_OBJECT_ATTEMPTS):
                xy = self._uniform_xy(rng, self.cfg.object_spawn_x, self.cfg.object_spawn_y)
                if np.all(np.abs(xy - container) < keepout):
                    continue
                if any(np.linalg.norm(xy - o) < self.cfg.min_object_separation for o in objects):
                    continue
                objects.append(xy)
                if len(objects) == len(self.scene.object_names):
                    return container, objects
        raise RuntimeError("Could not find a non-overlapping layout; enlarge the spawn regions")

    @staticmethod
    def _uniform_xy(
        rng: np.random.Generator, x_range: tuple[float, float], y_range: tuple[float, float]
    ) -> NDArray[np.float64]:
        """
        Sample a point uniformly from an axis-aligned rectangle.

        :param rng: Seeded generator.
        :param x_range: ``(min, max)`` x.
        :param y_range: ``(min, max)`` y.

        :returns: The sampled ``(x, y)``.
        """
        return np.array([rng.uniform(*x_range), rng.uniform(*y_range)])
