"""Per-episode visual domain randomisation: lighting, surface colours and camera pose."""

from __future__ import annotations

import colorsys

import mujoco
import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import RandomizationConfig
from malibu_lab.robots.clumsy.sim.scene import FRONT_CAMERA, Scene, look_at_quat

KEY_LIGHT = "key_light"
SURFACES = ("table", "floor")


class VisualRandomizer:
    """
    Change how the workcell looks on every episode, without touching the task layout.

    The nominal values are captured once; every :meth:`apply` sets fresh values relative to
    them, so the changes never accumulate across episodes. The wrist camera is not moved:
    it is mounted on the hand.

    :ivar config: Randomisation ranges.
    """

    def __init__(self, scene: Scene, config: RandomizationConfig) -> None:
        """
        Record the scene's nominal lighting, surfaces and front camera.

        :param scene: The compiled scene to randomise; its model is modified in place.
        :param config: Randomisation ranges.
        """
        self.config = config
        model = scene.model
        self._light_id = model.light(KEY_LIGHT).id
        self._light_diffuse = model.light_diffuse[self._light_id].copy()
        self._light_dir = model.light_dir[self._light_id].copy()
        self._surface_ids = [model.geom(name).id for name in SURFACES]
        camera_names = {cam.name for cam in scene.config.cameras}
        self._camera_id = model.camera(FRONT_CAMERA).id if FRONT_CAMERA in camera_names else None
        self._camera_pos = np.asarray(scene.config.front_camera_pos, dtype=np.float64)
        self._camera_target = np.asarray(scene.config.front_camera_target, dtype=np.float64)

    def apply(self, model: mujoco.MjModel, rng: np.random.Generator) -> None:
        """
        Draw a new look for the scene.

        :param model: The model to modify; must belong to the scene given at construction.
        :param rng: Seeded generator that all randomness comes from.
        """
        cfg = self.config
        light = self._light_id
        model.light_diffuse[light] = self._light_diffuse * rng.uniform(*cfg.light_scale)
        model.light_dir[light] = _tilt(self._light_dir, cfg.light_tilt, rng)
        model.vis.headlight.ambient[:] = rng.uniform(*cfg.headlight_ambient)

        for geom_id in self._surface_ids:
            hue = rng.uniform(0.0, 1.0)
            saturation = rng.uniform(0.0, cfg.surface_max_saturation)
            value = rng.uniform(*cfg.surface_value)
            model.geom_rgba[geom_id, :3] = colorsys.hsv_to_rgb(hue, saturation, value)

        if self._camera_id is not None:
            pos = self._camera_pos + rng.uniform(-1, 1, 3) * cfg.camera_pos_jitter
            target = self._camera_target + rng.uniform(-1, 1, 3) * cfg.camera_target_jitter
            model.cam_pos[self._camera_id] = pos
            model.cam_quat[self._camera_id] = look_at_quat(pos, target)


def _tilt(
    direction: NDArray[np.float64], max_angle: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """
    Tilt a unit direction by a random angle up to ``max_angle`` in a random direction.

    :param direction: Unit vector to tilt, shape ``(3,)``.
    :param max_angle: Largest tilt in radians.
    :param rng: Seeded generator.

    :returns: The tilted unit vector, shape ``(3,)``.
    """
    axis = np.cross(direction, rng.normal(size=3))
    axis /= np.linalg.norm(axis)
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, axis, rng.uniform(0.0, max_angle))
    tilted = np.zeros(3)
    mujoco.mju_rotVecQuat(tilted, direction, quat)
    return tilted
