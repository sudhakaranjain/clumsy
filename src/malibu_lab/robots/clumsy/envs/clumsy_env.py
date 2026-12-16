"""Gymnasium environment around the Clumsy workcell."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ClumsyConfig
from malibu_lab.robots.clumsy.randomization import VisualRandomizer
from malibu_lab.robots.clumsy.sim.robot import ClumsyRobot
from malibu_lab.robots.clumsy.sim.scene import Scene, SceneBuilder
from malibu_lab.robots.clumsy.tasks import PickPlaceTask

Observation = dict[str, Any]
Action = NDArray[np.float32]


class ClumsyEnv(gym.Env[Observation, Action]):
    """
    The Panda workcell as a Gymnasium environment.

    **Action** (``Box(8,)``): seven absolute arm joint-angle targets in radians
    (clipped to the joint limits) followed by the gripper opening in ``[0, 1]``
    (0 closed, 1 open). Each action is held for ``sim.n_substeps`` physics steps.

    **Observation** (``Dict``): ``"images"`` maps each configured camera name to an
    ``(H, W, 3)`` ``uint8`` RGB image; ``"state"`` holds the seven arm joint angles
    followed by the gripper width in metres.

    The episode's language instruction is returned in ``info["instruction"]``. The
    reward is 1 on the step the task succeeds, which also terminates the episode;
    episodes are truncated after ``task.episode_seconds``.

    The environment builds and owns its scene, so the task may mutate the model.

    :ivar config: The configuration the environment was built from.
    :ivar scene: The compiled scene.
    :ivar data: The simulation state.
    :ivar robot: Interface to the arm.
    :ivar task: The task defining resets, instructions and success.
    :ivar randomizer: Visual domain randomisation applied on reset, or ``None`` when disabled.
    :ivar max_episode_steps: Number of steps after which an episode is truncated.
    """

    def __init__(self, config: ClumsyConfig | None = None) -> None:
        """
        Build the scene, robot, task, renderers and spaces.

        :param config: Configuration; defaults to
            :class:`~malibu_lab.robots.clumsy.config.ClumsyConfig`.
        """
        self.config = config or ClumsyConfig()

        self.scene = SceneBuilder(self.config.scene, self.config.sim).build()
        self.data = mujoco.MjData(self.scene.model)
        self.robot = ClumsyRobot(self.scene.model, self.data)
        self.task = PickPlaceTask(self.scene, self.config.task)
        self.randomizer = (
            VisualRandomizer(self.scene, self.config.randomization)
            if self.config.randomization.enabled
            else None
        )
        self.max_episode_steps = round(
            self.config.task.episode_seconds * self.config.sim.control_hz
        )

        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        for cam in self.config.scene.cameras:
            size = (cam.height, cam.width)
            if size not in self._renderers:
                self._renderers[size] = mujoco.Renderer(self.scene.model, *size)

        lo, hi = self.robot.arm_joint_limits.T
        self._action_low = np.append(lo, 0.0)
        self._action_high = np.append(hi, 1.0)
        self.action_space = spaces.Box(
            low=self._action_low.astype(np.float32),
            high=self._action_high.astype(np.float32),
            dtype=np.float32,
        )
        images: dict[str, spaces.Space[Any]] = {
            cam.name: spaces.Box(0, 255, shape=(cam.height, cam.width, 3), dtype=np.uint8)
            for cam in self.config.scene.cameras
        }
        # Unbounded: joints can slightly overshoot their limits under contact.
        state = spaces.Box(
            -np.inf, np.inf, shape=(ClumsyRobot.NUM_ARM_JOINTS + 1,), dtype=np.float32
        )
        self.observation_space = spaces.Dict({"images": spaces.Dict(images), "state": state})

        self._steps = 0
        self._instruction = ""

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """
        Start a new episode: home the arm, let the task lay out the scene, randomise its look.

        :param seed: Seed for the environment's generator (``self.np_random``).
        :param options: Unused.

        :returns: The first observation and an info dict with ``instruction`` plus the
            task's :meth:`~malibu_lab.robots.clumsy.tasks.Task.info`.
        """
        super().reset(seed=seed)
        model = self.scene.model
        mujoco.mj_resetData(model, self.data)
        self.robot.reset_home()
        self._instruction = self.task.reset(model, self.data, self.np_random)
        if self.randomizer is not None:
            self.randomizer.apply(model, self.np_random)
        mujoco.mj_forward(model, self.data)
        self._steps = 0
        return self._observation(), {"instruction": self._instruction, **self.task.info()}

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """
        Apply one action and advance the simulation by one control period.

        :param action: Joint targets and gripper opening, shape ``(8,)``.

        :returns: ``(observation, reward, terminated, truncated, info)``; ``info`` holds
            ``instruction`` and ``is_success``.
        """
        act = np.clip(np.asarray(action, dtype=np.float64), self._action_low, self._action_high)
        self.robot.set_arm_targets(act[: ClumsyRobot.NUM_ARM_JOINTS])
        self.robot.set_gripper(float(act[-1]))
        mujoco.mj_step(self.scene.model, self.data, nstep=self.config.sim.n_substeps)
        self._steps += 1

        success = self.task.is_success(self.scene.model, self.data)
        truncated = not success and self._steps >= self.max_episode_steps
        info = {"instruction": self._instruction, "is_success": success}
        return self._observation(), float(success), success, truncated, info

    def close(self) -> None:
        """Release the offscreen renderers."""
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    def _observation(self) -> Observation:
        """
        Collect camera images and proprioceptive state.

        :returns: The observation dict matching :attr:`observation_space`.
        """
        images = {cam.name: self._render_camera(cam.name) for cam in self.config.scene.cameras}
        state = np.append(self.robot.arm_qpos, self.robot.gripper_width).astype(np.float32)
        return {"images": images, "state": state}

    def _render_camera(self, name: str) -> NDArray[np.uint8]:
        """
        Render one configured camera.

        :param name: Camera name as in :class:`~malibu_lab.robots.clumsy.config.CameraConfig`.

        :returns: An ``(H, W, 3)`` RGB image.
        """
        cam = next(c for c in self.config.scene.cameras if c.name == name)
        renderer = self._renderers[(cam.height, cam.width)]
        renderer.update_scene(self.data, camera=Scene.model_camera_name(name))
        return np.asarray(renderer.render(), dtype=np.uint8)
