"""
Write demonstrations in the LeRobot dataset format.

Requires the ``vla`` extra (installed by ``make setup``), which provides LeRobot and PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from malibu_lab.robots.clumsy.config import DatasetConfig
from malibu_lab.robots.clumsy.data.base import DatasetWriter
from malibu_lab.robots.clumsy.envs.clumsy_env import Action, ClumsyEnv, Observation
from malibu_lab.robots.clumsy.sim.robot import ClumsyRobot

_JOINTS = [f"joint{i}" for i in range(1, ClumsyRobot.NUM_ARM_JOINTS + 1)]
STATE_NAMES = [*_JOINTS, "gripper_width"]
ACTION_NAMES = [*_JOINTS, "gripper"]
ROBOT_TYPE = "panda"


def image_key(camera: str) -> str:
    """
    Return the dataset feature name of a camera stream.

    :param camera: Camera name as in the scene configuration, e.g. ``"front"``.

    :returns: The LeRobot feature key, e.g. ``"observation.images.front"``.
    """
    return f"observation.images.{camera}"


def features_for(env: ClumsyEnv, use_videos: bool) -> dict[str, dict[str, Any]]:
    """
    Describe one dataset frame (keys, dtypes, shapes) for an environment.

    :param env: The environment whose cameras, state and action are recorded.
    :param use_videos: Store camera streams as videos instead of individual images.

    :returns: LeRobot feature specifications keyed by feature name.
    """
    image_dtype = "video" if use_videos else "image"
    features: dict[str, dict[str, Any]] = {
        image_key(cam.name): {
            "dtype": image_dtype,
            "shape": (cam.height, cam.width, 3),
            "names": ["height", "width", "channels"],
        }
        for cam in env.config.scene.cameras
    }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": (len(STATE_NAMES),),
        "names": STATE_NAMES,
    }
    features["action"] = {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES}
    return features


class LeRobotDatasetWriter(DatasetWriter):
    """
    Record :class:`~malibu_lab.robots.clumsy.envs.ClumsyEnv` episodes into a new LeRobot dataset.

    Each frame stores every camera image, the robot state, the action and the instruction
    (as LeRobot's ``task``). The frame rate is the environment's control rate.

    :ivar root: Directory the dataset is written to.
    :ivar features: The LeRobot feature specification of one frame.
    """

    def __init__(
        self,
        env: ClumsyEnv,
        root: str | Path,
        config: DatasetConfig,
        parallel_encoding: bool = True,
    ) -> None:
        """
        Create an empty dataset.

        :param env: The environment being recorded; defines cameras, fps and shapes.
        :param root: Directory for the new dataset; must not exist yet.
        :param config: Dataset name and video settings.
        :param parallel_encoding: Encode an episode's camera videos in parallel helper
            processes; turn off when several writers already run in parallel.
        """
        self.root = Path(root)
        self._parallel_encoding = parallel_encoding
        self.features = features_for(env, config.use_videos)
        self._dataset = LeRobotDataset.create(
            repo_id=config.repo_id,
            fps=round(env.config.sim.control_hz),
            features=self.features,
            root=self.root,
            robot_type=ROBOT_TYPE,
            use_videos=config.use_videos,
            vcodec=config.vcodec,
        )
        self._buffered = 0
        self._finalized = False

    def add_frame(self, observation: Observation, action: Action, instruction: str) -> None:
        """
        Buffer one frame of the current episode.

        :param observation: The observation the action was chosen from.
        :param action: The action taken from that observation.
        :param instruction: The episode's language instruction.
        """
        frame: dict[str, Any] = {
            image_key(name): image for name, image in observation["images"].items()
        }
        frame["observation.state"] = np.asarray(observation["state"], dtype=np.float32)
        frame["action"] = np.asarray(action, dtype=np.float32)
        frame["task"] = instruction
        self._dataset.add_frame(frame)
        self._buffered += 1

    def save_episode(self) -> None:
        """Write the buffered frames as a new episode (encodes its videos)."""
        self._dataset.save_episode(parallel_encoding=self._parallel_encoding)
        self._buffered = 0

    def discard_episode(self) -> None:
        """Drop the buffered frames, including their temporary images."""
        self._dataset.clear_episode_buffer()
        self._buffered = 0

    def finalize(self) -> None:
        """Drop any unsaved frames and close the dataset files; safe to call twice."""
        if self._finalized:
            return
        if self._buffered:
            self.discard_episode()
        self._dataset.finalize()
        self._finalized = True
