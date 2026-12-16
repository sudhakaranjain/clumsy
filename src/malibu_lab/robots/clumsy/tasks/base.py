"""Abstract interface shared by all Clumsy tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import mujoco
import numpy as np


class Task(ABC):
    """
    A language-conditioned task: how episodes start and when they succeed.

    A task arranges the scene at the start of an episode (and may modify the model,
    e.g. object colours), produces the natural-language instruction for that
    episode, and judges success from the simulation state.
    """

    @abstractmethod
    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> str:
        """
        Randomise the scene for a new episode.

        Implementations write object poses into ``data`` and may change ``model``;
        the caller runs :func:`mujoco.mj_forward` afterwards.

        :param model: The environment's model.
        :param data: The environment's data, already reset.
        :param rng: Seeded generator that all randomness must come from.

        :returns: The instruction for this episode.
        """

    @abstractmethod
    def is_success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """
        Judge whether the task is accomplished in the current state.

        :param model: The environment's model.
        :param data: The environment's data.

        :returns: ``True`` if the task is complete.
        """

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """
        Describe the current episode for experts and logging.

        :returns: Task-specific episode details, e.g. the target object's name.
        """
