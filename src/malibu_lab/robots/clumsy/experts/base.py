"""Abstract interface shared by all scripted experts."""

from __future__ import annotations

from abc import ABC, abstractmethod

from malibu_lab.robots.clumsy.envs.clumsy_env import Action


class Expert(ABC):
    """
    A scripted policy that solves the task using privileged simulator state.

    Experts read exact object poses from the simulation instead of the camera images,
    so their actions can serve as demonstration labels for a learned policy.
    """

    @abstractmethod
    def reset(self) -> None:
        """Plan the episode from the current scene; call right after ``env.reset()``."""

    @abstractmethod
    def act(self) -> Action:
        """
        Compute the next action for the environment.

        :returns: An action for ``env.step``, shape ``(8,)``, dtype ``float32``.
        """
