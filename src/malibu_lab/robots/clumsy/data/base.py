"""Abstract interface shared by all dataset writers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from malibu_lab.robots.clumsy.envs.clumsy_env import Action, Observation


class DatasetWriter(ABC):
    """
    Stores demonstration episodes frame by frame.

    Frames are buffered until :meth:`save_episode` (keep) or :meth:`discard_episode`
    (drop). :meth:`finalize` must run once at the end; using the writer as a context
    manager guarantees that, even if recording fails part-way.
    """

    @abstractmethod
    def add_frame(self, observation: Observation, action: Action, instruction: str) -> None:
        """
        Buffer one frame of the current episode.

        :param observation: The observation the action was chosen from.
        :param action: The action taken from that observation.
        :param instruction: The episode's language instruction.
        """

    @abstractmethod
    def save_episode(self) -> None:
        """Write the buffered frames as a new episode."""

    @abstractmethod
    def discard_episode(self) -> None:
        """Drop the buffered frames without writing them."""

    @abstractmethod
    def finalize(self) -> None:
        """Flush everything to disk; the dataset is only complete after this."""

    def __enter__(self) -> Self:
        """
        Use the writer in a ``with`` block.

        :returns: The writer itself.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Finalize the dataset when the ``with`` block ends, also on errors.

        :param exc_type: Type of the exception raised in the block, if any.
        :param exc: The exception raised in the block, if any.
        :param traceback: Its traceback, if any.
        """
        self.finalize()
