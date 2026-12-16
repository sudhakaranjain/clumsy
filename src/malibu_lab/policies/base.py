"""Interface every trainable policy implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, Self

import torch
from torch import Tensor, nn


class Batch(Protocol):
    """A model-ready training batch that can move between devices."""

    def to(self, device: torch.device) -> Self:
        """
        Return a copy whose tensors live on ``device``.

        :param device: Target device.

        :returns: The moved batch.
        """
        ...


class Policy[BatchT: Batch](nn.Module, ABC):
    """A network that maps observations and an instruction to actions, trained from batches."""

    @abstractmethod
    def compute_loss(self, batch: BatchT) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Compute the training loss of one batch.

        :param batch: Model-ready inputs and targets.

        :returns: The scalar loss to minimise, and detached scalar metrics to log.
        """
