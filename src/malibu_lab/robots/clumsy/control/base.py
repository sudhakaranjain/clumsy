"""Abstract interface shared by all arm controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class Controller(ABC):
    """Turns a desired tool-centre-point (TCP) pose into arm joint targets."""

    @abstractmethod
    def solve(
        self, target_pos: NDArray[np.float64], target_quat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Compute joint angles that place the TCP at the requested pose.

        :param target_pos: Desired TCP world position, shape ``(3,)``.
        :param target_quat: Desired TCP world orientation as a quaternion ``(w, x, y, z)``.

        :returns: Arm joint targets, shape ``(7,)``, within the joint limits.
        """
