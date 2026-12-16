"""Recording-time action noise (DART): perturb what the robot executes, not the label."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ActionNoiseConfig


class ActionNoise:
    """
    Held Gaussian noise on the arm joint targets of an action; the gripper is left alone.

    Each episode draws its own noise level from ``[0, max_std]``. Noise comes in bursts:
    every window of ``hold_steps`` control steps is perturbed with probability
    ``active_fraction`` (one sample held for the whole window, so the arm visibly drifts
    instead of the motors smoothing the noise away) and left clean otherwise, so the arm
    recovers.

    :ivar config: Noise level and hold time.
    :ivar std: This episode's noise level in radians.
    """

    def __init__(self, config: ActionNoiseConfig, joint_limits: NDArray[np.float64]) -> None:
        """
        Set up the noise for an arm.

        :param config: Noise level and hold time.
        :param joint_limits: Arm joint limits, shape ``(num_joints, 2)``; noisy targets are
            clipped to them.
        """
        self.config = config
        self.std = 0.0
        self._lower, self._upper = np.asarray(joint_limits, dtype=np.float64).T
        self._offset = np.zeros(len(self._lower))
        self._steps_left = 0
        self._rng: np.random.Generator | None = None

    def reset(self, rng: np.random.Generator) -> None:
        """
        Start a new episode: draw its noise level.

        :param rng: The episode's seeded generator (e.g. ``env.np_random`` after ``reset``).
        """
        self._rng = rng
        self.std = float(rng.uniform(0.0, self.config.max_std))
        self._steps_left = 0

    def apply(self, action: NDArray[np.float32]) -> NDArray[np.float32]:
        """
        Return the action the robot should execute.

        :param action: The expert's clean action: joint targets followed by the gripper.

        :returns: A copy with noise on the joint targets, clipped to the joint limits.

        :raises RuntimeError: If :meth:`reset` has not been called yet.
        """
        if self._rng is None:
            raise RuntimeError("Call reset(rng) before apply()")
        if self._steps_left == 0:
            active = self._rng.uniform() < self.config.active_fraction
            scale = self.std if active else 0.0
            self._offset = self._rng.normal(0.0, scale, len(self._lower))
            self._steps_left = self.config.hold_steps
        self._steps_left -= 1
        noisy = np.array(action, dtype=np.float32)
        num_joints = len(self._lower)
        joints = noisy[:num_joints] + self._offset
        noisy[:num_joints] = np.clip(joints, self._lower, self._upper)
        return noisy
