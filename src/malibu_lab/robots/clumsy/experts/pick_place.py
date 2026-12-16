"""Scripted expert for the pick-and-place task: a state machine over hand waypoints."""

from __future__ import annotations

from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ExpertConfig
from malibu_lab.robots.clumsy.control import DifferentialIKController, top_down_quat
from malibu_lab.robots.clumsy.envs.clumsy_env import Action, ClumsyEnv
from malibu_lab.robots.clumsy.experts.base import Expert


class Phase(Enum):
    """Stages of a pick-and-place episode, in execution order."""

    APPROACH = auto()
    DESCEND = auto()
    GRASP = auto()
    LIFT = auto()
    TRANSPORT = auto()
    LOWER = auto()
    RELEASE = auto()
    RETREAT = auto()
    DONE = auto()


_ORDER = list(Phase)
_GRIPPER_CLOSED = {Phase.GRASP, Phase.LIFT, Phase.TRANSPORT, Phase.LOWER}
_FINE = {Phase.DESCEND, Phase.LIFT, Phase.LOWER}
_TRANSIT = {Phase.APPROACH, Phase.TRANSPORT, Phase.RETREAT}


def _fold_yaw(yaw: float) -> float:
    """
    Map a cube's yaw into ``[-pi/4, pi/4)``; a cube looks the same every 90 degrees.

    :param yaw: Yaw angle in radians.

    :returns: The equivalent yaw closest to zero.
    """
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


class PickPlaceExpert(Expert):
    """
    Pick up the instructed cube and drop it into the box.

    Each :meth:`act` moves a commanded hand point toward the current phase's waypoint at
    a bounded speed, solves inverse kinematics for it with the fingers pointing down and
    aligned to the cube, and returns the joint targets plus the gripper command. Moving
    phases end when the hand reaches the waypoint; grasp and release end after a fixed
    number of steps.

    :ivar env: The environment being controlled.
    :ivar config: Waypoint heights, speeds and timings.
    :ivar phase: The current stage of the episode.
    """

    def __init__(self, env: ClumsyEnv, config: ExpertConfig) -> None:
        """
        Create the expert for an environment.

        :param env: The environment to control; :meth:`reset` reads its scene.
        :param config: Waypoint heights, speeds and timings.
        """
        self.env = env
        self.config = config
        self.phase = Phase.DONE
        self._ik = DifferentialIKController(env.robot, env.config.ik)
        self._waypoints: dict[Phase, NDArray[np.float64]] = {}
        self._commanded = np.zeros(3)
        self._approach_start = np.zeros(3)
        self._start_yaw = 0.0
        self._yaw = 0.0
        self._wait = 0

    def reset(self) -> None:
        """Plan the waypoints from the target cube and box poses; call after ``env.reset()``."""
        cfg = self.config
        data = self.env.data
        target = self.env.task.target_object
        grasp = data.body(target).xpos.copy()
        box_xy = data.body(self.env.scene.container_name).xpos[:2].copy()
        w, _, _, z = data.body(target).xquat
        self._yaw = _fold_yaw(2 * np.arctan2(z, w))

        up = np.array([0.0, 0.0, 1.0])
        carry = np.array([box_xy[0], box_xy[1], grasp[2] + cfg.lift_height])
        release = np.array([box_xy[0], box_xy[1], grasp[2] + cfg.release_height])
        self._waypoints = {
            Phase.APPROACH: grasp + cfg.approach_height * up,
            Phase.DESCEND: grasp,
            Phase.GRASP: grasp,
            Phase.LIFT: grasp + cfg.lift_height * up,
            Phase.TRANSPORT: carry,
            Phase.LOWER: release,
            Phase.RELEASE: release,
            Phase.RETREAT: carry,
            Phase.DONE: carry,
        }

        robot = self.env.robot
        self._commanded = robot.tcp_pos
        self._approach_start = self._commanded.copy()
        rot = robot.tcp_rotmat
        self._start_yaw = float(np.arctan2(rot[1, 1], rot[0, 1]))
        self.phase = Phase.APPROACH
        self._wait = 0

    def act(self) -> Action:
        """
        Advance the state machine by one control step.

        :returns: Joint targets followed by the gripper opening, shape ``(8,)``.
        """
        if self._phase_finished():
            self.phase = _ORDER[_ORDER.index(self.phase) + 1]
            self._wait = 0

        goal = self._waypoints[self.phase]
        if self.phase in _FINE or self.phase in _TRANSIT:
            speed = self.config.fine_speed if self.phase in _FINE else self.config.transit_speed
            self._commanded = self._move_toward(goal, speed / self.env.config.sim.control_hz)
        else:
            self._wait += 1

        qpos = self._ik.solve(self._commanded, top_down_quat(self._current_yaw()))
        gripper = 0.0 if self.phase in _GRIPPER_CLOSED else 1.0
        return np.append(qpos, gripper).astype(np.float32)

    def _phase_finished(self) -> bool:
        """
        Check whether the current phase has achieved its goal.

        :returns: ``True`` if the state machine should move on to the next phase.
        """
        if self.phase is Phase.DONE:
            return False
        if self.phase is Phase.GRASP:
            return self._wait >= self.config.grasp_steps
        if self.phase is Phase.RELEASE:
            return self._wait >= self.config.release_steps
        goal = self._waypoints[self.phase]
        reached = np.linalg.norm(self.env.robot.tcp_pos - goal) < self.config.position_tolerance
        return bool(np.array_equal(self._commanded, goal) and reached)

    def _move_toward(self, goal: NDArray[np.float64], max_step: float) -> NDArray[np.float64]:
        """
        Step the commanded hand point toward a goal along a straight line.

        :param goal: Waypoint to move toward, shape ``(3,)``.
        :param max_step: Largest distance to move in this step, in metres.

        :returns: The new commanded point; exactly ``goal`` once within ``max_step``.
        """
        delta = goal - self._commanded
        distance = float(np.linalg.norm(delta))
        if distance <= max_step:
            return goal.copy()
        return self._commanded + delta * (max_step / distance)

    def _current_yaw(self) -> float:
        """
        Return the wrist yaw to command; it turns gradually during the approach.

        :returns: Yaw in radians, interpolated by approach progress, else the cube's yaw.
        """
        if self.phase is not Phase.APPROACH:
            return self._yaw
        goal = self._waypoints[Phase.APPROACH]
        total = float(np.linalg.norm(goal - self._approach_start))
        remaining = float(np.linalg.norm(goal - self._commanded))
        progress = 1.0 if total == 0.0 else 1.0 - remaining / total
        return self._start_yaw + progress * (self._yaw - self._start_yaw)
