"""
Damped-least-squares inverse kinematics for the Panda.

Background (frames, the Jacobian, damping, null space) is in ``control/README.md``.
"""

from __future__ import annotations

import mujoco
import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import IKConfig
from malibu_lab.robots.clumsy.control.base import Controller
from malibu_lab.robots.clumsy.sim.robot import ClumsyRobot

_HOME_TCP_ROTMAT = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
"""TCP orientation at the home pose: fingers point down, and open along world x."""


def top_down_quat(yaw: float) -> NDArray[np.float64]:
    """
    Return a TCP orientation with the fingers pointing straight down.

    :param yaw: Rotation about the world z-axis (within the x-y plane) in radians. ``0`` is the home
        orientation, where the fingers open and close along world x.

    :returns: The orientation as a quaternion ``(w, x, y, z)``.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (rot_z @ _HOME_TCP_ROTMAT).ravel())
    return quat


class DifferentialIKController(Controller):
    """
    Iterative IK: repeatedly step the joints along the damped pseudo-inverse of the Jacobian.

    Each iteration takes the step ``J^T (J J^T + lambda^2 I)^-1 e`` toward the target pose,
    plus a pull toward the home posture projected into the Jacobian's null space, so the
    redundant 7th degree of freedom settles consistently without moving the hand. The solve
    runs on a private copy of the simulation state, so the live simulation is never touched.

    :ivar config: Solver settings.
    """

    def __init__(self, robot: ClumsyRobot, config: IKConfig) -> None:
        """
        Set up the solver for a robot.

        :param robot: The live robot; only its current joint angles are read (as warm start).
        :param config: Solver settings.
        """
        self.config = config
        self._robot = robot
        self._model = robot.model
        self._scratch_data = mujoco.MjData(robot.model)
        self._scratch = ClumsyRobot(robot.model, self._scratch_data)
        self._lower, self._upper = robot.arm_joint_limits.T

    def solve(
        self, target_pos: NDArray[np.float64], target_quat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Compute joint angles that place the TCP at the requested pose.

        Starts from the live robot's current joint angles and stops when both errors are
        within tolerance or after ``max_iters`` iterations, returning the best effort.

        :param target_pos: Desired TCP world position, shape ``(3,)``.
        :param target_quat: Desired TCP world orientation as a quaternion ``(w, x, y, z)``.

        :returns: Arm joint targets, shape ``(7,)``, within the joint limits.
        """
        cfg = self.config
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_quat = np.asarray(target_quat, dtype=np.float64)
        target_quat = target_quat / np.linalg.norm(target_quat)
        damping = cfg.damping**2 * np.eye(6)
        qpos = self._robot.arm_qpos

        for _ in range(cfg.max_iters):
            self._scratch.set_arm_qpos(qpos)
            mujoco.mj_kinematics(self._model, self._scratch_data)
            mujoco.mj_comPos(self._model, self._scratch_data)

            error = self._pose_error(target_pos, target_quat)
            if (
                np.linalg.norm(error[:3]) < cfg.pos_tolerance
                and np.linalg.norm(error[3:]) < cfg.rot_tolerance
            ):
                break

            jac = np.vstack(self._scratch.tcp_jacobian())
            damped_pinv = jac.T @ np.linalg.solve(jac @ jac.T + damping, np.eye(6))
            # The projector needs the exact pseudo-inverse: with the damped psuedo-inverse,
            # J @ N != 0, the posture pull leaks into the hand, stalling the solve
            # millimetres short.
            nullspace = np.eye(ClumsyRobot.NUM_ARM_JOINTS) - np.linalg.pinv(jac) @ jac
            step = damped_pinv @ error + nullspace @ (
                cfg.nullspace_gain * (ClumsyRobot.HOME_ARM_QPOS - qpos)
            )

            largest = np.abs(step).max()
            if largest > cfg.max_step:
                step *= cfg.max_step / largest
            qpos = np.clip(qpos + step, self._lower, self._upper)

        return qpos

    def _pose_error(
        self, target_pos: NDArray[np.float64], target_quat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Compute the 6-D error between the target and the scratch TCP pose.

        :param target_pos: Desired TCP world position, shape ``(3,)``.
        :param target_quat: Desired TCP world orientation ``(w, x, y, z)``.

        :returns: ``[position error, rotation error]`` in the world frame, shape ``(6,)``;
            the rotation part is an axis-angle vector.
        """
        rot_local = np.zeros(3)
        mujoco.mju_subQuat(rot_local, target_quat, self._scratch.tcp_quat)
        rot_world = self._scratch.tcp_rotmat @ rot_local
        return np.concatenate([target_pos - self._scratch.tcp_pos, rot_world])
