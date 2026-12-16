"""High-level interface to Clumsy, a simulated Franka Panda arm."""

from __future__ import annotations

import mujoco
import numpy as np
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.sim.scene import ROBOT_PREFIX, TCP_SITE


class ClumsyRobot:
    """
    Read state from and send commands to Clumsy, a Franka Panda arm, inside a compiled scene.

    The Menagerie Panda uses position actuators: ``actuator1..7`` track joint
    angle targets and ``actuator8`` drives both fingers through a tendon, mapping
    ``0 -> closed`` and ``255 -> fully open``.

    :ivar model: The MuJoCo model containing the robot.
    :ivar data: The MuJoCo data the robot reads from and writes to.
    :ivar tcp_site_id: Site id of the tool-centre point.
    :ivar arm_joint_limits: Joint limits of the arm, shape ``(7, 2)``.
    """

    NUM_ARM_JOINTS = 7
    HOME_ARM_QPOS: NDArray[np.float64] = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
    GRIPPER_CTRL_OPEN = 255.0
    GRIPPER_MAX_WIDTH = 0.08
    """Distance between the fingers when fully open, in metres."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """
        Resolve joint, actuator and site indices for the robot.

        :param model: The compiled MuJoCo model (must contain the prefixed Panda).
        :param data: The MuJoCo data associated with ``model``.
        """
        self.model = model
        self.data = data
        arm_joint_ids = [
            model.joint(f"{ROBOT_PREFIX}joint{i}").id for i in range(1, self.NUM_ARM_JOINTS + 1)
        ]
        finger_joint_ids = [model.joint(f"{ROBOT_PREFIX}finger_joint{i}").id for i in (1, 2)]
        self._arm_qpos_adr = model.jnt_qposadr[arm_joint_ids]
        self._arm_dof_adr = model.jnt_dofadr[arm_joint_ids]
        self._finger_qpos_adr = model.jnt_qposadr[finger_joint_ids]
        self._arm_act_ids = np.array(
            [model.actuator(f"{ROBOT_PREFIX}actuator{i}").id for i in range(1, 8)]
        )
        self._gripper_act_id = model.actuator(f"{ROBOT_PREFIX}actuator8").id
        self.tcp_site_id = model.site(TCP_SITE).id
        self.arm_joint_limits = model.jnt_range[arm_joint_ids].copy()

    @property
    def arm_qpos(self) -> NDArray[np.float64]:
        """Current arm joint angles, shape ``(7,)``."""
        return np.array(self.data.qpos[self._arm_qpos_adr], dtype=np.float64)

    @property
    def gripper_width(self) -> float:
        """Current distance between the two fingers in metres."""
        return float(self.data.qpos[self._finger_qpos_adr].sum())

    @property
    def tcp_pos(self) -> NDArray[np.float64]:
        """World position of the tool-centre point, shape ``(3,)``."""
        return np.array(self.data.site_xpos[self.tcp_site_id], dtype=np.float64)

    @property
    def tcp_rotmat(self) -> NDArray[np.float64]:
        """World orientation of the tool-centre point as a 3x3 rotation matrix."""
        return np.array(self.data.site_xmat[self.tcp_site_id], dtype=np.float64).reshape(3, 3)

    @property
    def tcp_quat(self) -> NDArray[np.float64]:
        """World orientation of the tool-centre point as a quaternion ``(w, x, y, z)``."""
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.tcp_site_id])
        return quat

    def reset_home(self, gripper_open: bool = True) -> None:
        """
        Teleport the arm to its home pose and set matching actuator targets.

        :param gripper_open: Whether the fingers start open.
        """
        self.set_arm_qpos(self.HOME_ARM_QPOS)
        self.data.qvel[self._arm_dof_adr] = 0.0
        finger = self.GRIPPER_MAX_WIDTH / 2 if gripper_open else 0.0
        self.data.qpos[self._finger_qpos_adr] = finger
        self.set_arm_targets(self.HOME_ARM_QPOS)
        self.set_gripper(1.0 if gripper_open else 0.0)
        mujoco.mj_forward(self.model, self.data)

    def set_arm_qpos(self, qpos: NDArray[np.float64]) -> None:
        """
        Overwrite the arm joint angles directly, without physics.

        In RL analogy this edits the environment *state* (like ``reset()``); contrast with
        :meth:`set_arm_targets`, which issues an *action*.

        Derived quantities such as :attr:`tcp_pos` are stale until the caller runs
        :func:`mujoco.mj_kinematics` (or :func:`mujoco.mj_forward`).

        :param qpos: Joint angles, shape ``(7,)``.

        :raises ValueError: If ``qpos`` does not have 7 elements.
        """
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.shape != (self.NUM_ARM_JOINTS,):
            raise ValueError(f"Expected {self.NUM_ARM_JOINTS} joint angles, got {qpos.shape}")
        self.data.qpos[self._arm_qpos_adr] = qpos

    def set_arm_targets(self, qpos: NDArray[np.float64]) -> None:
        """
        Command joint-angle targets for the arm, clipped to joint limits.

        In RL analogy this is the *action*: position servos pull the joints toward the targets
        over subsequent :func:`mujoco.mj_step` calls, subject to gravity, contacts and torque
        limits. Nothing moves until the simulation is stepped.

        :param qpos: Desired joint angles, shape ``(7,)``.

        :raises ValueError: If ``qpos`` does not have 7 elements.
        """
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.shape != (self.NUM_ARM_JOINTS,):
            raise ValueError(f"Expected {self.NUM_ARM_JOINTS} joint targets, got {qpos.shape}")
        lo, hi = self.arm_joint_limits.T
        self.data.ctrl[self._arm_act_ids] = np.clip(qpos, lo, hi)

    def set_gripper(self, opening: float) -> None:
        """
        Command the gripper opening.

        :param opening: Fraction in ``[0, 1]``: 0 is fully closed, 1 fully open.
            Values outside the range are clipped.
        """
        opening = float(np.clip(opening, 0.0, 1.0))
        self.data.ctrl[self._gripper_act_id] = opening * self.GRIPPER_CTRL_OPEN

    def tcp_jacobian(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute the TCP Jacobian restricted to the arm joints.

        :returns: Tuple ``(jacp, jacr)`` of translational and rotational Jacobians,
            each of shape ``(3, 7)``.
        """
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp_site_id)
        return jacp[:, self._arm_dof_adr], jacr[:, self._arm_dof_adr]
