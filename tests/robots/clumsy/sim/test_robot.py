import mujoco
import numpy as np
import pytest

from malibu_lab.robots.clumsy.sim import ClumsyRobot, Scene


def _step(scene: Scene, data: mujoco.MjData, seconds: float) -> None:
    for _ in range(round(seconds / scene.model.opt.timestep)):
        mujoco.mj_step(scene.model, data)


def test_reset_home_sets_pose(robot: ClumsyRobot) -> None:
    np.testing.assert_allclose(robot.arm_qpos, ClumsyRobot.HOME_ARM_QPOS)
    assert robot.gripper_width == pytest.approx(ClumsyRobot.GRIPPER_MAX_WIDTH)


def test_home_pose_is_stable(scene: Scene, data: mujoco.MjData, robot: ClumsyRobot) -> None:
    tcp_start = robot.tcp_pos
    _step(scene, data, 1.0)
    assert np.abs(robot.arm_qpos - ClumsyRobot.HOME_ARM_QPOS).max() < 0.02
    assert np.linalg.norm(robot.tcp_pos - tcp_start) < 0.01


def test_tcp_is_above_table(scene: Scene, robot: ClumsyRobot) -> None:
    assert robot.tcp_pos[2] > scene.table_top_z + 0.2


def test_gripper_closes_and_opens(scene: Scene, data: mujoco.MjData, robot: ClumsyRobot) -> None:
    robot.set_gripper(0.0)
    _step(scene, data, 1.0)
    assert robot.gripper_width < 0.005
    robot.set_gripper(1.0)
    _step(scene, data, 1.0)
    assert robot.gripper_width > 0.075


def test_arm_tracks_joint_targets(scene: Scene, data: mujoco.MjData, robot: ClumsyRobot) -> None:
    target = ClumsyRobot.HOME_ARM_QPOS + np.array([0.3, -0.2, 0.1, 0.2, 0.0, -0.2, 0.3])
    robot.set_arm_targets(target)
    _step(scene, data, 2.0)
    assert np.abs(robot.arm_qpos - target).max() < 0.03


def test_set_arm_targets_clips_to_limits(data: mujoco.MjData, robot: ClumsyRobot) -> None:
    robot.set_arm_targets(np.full(7, 100.0))
    ctrl = data.ctrl[:7]
    np.testing.assert_allclose(ctrl, robot.arm_joint_limits[:, 1])


def test_set_arm_targets_rejects_wrong_shape(robot: ClumsyRobot) -> None:
    with pytest.raises(ValueError):
        robot.set_arm_targets(np.zeros(6))


def test_tcp_quat_is_unit(robot: ClumsyRobot) -> None:
    assert np.linalg.norm(robot.tcp_quat) == pytest.approx(1.0)


def test_set_arm_qpos_moves_tcp(scene: Scene, data: mujoco.MjData, robot: ClumsyRobot) -> None:
    tcp_home = robot.tcp_pos
    qpos = ClumsyRobot.HOME_ARM_QPOS.copy()
    qpos[0] += 0.5
    robot.set_arm_qpos(qpos)
    mujoco.mj_kinematics(scene.model, data)
    np.testing.assert_allclose(robot.arm_qpos, qpos)
    assert np.linalg.norm(robot.tcp_pos - tcp_home) > 0.1


def test_set_arm_qpos_rejects_wrong_shape(robot: ClumsyRobot) -> None:
    with pytest.raises(ValueError):
        robot.set_arm_qpos(np.zeros(6))


def test_jacobian_matches_finite_difference(
    scene: Scene, data: mujoco.MjData, robot: ClumsyRobot
) -> None:
    jacp, _ = robot.tcp_jacobian()
    assert jacp.shape == (3, 7)
    eps = 1e-6
    qpos0 = robot.arm_qpos
    tcp0 = robot.tcp_pos
    for j in range(ClumsyRobot.NUM_ARM_JOINTS):
        qpos = qpos0.copy()
        qpos[j] += eps
        robot.set_arm_qpos(qpos)
        mujoco.mj_kinematics(scene.model, data)
        np.testing.assert_allclose((robot.tcp_pos - tcp0) / eps, jacp[:, j], atol=1e-4)
