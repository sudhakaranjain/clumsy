import mujoco
import numpy as np
import pytest
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ClumsyConfig, IKConfig
from malibu_lab.robots.clumsy.control import DifferentialIKController, top_down_quat
from malibu_lab.robots.clumsy.envs import ClumsyEnv
from malibu_lab.robots.clumsy.sim import ClumsyRobot, Scene, SceneBuilder
from malibu_lab.robots.clumsy.tasks import PickPlaceTask

POS_TOL = 2e-3
ROT_TOL = 2e-2


class ForwardKinematics:
    """Pose of the TCP and elbow for given joint angles, on its own MjData."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.robot = ClumsyRobot(model, self.data)

    def __call__(self, qpos: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        self.robot.set_arm_qpos(qpos)
        mujoco.mj_kinematics(self.model, self.data)
        elbow = self.data.body("panda/link4").xpos.copy()
        return self.robot.tcp_pos, self.robot.tcp_quat, elbow


def pose_error(
    fk: ForwardKinematics,
    qpos: NDArray[np.float64],
    pos: NDArray[np.float64],
    quat: NDArray[np.float64],
) -> tuple[float, float]:
    reached_pos, reached_quat, _ = fk(qpos)
    rot = np.zeros(3)
    mujoco.mju_subQuat(rot, quat, reached_quat)
    return float(np.linalg.norm(reached_pos - pos)), float(np.linalg.norm(rot))


def cube_yaw(data: mujoco.MjData, body: str) -> float:
    w, _, _, z = data.body(body).xquat
    return float(2 * np.arctan2(z, w))


@pytest.fixture
def ik(robot: ClumsyRobot) -> DifferentialIKController:
    return DifferentialIKController(robot, IKConfig())


@pytest.fixture
def fk(scene: Scene) -> ForwardKinematics:
    return ForwardKinematics(scene.model)


@pytest.fixture(scope="module")
def task_scene(config: ClumsyConfig) -> Scene:
    # The task mutates the model, so it gets its own scene instead of the shared one.
    return SceneBuilder(config.scene, config.sim).build()


def test_top_down_quat_points_fingers_down() -> None:
    for yaw in (-0.7, 0.0, 0.4):
        rotmat = np.zeros(9)
        mujoco.mju_quat2Mat(rotmat, top_down_quat(yaw))
        rotmat = rotmat.reshape(3, 3)
        np.testing.assert_allclose(rotmat[:, 2], [0.0, 0.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(rotmat[:, 1], [np.cos(yaw), np.sin(yaw), 0.0], atol=1e-9)


def test_top_down_quat_zero_is_home_orientation(robot: ClumsyRobot) -> None:
    np.testing.assert_allclose(np.abs(top_down_quat(0.0)), np.abs(robot.tcp_quat), atol=1e-4)


def test_home_pose_is_a_fixed_point(robot: ClumsyRobot, ik: DifferentialIKController) -> None:
    solution = ik.solve(robot.tcp_pos, robot.tcp_quat)
    np.testing.assert_allclose(solution, ClumsyRobot.HOME_ARM_QPOS, atol=1e-6)


def test_reaches_poses_of_known_joint_angles(
    robot: ClumsyRobot, ik: DifferentialIKController, fk: ForwardKinematics
) -> None:
    rng = np.random.default_rng(0)
    lower, upper = robot.arm_joint_limits.T
    for _ in range(30):
        known = np.clip(ClumsyRobot.HOME_ARM_QPOS + rng.uniform(-0.6, 0.6, 7), lower, upper)
        pos, quat, _ = fk(known)
        pos_err, rot_err = pose_error(fk, ik.solve(pos, quat), pos, quat)
        assert pos_err < POS_TOL
        assert rot_err < ROT_TOL


@pytest.mark.parametrize("seed", range(5))
def test_reaches_pick_and_place_poses(config: ClumsyConfig, task_scene: Scene, seed: int) -> None:
    model = task_scene.model
    data = mujoco.MjData(model)
    robot = ClumsyRobot(model, data)
    robot.reset_home()
    task = PickPlaceTask(task_scene, config.task)
    task.reset(model, data, np.random.default_rng(seed))
    mujoco.mj_forward(model, data)
    ik = DifferentialIKController(robot, config.ik)
    fk = ForwardKinematics(model)

    target = task.info()["target_object"]
    cube = data.body(target).xpos.copy()
    box = data.body(task_scene.container_name).xpos.copy()
    quat = top_down_quat(cube_yaw(data, target))
    up = np.array([0.0, 0.0, 1.0])
    for pos in (cube + 0.1 * up, cube, box + 0.15 * up):
        pos_err, rot_err = pose_error(fk, ik.solve(pos, quat), pos, quat)
        assert pos_err < POS_TOL
        assert rot_err < ROT_TOL


def test_solution_respects_limits_and_leaves_live_state_alone(
    data: mujoco.MjData, robot: ClumsyRobot, ik: DifferentialIKController
) -> None:
    qpos_before = data.qpos.copy()
    solution = ik.solve(np.array([2.0, 0.0, 0.5]), top_down_quat(0.0))
    lower, upper = robot.arm_joint_limits.T
    assert np.all(solution >= lower) and np.all(solution <= upper)
    np.testing.assert_array_equal(data.qpos, qpos_before)


def test_same_target_gives_same_arm_shape(
    scene: Scene,
    data: mujoco.MjData,
    robot: ClumsyRobot,
    ik: DifferentialIKController,
    fk: ForwardKinematics,
) -> None:
    pos, quat = np.array([0.5, 0.15, 0.5]), top_down_quat(0.3)
    from_home = ik.solve(pos, quat)
    robot.set_arm_qpos(ClumsyRobot.HOME_ARM_QPOS + np.array([0.4, 0.0, -0.4, 0.0, 0.3, 0.0, 0.0]))
    mujoco.mj_forward(scene.model, data)
    from_elsewhere = ik.solve(pos, quat)
    assert np.linalg.norm(fk(from_home)[2] - fk(from_elsewhere)[2]) < 0.01


@pytest.mark.slow
def test_physics_tracks_ik_solution(env: ClumsyEnv) -> None:
    env.reset(seed=0)
    ik = DifferentialIKController(env.robot, env.config.ik)
    target = env.robot.tcp_pos + np.array([0.05, -0.1, -0.15])
    action = np.append(ik.solve(target, top_down_quat(0.4)), 1.0).astype(np.float32)
    for _ in range(round(env.config.sim.control_hz)):
        env.step(action)
    assert np.linalg.norm(env.robot.tcp_pos - target) < 5e-3
