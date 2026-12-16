from dataclasses import replace

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from malibu_lab.robots.clumsy.config import ClumsyConfig
from malibu_lab.robots.clumsy.envs import ClumsyEnv
from malibu_lab.robots.clumsy.sim import ClumsyRobot

HOME_ACTION = np.append(ClumsyRobot.HOME_ARM_QPOS, 1.0).astype(np.float32)


def test_passes_gymnasium_checker(config: ClumsyConfig) -> None:
    env = ClumsyEnv(config)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_observation_matches_space(env: ClumsyEnv) -> None:
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert set(obs["images"]) == {"front", "wrist"}
    for image in obs["images"].values():
        assert image.shape == (256, 256, 3)
        assert image.dtype == np.uint8
        assert image.std() > 0
    np.testing.assert_allclose(obs["state"][:7], ClumsyRobot.HOME_ARM_QPOS, atol=1e-6)
    assert obs["state"][7] == pytest.approx(ClumsyRobot.GRIPPER_MAX_WIDTH, abs=1e-6)
    assert info["target_color"] in info["instruction"]


def test_reset_is_seeded(env: ClumsyEnv) -> None:
    obs_a, info_a = env.reset(seed=3)
    obs_b, info_b = env.reset(seed=3)
    assert info_a == info_b
    np.testing.assert_array_equal(obs_a["images"]["front"], obs_b["images"]["front"])


def test_holding_home_keeps_arm_still(env: ClumsyEnv) -> None:
    env.reset(seed=0)
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(HOME_ACTION)
    assert np.abs(obs["state"][:7] - ClumsyRobot.HOME_ARM_QPOS).max() < 0.02
    assert reward == 0.0
    assert not terminated and not truncated
    assert info["is_success"] is False


def test_action_moves_arm_and_gripper(env: ClumsyEnv) -> None:
    env.reset(seed=0)
    action = HOME_ACTION.copy()
    action[0] += 0.3
    action[7] = 0.0
    for _ in range(20):
        obs, *_ = env.step(action)
    assert obs["state"][0] == pytest.approx(action[0], abs=0.03)
    assert obs["state"][7] < 0.005


def test_out_of_range_action_is_clipped(env: ClumsyEnv) -> None:
    env.reset(seed=0)
    env.step(np.full(8, 100.0, dtype=np.float32))
    np.testing.assert_allclose(env.data.ctrl[:7], env.robot.arm_joint_limits[:, 1])
    assert env.data.ctrl[7] == pytest.approx(ClumsyRobot.GRIPPER_CTRL_OPEN)


def test_truncates_after_episode_length(config: ClumsyConfig) -> None:
    env = ClumsyEnv(replace(config, task=replace(config.task, episode_seconds=0.5)))
    try:
        env.reset(seed=0)
        assert env.max_episode_steps == 10
        for _ in range(9):
            *_, truncated, _ = env.step(HOME_ACTION)
            assert not truncated
        *_, truncated, _ = env.step(HOME_ACTION)
        assert truncated
    finally:
        env.close()


def test_success_terminates_with_reward(env: ClumsyEnv) -> None:
    env.reset(seed=1)
    model, data = env.scene.model, env.data
    cfg = env.scene.config
    target = env.task.info()["target_object"]
    adr = model.jnt_qposadr[model.body(target).jntadr[0]]
    container_xy = data.body(env.scene.container_name).xpos[:2]
    z = cfg.table_height + cfg.container_wall_thickness + cfg.object_half_size + 0.005
    data.qpos[adr : adr + 7] = (*container_xy, z, 1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(model, data)
    for _ in range(20):
        _, reward, terminated, _, info = env.step(HOME_ACTION)
        if terminated:
            break
    assert terminated
    assert reward == 1.0
    assert info["is_success"] is True
