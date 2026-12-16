from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ActionNoiseConfig, ClumsyConfig
from malibu_lab.robots.clumsy.data import DatasetWriter, record_episode
from malibu_lab.robots.clumsy.envs import ClumsyEnv
from malibu_lab.robots.clumsy.envs.clumsy_env import Action, Observation
from malibu_lab.robots.clumsy.experts import PickPlaceExpert
from malibu_lab.robots.clumsy.randomization import ActionNoise
from malibu_lab.robots.clumsy.sim import ClumsyRobot

LIMITS = np.array([[-2.0, 2.0]] * ClumsyRobot.NUM_ARM_JOINTS)
ACTION = np.array([0.1, -0.2, 0.3, -1.5, 0.0, 1.5, -0.7, 1.0], dtype=np.float32)


def make_noise(**overrides: float) -> ActionNoise:
    config = replace(ActionNoiseConfig(), **overrides)
    noise = ActionNoise(config, LIMITS)
    noise.reset(np.random.default_rng(0))
    return noise


def test_apply_before_reset_raises() -> None:
    with pytest.raises(RuntimeError):
        ActionNoise(ActionNoiseConfig(), LIMITS).apply(ACTION)


def test_noise_is_held_then_redrawn() -> None:
    noise = make_noise(max_std=0.05, hold_steps=4, active_fraction=1.0)
    offsets = np.array([noise.apply(ACTION)[:7] - ACTION[:7] for _ in range(8)])
    np.testing.assert_allclose(offsets[:4], np.broadcast_to(offsets[0], (4, 7)))
    np.testing.assert_allclose(offsets[4:], np.broadcast_to(offsets[4], (4, 7)))
    assert not np.allclose(offsets[0], offsets[4])
    assert np.abs(offsets).max() > 0


def test_gripper_is_never_perturbed() -> None:
    noise = make_noise(max_std=0.05, active_fraction=1.0)
    for _ in range(20):
        assert noise.apply(ACTION)[7] == ACTION[7]


@pytest.mark.parametrize("overrides", [{"max_std": 0.0}, {"active_fraction": 0.0}])
def test_no_noise_is_a_no_op(overrides: dict[str, float]) -> None:
    noise = make_noise(**overrides)
    for _ in range(20):
        np.testing.assert_array_equal(noise.apply(ACTION), ACTION)


def test_noisy_targets_stay_within_limits() -> None:
    noise = make_noise(max_std=1.0, active_fraction=1.0)
    at_limit = ACTION.copy()
    at_limit[:7] = 2.0
    for _ in range(20):
        joints = noise.apply(at_limit)[:7]
        assert np.all(joints <= 2.0) and np.all(joints >= -2.0)


def test_same_rng_gives_same_noise() -> None:
    first = [make_noise(active_fraction=1.0).apply(ACTION) for _ in range(5)]
    second = [make_noise(active_fraction=1.0).apply(ACTION) for _ in range(5)]
    np.testing.assert_array_equal(np.array(first), np.array(second))


class ListWriter(DatasetWriter):
    """Keeps the recorded actions in memory."""

    def __init__(self) -> None:
        self.actions: list[NDArray[np.float32]] = []

    def add_frame(self, observation: Observation, action: Action, instruction: str) -> None:
        self.actions.append(np.array(action))

    def save_episode(self) -> None:
        pass

    def discard_episode(self) -> None:
        pass

    def finalize(self) -> None:
        pass


class SpyNoise(ActionNoise):
    """Remembers what the robot actually executed."""

    def __init__(self, *args: object) -> None:
        super().__init__(*args)  # type: ignore[arg-type]
        self.executed: list[NDArray[np.float32]] = []

    def apply(self, action: NDArray[np.float32]) -> NDArray[np.float32]:
        executed = super().apply(action)
        self.executed.append(executed)
        return executed


def test_recording_stores_clean_actions_but_executes_noisy_ones(config: ClumsyConfig) -> None:
    short = replace(config, task=replace(config.task, episode_seconds=1.0))
    env = ClumsyEnv(short)
    try:
        noise_cfg = ActionNoiseConfig(max_std=0.05, hold_steps=5, active_fraction=1.0)
        noise = SpyNoise(noise_cfg, env.robot.arm_joint_limits)
        writer = ListWriter()
        record_episode(env, PickPlaceExpert(env, config.expert), writer, seed=0, noise=noise)
    finally:
        env.close()
    recorded = np.array(writer.actions)
    executed = np.array(noise.executed)
    assert recorded.shape == executed.shape == (env.max_episode_steps, 8)
    assert not np.allclose(recorded[:, :7], executed[:, :7])
    np.testing.assert_array_equal(recorded[:, 7], executed[:, 7])
