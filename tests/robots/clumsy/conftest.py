"""Fixtures for Clumsy's tests: its config, scene, robot and environment."""

import os
from collections.abc import Iterator

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import pytest  # noqa: E402

from malibu_lab.robots.clumsy.config import ClumsyConfig  # noqa: E402
from malibu_lab.robots.clumsy.envs import ClumsyEnv  # noqa: E402
from malibu_lab.robots.clumsy.sim import ClumsyRobot, Scene, SceneBuilder  # noqa: E402


@pytest.fixture(scope="session")
def config() -> ClumsyConfig:
    return ClumsyConfig()


@pytest.fixture(scope="session")
def scene(config: ClumsyConfig) -> Scene:
    return SceneBuilder(config.scene, config.sim).build()


@pytest.fixture
def data(scene: Scene) -> mujoco.MjData:
    return mujoco.MjData(scene.model)


@pytest.fixture
def robot(scene: Scene, data: mujoco.MjData) -> ClumsyRobot:
    robot = ClumsyRobot(scene.model, data)
    robot.reset_home()
    return robot


@pytest.fixture
def env(config: ClumsyConfig) -> Iterator[ClumsyEnv]:
    env = ClumsyEnv(config)
    yield env
    env.close()
