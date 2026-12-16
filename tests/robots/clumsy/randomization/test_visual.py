import colorsys
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ClumsyConfig, RandomizationConfig
from malibu_lab.robots.clumsy.envs import ClumsyEnv
from malibu_lab.robots.clumsy.randomization import VisualRandomizer
from malibu_lab.robots.clumsy.randomization.visual import KEY_LIGHT, SURFACES
from malibu_lab.robots.clumsy.sim import Scene, SceneBuilder
from malibu_lab.robots.clumsy.sim.scene import FRONT_CAMERA


@pytest.fixture(scope="module")
def own_scene(config: ClumsyConfig) -> Scene:
    # The randomiser mutates the model, so it gets its own scene instead of the shared one.
    return SceneBuilder(config.scene, config.sim).build()


@pytest.fixture
def randomizer(own_scene: Scene) -> VisualRandomizer:
    return VisualRandomizer(own_scene, RandomizationConfig(enabled=True))


@pytest.fixture
def randomized_config(config: ClumsyConfig) -> ClumsyConfig:
    return replace(config, randomization=replace(config.randomization, enabled=True))


@pytest.fixture
def randomized_env(randomized_config: ClumsyConfig) -> Iterator[ClumsyEnv]:
    env = ClumsyEnv(randomized_config)
    yield env
    env.close()


def look(scene: Scene) -> NDArray[np.float64]:
    model = scene.model
    light = model.light(KEY_LIGHT).id
    camera = model.camera(FRONT_CAMERA).id
    surfaces = [model.geom_rgba[model.geom(name).id] for name in SURFACES]
    parts = [
        model.light_diffuse[light],
        model.light_dir[light],
        model.vis.headlight.ambient,
        *surfaces,
        model.cam_pos[camera],
        model.cam_quat[camera],
    ]
    return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts])


def test_same_seed_same_look(own_scene: Scene, randomizer: VisualRandomizer) -> None:
    randomizer.apply(own_scene.model, np.random.default_rng(7))
    first = look(own_scene)
    randomizer.apply(own_scene.model, np.random.default_rng(8))
    assert not np.allclose(look(own_scene), first)
    randomizer.apply(own_scene.model, np.random.default_rng(7))
    np.testing.assert_array_equal(look(own_scene), first)


def test_values_stay_in_range(config: ClumsyConfig) -> None:
    nominal = SceneBuilder(config.scene, config.sim).build().model
    scene = SceneBuilder(config.scene, config.sim).build()
    cfg = RandomizationConfig(enabled=True)
    randomizer = VisualRandomizer(scene, cfg)
    model = scene.model
    light = model.light(KEY_LIGHT).id
    camera = model.camera(FRONT_CAMERA).id
    rng = np.random.default_rng(0)
    for _ in range(20):
        randomizer.apply(model, rng)
        scale = model.light_diffuse[light] / nominal.light_diffuse[light]
        assert cfg.light_scale[0] - 1e-9 <= scale[0] <= cfg.light_scale[1] + 1e-9
        cos = np.dot(model.light_dir[light], nominal.light_dir[light])
        assert np.arccos(np.clip(cos, -1.0, 1.0)) <= cfg.light_tilt + 1e-6
        ambient = model.vis.headlight.ambient
        assert np.all((ambient >= cfg.headlight_ambient[0]) & (ambient <= cfg.headlight_ambient[1]))
        offset = model.cam_pos[camera] - np.asarray(config.scene.front_camera_pos)
        assert np.all(np.abs(offset) <= cfg.camera_pos_jitter + 1e-9)
        for name in SURFACES:
            r, g, b = model.geom_rgba[model.geom(name).id][:3]
            _, saturation, value = colorsys.rgb_to_hsv(r, g, b)
            assert saturation <= cfg.surface_max_saturation + 1e-6
            assert cfg.surface_value[0] - 1e-6 <= value <= cfg.surface_value[1] + 1e-6


def test_disabled_by_default(env: ClumsyEnv) -> None:
    assert env.randomizer is None


def test_env_reset_is_seeded_with_randomization(randomized_env: ClumsyEnv) -> None:
    obs_a, _ = randomized_env.reset(seed=3)
    obs_b, _ = randomized_env.reset(seed=3)
    np.testing.assert_array_equal(obs_a["images"]["front"], obs_b["images"]["front"])
    obs_c, _ = randomized_env.reset(seed=4)
    assert not np.array_equal(obs_a["images"]["front"], obs_c["images"]["front"])


def test_randomized_env_passes_gymnasium_checker(randomized_config: ClumsyConfig) -> None:
    env = ClumsyEnv(randomized_config)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()
