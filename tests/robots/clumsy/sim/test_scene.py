import mujoco
import numpy as np
import pytest

from malibu_lab.robots.clumsy.config import CameraConfig, SceneConfig, SimConfig
from malibu_lab.robots.clumsy.sim import Scene, SceneBuilder
from malibu_lab.robots.clumsy.sim.scene import look_at_quat


def test_model_contains_expected_elements(scene: Scene) -> None:
    model = scene.model
    assert len(scene.object_names) == scene.config.num_objects
    for name in scene.object_names:
        assert model.body(name).id >= 0
    assert model.body(scene.container_name).id >= 0
    for cam in scene.config.cameras:
        assert model.camera(Scene.model_camera_name(cam.name)).id >= 0


def test_timestep_from_sim_config() -> None:
    scene = SceneBuilder(SceneConfig(), SimConfig(timestep=0.001)).build()
    assert scene.model.opt.timestep == pytest.approx(0.001)


def test_num_objects_configurable() -> None:
    scene = SceneBuilder(SceneConfig(num_objects=5), SimConfig()).build()
    assert len(scene.object_names) == 5


def test_camera_can_be_omitted() -> None:
    cfg = SceneConfig(cameras=(CameraConfig(name="front"),))
    model = SceneBuilder(cfg, SimConfig()).build().model
    with pytest.raises(KeyError):
        model.camera(Scene.model_camera_name("wrist"))


def test_objects_rest_on_table(scene: Scene, data: mujoco.MjData) -> None:
    for _ in range(500):
        mujoco.mj_step(scene.model, data)
    expected_z = scene.table_top_z + scene.config.object_half_size
    for name in scene.object_names:
        assert data.body(name).xpos[2] == pytest.approx(expected_z, abs=2e-3)


def test_look_at_quat_points_camera_at_target() -> None:
    pos, target = np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0])
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, look_at_quat(pos, target))
    viewing_dir = -rot.reshape(3, 3)[:, 2]
    expected = (target - pos) / np.linalg.norm(target - pos)
    np.testing.assert_allclose(viewing_dir, expected, atol=1e-9)


def test_lighting_has_no_specular_glare(scene: Scene) -> None:
    np.testing.assert_array_equal(scene.model.vis.headlight.specular, 0.0)
    assert np.all(scene.model.light_specular <= 0.1)
