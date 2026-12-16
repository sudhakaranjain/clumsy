import itertools

import mujoco
import numpy as np
import pytest

from malibu_lab.robots.clumsy.config import ClumsyConfig, NamedColor, TaskConfig
from malibu_lab.robots.clumsy.sim import Scene, SceneBuilder
from malibu_lab.robots.clumsy.sim.scene import object_geom_name
from malibu_lab.robots.clumsy.tasks import PickPlaceTask


@pytest.fixture(scope="module")
def task_scene(config: ClumsyConfig) -> Scene:
    # The task mutates the model, so it gets its own scene instead of the shared one.
    return SceneBuilder(config.scene, config.sim).build()


@pytest.fixture
def task(task_scene: Scene, config: ClumsyConfig) -> PickPlaceTask:
    return PickPlaceTask(task_scene, config.task)


@pytest.fixture
def task_data(task_scene: Scene) -> mujoco.MjData:
    return mujoco.MjData(task_scene.model)


def _reset(
    task: PickPlaceTask, scene: Scene, data: mujoco.MjData, seed: int
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    mujoco.mj_resetData(scene.model, data)
    instruction = task.reset(scene.model, data, np.random.default_rng(seed))
    mujoco.mj_forward(scene.model, data)
    rgba = np.array(
        [scene.model.geom(object_geom_name(i)).rgba for i in range(len(scene.object_names))]
    )
    container = scene.model.body(scene.container_name).pos.copy()
    return instruction, data.qpos.copy(), rgba, container


def _object_xy(scene: Scene, data: mujoco.MjData) -> np.ndarray:
    return np.array([data.body(name).xpos[:2] for name in scene.object_names])


def _place(scene: Scene, data: mujoco.MjData, name: str, xy: np.ndarray) -> None:
    adr = scene.model.jnt_qposadr[scene.model.body(name).jntadr[0]]
    cfg = scene.config
    data.qpos[adr : adr + 3] = (
        xy[0],
        xy[1],
        cfg.table_height + cfg.container_wall_thickness + cfg.object_half_size + 0.005,
    )
    data.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)


def _settle(scene: Scene, data: mujoco.MjData, seconds: float = 0.5) -> None:
    mujoco.mj_step(scene.model, data, nstep=round(seconds / scene.model.opt.timestep))


def test_same_seed_same_episode(task: PickPlaceTask, task_scene: Scene, task_data) -> None:
    first = _reset(task, task_scene, task_data, seed=7)
    _reset(task, task_scene, task_data, seed=8)
    second = _reset(task, task_scene, task_data, seed=7)
    assert first[0] == second[0]
    for a, b in zip(first[1:], second[1:], strict=True):
        np.testing.assert_array_equal(a, b)


def test_different_seeds_differ(task: PickPlaceTask, task_scene: Scene, task_data) -> None:
    _, qpos_a, _, container_a = _reset(task, task_scene, task_data, seed=1)
    _, qpos_b, _, container_b = _reset(task, task_scene, task_data, seed=2)
    assert not np.allclose(qpos_a, qpos_b)
    assert not np.allclose(container_a, container_b)


@pytest.mark.parametrize("seed", range(20))
def test_layout_is_valid(
    task: PickPlaceTask, task_scene: Scene, task_data, config: ClumsyConfig, seed: int
) -> None:
    _reset(task, task_scene, task_data, seed)
    tcfg = config.task
    xy = _object_xy(task_scene, task_data)
    assert np.all((xy[:, 0] >= tcfg.object_spawn_x[0]) & (xy[:, 0] <= tcfg.object_spawn_x[1]))
    assert np.all((xy[:, 1] >= tcfg.object_spawn_y[0]) & (xy[:, 1] <= tcfg.object_spawn_y[1]))
    for a, b in itertools.combinations(xy, 2):
        assert np.linalg.norm(a - b) >= tcfg.min_object_separation
    container_xy = task_data.body(task_scene.container_name).xpos[:2]
    outer = np.asarray(task_scene.config.container_half_size) + (
        task_scene.config.container_wall_thickness
    )
    for p in xy:
        assert np.any(np.abs(p - container_xy) > outer + task_scene.config.object_half_size)


@pytest.mark.parametrize("seed", range(10))
def test_colors_distinct_and_instruction_names_target(
    task: PickPlaceTask, task_scene: Scene, task_data, config: ClumsyConfig, seed: int
) -> None:
    instruction, _, rgba, _ = _reset(task, task_scene, task_data, seed)
    assert len({tuple(c) for c in rgba}) == len(task_scene.object_names)
    info = task.info()
    colors = info["object_colors"]
    assert len(set(colors.values())) == len(colors)
    assert info["target_color"] == colors[info["target_object"]]
    assert info["target_color"] in instruction
    target_rgba = task_scene.model.geom(
        object_geom_name(task_scene.object_names.index(info["target_object"]))
    ).rgba
    expected = next(c.rgba for c in config.task.colors if c.name == info["target_color"])
    np.testing.assert_allclose(target_rgba, expected, rtol=1e-6)


def test_objects_rest_after_reset(task: PickPlaceTask, task_scene: Scene, task_data) -> None:
    _reset(task, task_scene, task_data, seed=3)
    start = _object_xy(task_scene, task_data)
    _settle(task_scene, task_data)
    np.testing.assert_allclose(_object_xy(task_scene, task_data), start, atol=2e-3)


def test_not_successful_after_reset(task: PickPlaceTask, task_scene: Scene, task_data) -> None:
    _reset(task, task_scene, task_data, seed=4)
    _settle(task_scene, task_data)
    assert not task.is_success(task_scene.model, task_data)


def test_success_when_target_in_container(
    task: PickPlaceTask, task_scene: Scene, task_data
) -> None:
    _reset(task, task_scene, task_data, seed=5)
    container_xy = task_data.body(task_scene.container_name).xpos[:2].copy()
    _place(task_scene, task_data, task.target_object, container_xy)
    _settle(task_scene, task_data)
    assert task.is_success(task_scene.model, task_data)


def test_distractor_in_container_is_not_success(
    task: PickPlaceTask, task_scene: Scene, task_data
) -> None:
    _reset(task, task_scene, task_data, seed=6)
    container_xy = task_data.body(task_scene.container_name).xpos[:2].copy()
    distractor = next(n for n in task_scene.object_names if n != task.target_object)
    _place(task_scene, task_data, distractor, container_xy)
    _settle(task_scene, task_data)
    assert not task.is_success(task_scene.model, task_data)


def test_moving_target_is_not_success(task: PickPlaceTask, task_scene: Scene, task_data) -> None:
    _reset(task, task_scene, task_data, seed=5)
    container_xy = task_data.body(task_scene.container_name).xpos[:2].copy()
    _place(task_scene, task_data, task.target_object, container_xy)
    _settle(task_scene, task_data)
    dof = task_scene.model.jnt_dofadr[task_scene.model.body(task.target_object).jntadr[0]]
    task_data.qvel[dof] = 0.5
    assert not task.is_success(task_scene.model, task_data)


def test_too_few_colors_rejected(task_scene: Scene) -> None:
    cfg = TaskConfig(colors=(NamedColor("red", (1.0, 0.0, 0.0, 1.0)),))
    with pytest.raises(ValueError):
        PickPlaceTask(task_scene, cfg)


def test_impossible_layout_raises(task_scene: Scene) -> None:
    cfg = TaskConfig(object_spawn_x=(0.5, 0.5), object_spawn_y=(0.0, 0.0))
    task = PickPlaceTask(task_scene, cfg)
    data = mujoco.MjData(task_scene.model)
    with pytest.raises(RuntimeError):
        task.reset(task_scene.model, data, np.random.default_rng(0))
