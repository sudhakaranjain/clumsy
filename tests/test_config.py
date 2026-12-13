from pathlib import Path

import pytest

from clumsy.config import (
    ActionNoiseConfig,
    CameraConfig,
    DatasetConfig,
    ExpertConfig,
    IKConfig,
    NamedColor,
    RandomizationConfig,
    SceneConfig,
    SimConfig,
    TaskConfig,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_n_substeps_matches_control_rate() -> None:
    assert SimConfig(timestep=0.002, control_hz=20.0).n_substeps == 25


def test_load_default_yaml() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "pick_place.yaml")
    assert cfg.sim.control_hz == 20.0
    assert cfg.scene.num_objects == 3
    assert [c.name for c in cfg.scene.cameras] == ["front", "wrist"]
    assert all(isinstance(c, CameraConfig) for c in cfg.scene.cameras)


def test_missing_keys_fall_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("scene:\n  table_half_size: [0.5, 0.4]\n")
    cfg = load_config(path)
    assert cfg.scene.table_half_size == (0.5, 0.4)
    assert cfg.sim == SimConfig()
    assert cfg.scene.object_half_size == SceneConfig().object_half_size


def test_unknown_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("sim:\n  not_a_field: 1\n")
    with pytest.raises(TypeError):
        load_config(path)


def test_task_section_loads() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "pick_place.yaml")
    assert all(isinstance(c, NamedColor) for c in cfg.task.colors)
    assert [c.name for c in cfg.task.colors] == ["red", "green", "blue", "yellow"]
    assert cfg.task.colors[0].rgba == (0.85, 0.12, 0.12, 1.0)
    assert cfg.task.object_spawn_x == (0.35, 0.65)
    assert all("{color}" in t for t in cfg.task.instruction_templates)


def test_task_defaults_when_section_missing(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("sim:\n  control_hz: 10.0\n")
    assert load_config(path).task == TaskConfig()


def test_unknown_task_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("task:\n  not_a_field: 1\n")
    with pytest.raises(TypeError):
        load_config(path)


def test_ik_expert_and_dataset_sections_load() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "pick_place.yaml")
    assert cfg.ik == IKConfig()
    assert cfg.expert == ExpertConfig()
    assert cfg.dataset == DatasetConfig()


def test_unknown_expert_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("expert:\n  not_a_field: 1\n")
    with pytest.raises(TypeError):
        load_config(path)


def test_randomization_and_noise_sections_load() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "pick_place.yaml")
    assert cfg.randomization == RandomizationConfig(enabled=True)
    assert isinstance(cfg.randomization.light_scale, tuple)
    assert cfg.noise == ActionNoiseConfig()


def test_randomization_is_off_without_the_section(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("sim:\n  control_hz: 20.0\n")
    assert not load_config(path).randomization.enabled
