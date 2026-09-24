from pathlib import Path

import pytest

from clumsy.config import CameraConfig, SceneConfig, SimConfig, load_config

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
