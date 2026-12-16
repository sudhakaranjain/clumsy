"""Fixtures shared by the training tests: a small recorded dataset and a pi0.5 collator."""

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from malibu_lab.policies.pi05 import Pi05Tokenizer
    from malibu_lab.training import Pi05Collator


@pytest.fixture(scope="package")
def dataset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two successful Clumsy expert episodes recorded into a LeRobot dataset."""
    pytest.importorskip("lerobot", reason="needs the vla extra (make setup)")
    pytest.importorskip("mujoco", reason="records Clumsy demos: needs the clumsy extra")
    from malibu_lab.robots.clumsy.config import ClumsyConfig
    from malibu_lab.robots.clumsy.data import record_episode
    from malibu_lab.robots.clumsy.data.lerobot_writer import LeRobotDatasetWriter
    from malibu_lab.robots.clumsy.envs import ClumsyEnv
    from malibu_lab.robots.clumsy.experts import PickPlaceExpert

    config = ClumsyConfig()
    root = tmp_path_factory.mktemp("training") / "pick_place"
    env = ClumsyEnv(config)
    try:
        with LeRobotDatasetWriter(env, root, config.dataset) as writer:
            for seed in (0, 1):
                record_episode(env, PickPlaceExpert(env, config.expert), writer, seed)
    finally:
        env.close()
    return root


@pytest.fixture(scope="package")
def dataset(dataset_root: Path) -> "LeRobotDataset":
    from malibu_lab.policies.pi05 import Pi05Config
    from malibu_lab.training import open_dataset

    return open_dataset(dataset_root, Pi05Config.tiny().chunk_size)


@pytest.fixture(scope="package")
def collate(dataset: "LeRobotDataset", tiny_tokenizer: "Pi05Tokenizer") -> "Pi05Collator":
    from malibu_lab.policies.pi05 import Pi05Config
    from malibu_lab.training import Pi05Collator, fit_normalizer

    keys = tuple(dataset.meta.camera_keys)
    return Pi05Collator(tiny_tokenizer, fit_normalizer(dataset), keys, Pi05Config.tiny())
