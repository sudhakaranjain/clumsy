from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("lerobot", reason="needs the vla extra (make setup)")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from malibu_lab.robots.clumsy.config import ClumsyConfig  # noqa: E402
from malibu_lab.robots.clumsy.data import record_episode  # noqa: E402
from malibu_lab.robots.clumsy.data.lerobot_writer import (  # noqa: E402
    ACTION_NAMES,
    STATE_NAMES,
    LeRobotDatasetWriter,
    features_for,
    image_key,
)
from malibu_lab.robots.clumsy.envs import ClumsyEnv  # noqa: E402
from malibu_lab.robots.clumsy.envs.clumsy_env import Action, Observation  # noqa: E402
from malibu_lab.robots.clumsy.experts import PickPlaceExpert  # noqa: E402

IMAGES_KEPT = 3


@dataclass
class Frame:
    images: dict[str, NDArray[np.uint8]] | None
    state: NDArray[np.float32]
    action: NDArray[np.float32]
    instruction: str


class SpyWriter(LeRobotDatasetWriter):
    """LeRobot writer that also remembers what it saved, to compare after loading."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.saved: list[list[Frame]] = []
        self._current: list[Frame] = []

    def add_frame(self, observation: Observation, action: Action, instruction: str) -> None:
        super().add_frame(observation, action, instruction)
        keep_images = len(self._current) < IMAGES_KEPT
        images = {k: v.copy() for k, v in observation["images"].items()} if keep_images else None
        state = observation["state"].copy()
        self._current.append(Frame(images, state, action.copy(), instruction))

    def save_episode(self) -> None:
        super().save_episode()
        self.saved.append(self._current)
        self._current = []

    def discard_episode(self) -> None:
        super().discard_episode()
        self._current = []


@dataclass
class Recording:
    root: Path
    results: list[bool]
    saved: list[list[Frame]] = field(default_factory=list)


@pytest.fixture(scope="module")
def recording(config: ClumsyConfig, tmp_path_factory: pytest.TempPathFactory) -> Recording:
    root = tmp_path_factory.mktemp("datasets") / "pick_place"
    env = ClumsyEnv(config)
    # One control step per episode: the expert cannot succeed, so this episode is dropped.
    short = ClumsyEnv(replace(config, task=replace(config.task, episode_seconds=0.05)))
    try:
        with SpyWriter(env, root, config.dataset) as writer:
            results = [record_episode(short, PickPlaceExpert(short, config.expert), writer, 0)]
            expert = PickPlaceExpert(env, config.expert)
            results += [record_episode(env, expert, writer, seed) for seed in (0, 1)]
            obs, info = env.reset(seed=2)
            for _ in range(2):
                writer.add_frame(obs, expert.act(), info["instruction"])
        return Recording(root, results, writer.saved)
    finally:
        env.close()
        short.close()


def load(recording: Recording, config: ClumsyConfig) -> LeRobotDataset:
    return LeRobotDataset(config.dataset.repo_id, root=recording.root)


def test_features_match_env(env: ClumsyEnv) -> None:
    features = features_for(env, use_videos=True)
    for cam in env.config.scene.cameras:
        spec = features[image_key(cam.name)]
        assert spec["dtype"] == "video"
        assert spec["shape"] == (cam.height, cam.width, 3)
    assert features["observation.state"]["names"] == STATE_NAMES
    assert features["action"]["names"] == ACTION_NAMES
    assert features["action"]["shape"] == env.action_space.shape
    assert features_for(env, use_videos=False)[image_key("front")]["dtype"] == "image"


@pytest.mark.slow
def test_only_successful_episodes_are_saved(recording: Recording, config: ClumsyConfig) -> None:
    assert recording.results == [False, True, True]
    assert load(recording, config).num_episodes == 2


@pytest.mark.slow
def test_unsaved_frames_are_dropped_on_exit(recording: Recording, config: ClumsyConfig) -> None:
    assert load(recording, config).num_frames == sum(len(ep) for ep in recording.saved)


@pytest.mark.slow
def test_frames_round_trip(recording: Recording, config: ClumsyConfig) -> None:
    dataset = load(recording, config)
    start = 0
    for episode_index, frames in enumerate(recording.saved):
        for offset in (0, len(frames) - 1):
            item = dataset[start + offset]
            frame = frames[offset]
            assert int(item["episode_index"]) == episode_index
            assert int(item["frame_index"]) == offset
            assert item["task"] == frame.instruction
            np.testing.assert_array_equal(item["action"].numpy(), frame.action)
            np.testing.assert_array_equal(item["observation.state"].numpy(), frame.state)
        start += len(frames)


@pytest.mark.slow
def test_videos_decode_to_recorded_images(recording: Recording, config: ClumsyConfig) -> None:
    dataset = load(recording, config)
    item = dataset[1]
    recorded = recording.saved[0][1].images
    assert recorded is not None

    def error(key: str, camera: str) -> float:
        decoded = item[image_key(key)].numpy().transpose(1, 2, 0)
        return float(np.abs(decoded - recorded[camera] / 255.0).mean())

    for camera in recorded:
        assert error(camera, camera) < 0.03
    assert error("front", "wrist") > 5 * error("front", "front")
