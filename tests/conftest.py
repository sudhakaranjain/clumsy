"""Shared pytest fixtures."""

import os
from collections.abc import Iterator
from typing import TYPE_CHECKING

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import pytest  # noqa: E402

from clumsy.config import ClumsyConfig  # noqa: E402
from clumsy.envs import ClumsyEnv  # noqa: E402
from clumsy.sim import PandaRobot, Scene, SceneBuilder  # noqa: E402

if TYPE_CHECKING:
    from clumsy.policies.pi05.tokenizer import Pi05Tokenizer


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
def robot(scene: Scene, data: mujoco.MjData) -> PandaRobot:
    robot = PandaRobot(scene.model, data)
    robot.reset_home()
    return robot


@pytest.fixture
def env(config: ClumsyConfig) -> Iterator[ClumsyEnv]:
    env = ClumsyEnv(config)
    yield env
    env.close()


@pytest.fixture(scope="session")
def tiny_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> "Pi05Tokenizer":
    """A SentencePiece model trained on pi0.5-style prompts, so tests never download one."""
    pytest.importorskip("sentencepiece", reason="needs the vla extra: make setup-vla")
    import numpy as np
    import sentencepiece as spm

    from clumsy.policies.pi05.tokenizer import Pi05Tokenizer, build_prompt

    rng = np.random.default_rng(0)
    words = ["put", "place", "the", "red", "green", "blue", "yellow", "cube", "in", "box"]
    lines = [
        build_prompt(" ".join(rng.choice(words, 6)), rng.uniform(-1, 1, 16)) for _ in range(300)
    ]
    path = tmp_path_factory.mktemp("tokenizer") / "tiny.model"
    with path.open("wb") as fh:
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(lines),
            model_writer=fh,
            vocab_size=200,
            bos_id=2,
            eos_id=1,
            pad_id=0,
            unk_id=3,
            hard_vocab_limit=False,
            # Keep "\n" and spacing as written, like the PaliGemma tokeniser.
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            user_defined_symbols=["\n"],
            minloglevel=2,
        )
    return Pi05Tokenizer(path)
