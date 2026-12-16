"""Shared pytest fixtures."""

import importlib.util
import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from malibu_lab.policies.pi05.tokenizer import Pi05Tokenizer

os.environ.setdefault("MUJOCO_GL", "egl")

# Each robot is an optional extra; skip its tests when it isn't installed.
collect_ignore = [] if importlib.util.find_spec("mujoco") else ["robots/clumsy"]


@pytest.fixture(scope="session")
def tiny_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> "Pi05Tokenizer":
    """A SentencePiece model trained on pi0.5-style prompts, so tests never download one."""
    pytest.importorskip("sentencepiece", reason="needs the vla extra (make setup)")
    import numpy as np
    import sentencepiece as spm

    from malibu_lab.policies.pi05.tokenizer import Pi05Tokenizer, build_prompt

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
