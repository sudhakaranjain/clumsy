r"""
The pi0.5 prompt: the instruction plus the robot state written as numbers, tokenised.

pi0.5 reads proprioception as text: each normalised state value in ``[-1, 1]`` is binned into
one of 256 levels and written into the prompt, e.g.
``"Task: put the red cube in the box, State: 12 200 128 ...;\nAction: "``.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from numpy.typing import NDArray
from torch import Tensor

TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "malibu-lab"
STATE_BINS = 256


def discretize_state(state: NDArray[np.floating]) -> NDArray[np.int64]:
    """
    Bin normalised state values into ``STATE_BINS`` equal-width levels over ``[-1, 1]``.

    :param state: Values in ``[-1, 1]``, any shape.

    :returns: Integers in ``[0, STATE_BINS - 1]``, same shape.

    :raises ValueError: If a value lies outside ``[-1, 1]``.
    """
    if np.any(np.abs(state) > 1.0):
        raise ValueError("state must be normalised to [-1, 1] before discretising")
    edges = np.linspace(-1.0, 1.0, STATE_BINS + 1)[:-1]
    levels: NDArray[np.int64] = (np.digitize(state, edges) - 1).astype(np.int64)
    return levels


def build_prompt(instruction: str, state: NDArray[np.floating]) -> str:
    """
    Write the pi0.5 prompt for one sample.

    :param instruction: Natural-language task.
    :param state: Normalised, padded state vector in ``[-1, 1]``.

    :returns: The prompt text.
    """
    task = instruction.strip().replace("_", " ").replace("\n", " ")
    levels = " ".join(str(v) for v in discretize_state(state))
    return f"Task: {task}, State: {levels};\nAction: "


class Pi05Tokenizer:
    """SentencePiece tokeniser of PaliGemma, turning prompts into padded token batches."""

    def __init__(self, model_file: Path) -> None:
        """
        Load a SentencePiece model file.

        :param model_file: Path of ``paligemma_tokenizer.model``.
        """
        self.model_file = model_file
        self._sp = spm.SentencePieceProcessor(model_file=str(model_file))

    @classmethod
    def download(cls, cache_dir: Path = DEFAULT_CACHE_DIR) -> Pi05Tokenizer:
        """
        Load the tokeniser, downloading it from Google's public big_vision bucket the first time.

        :param cache_dir: Directory the file is cached in.

        :returns: The tokeniser.
        """
        path = cache_dir / "paligemma_tokenizer.model"
        if not path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(TOKENIZER_URL, tmp)
            tmp.rename(path)
        return cls(path)

    def __call__(self, instructions: list[str], states: Tensor) -> tuple[Tensor, Tensor]:
        """
        Tokenise a batch of prompts, padding on the right to the longest one.

        :param instructions: One instruction per sample.
        :param states: Normalised, padded states in ``[-1, 1]``, shape ``(B, max_state_dim)``.

        :returns: Token ids ``(B, T)`` (padding id 0) and a mask ``(B, T)`` that is ``True`` for
            real tokens.

        :raises ValueError: If the batch sizes differ.
        """
        if len(instructions) != states.shape[0]:
            raise ValueError(f"{len(instructions)} instructions for {states.shape[0]} states")
        state_np = states.detach().cpu().numpy()
        ids = [
            [self._sp.bos_id(), *self._sp.encode(build_prompt(text, state))]
            for text, state in zip(instructions, state_np, strict=True)
        ]
        length = max(len(seq) for seq in ids)
        tokens = torch.zeros(len(ids), length, dtype=torch.long)
        mask = torch.zeros(len(ids), length, dtype=torch.bool)
        for i, seq in enumerate(ids):
            tokens[i, : len(seq)] = torch.tensor(seq)
            mask[i, : len(seq)] = True
        return tokens, mask
