"""
Read our LeRobot datasets and turn samples into model-ready batches.

LeRobot is used only as the dataset reader: it decodes the videos and gathers, for every frame,
the chunk of the next ``chunk_size`` actions (repeating the last action past an episode's end).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from torch import Tensor
from torch.utils.data import DataLoader

from malibu_lab.policies.pi05 import Pi05Batch, Pi05Config, Pi05Tokenizer, QuantileNormalizer
from malibu_lab.training.config import TrainConfig

STATE_KEY = "observation.state"
ACTION_KEY = "action"
TASK_KEY = "task"


def open_dataset(root: Path, chunk_size: int) -> LeRobotDataset:
    """
    Open a local LeRobot dataset whose samples carry an action chunk.

    :param root: Dataset directory (the one holding ``meta/``, ``data/`` and ``videos/``).
    :param chunk_size: Actions per sample, starting at the sample's frame.

    :returns: The dataset; ``sample["action"]`` has shape ``(chunk_size, action_dim)``.
    """
    repo_id = f"local/{root.name}"
    fps = LeRobotDatasetMetadata(repo_id, root=root).fps
    return LeRobotDataset(
        repo_id, root=root, delta_timestamps={ACTION_KEY: [i / fps for i in range(chunk_size)]}
    )


def fit_normalizer(dataset: LeRobotDataset) -> QuantileNormalizer:
    """
    Fit state and action percentiles over every frame of a dataset.

    :param dataset: The dataset (only its tabular columns are read, no video).

    :returns: The fitted normaliser.
    """
    table = dataset.hf_dataset.with_format("numpy")
    states = np.stack(table[STATE_KEY]).astype(np.float64)
    actions = np.stack(table[ACTION_KEY]).astype(np.float64)
    return QuantileNormalizer.fit(states, actions)


def resize_with_pad(images: Tensor, size: int) -> Tensor:
    """
    Resize images to fit a ``size × size`` square, keeping the aspect ratio and padding with black.

    :param images: Images of shape ``(B, 3, H, W)``.
    :param size: Side of the output square.

    :returns: Images of shape ``(B, 3, size, size)``.
    """
    height, width = images.shape[-2:]
    scale = size / max(height, width)
    new_h, new_w = round(height * scale), round(width * scale)
    if (new_h, new_w) != (height, width):
        images = F.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False)
    pad_h, pad_w = size - new_h, size - new_w
    return F.pad(images, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))


@dataclass
class Pi05Collator:
    """
    Collate dataset samples into a :class:`~malibu_lab.policies.pi05.Pi05Batch`.

    Runs inside the data-loader workers: resizes images to ``[-1, 1]`` squares, normalises state
    and actions, and tokenises the prompts (instruction plus discretised state).

    :ivar tokenizer: PaliGemma tokeniser.
    :ivar normalizer: Fitted state/action normaliser.
    :ivar camera_keys: Image feature names, in the order the model sees them.
    :ivar config: Model configuration (image size, padding widths).
    """

    tokenizer: Pi05Tokenizer
    normalizer: QuantileNormalizer
    camera_keys: tuple[str, ...]
    config: Pi05Config

    def __call__(self, samples: list[dict[str, Any]]) -> Pi05Batch:
        """
        Build one batch.

        :param samples: Dataset samples.

        :returns: The model-ready batch.
        """
        size = self.config.vision.image_size
        images = [
            resize_with_pad(torch.stack([s[key] for s in samples]).float(), size) * 2 - 1
            for key in self.camera_keys
        ]
        states = self.normalizer.normalize_state(torch.stack([s[STATE_KEY] for s in samples]))
        states = F.pad(states, (0, self.config.max_state_dim - states.shape[-1]))
        tokens, token_mask = self.tokenizer([s[TASK_KEY] for s in samples], states)
        actions = self.normalizer.normalize_action(torch.stack([s[ACTION_KEY] for s in samples]))
        return Pi05Batch(images=images, tokens=tokens, token_mask=token_mask, actions=actions)


def make_dataloader(
    dataset: LeRobotDataset, collate: Pi05Collator, config: TrainConfig
) -> DataLoader[Any]:
    """
    Shuffled, seeded loader that drops the last incomplete batch.

    :param dataset: Dataset opened with :func:`open_dataset`.
    :param collate: Batch builder.
    :param config: Batch size, worker count and seed.

    :returns: The data loader.
    """
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed),
    )
