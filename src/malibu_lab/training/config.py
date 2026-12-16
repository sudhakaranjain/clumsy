"""Training-loop settings, loaded from YAML files in ``training/configs/``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

DEFAULT_TRAIN_CONFIG = Path(__file__).parent / "configs" / "pi05_train.yaml"
_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass(frozen=True)
class TrainConfig:
    """
    Optimiser, schedule, logging and data-loading settings of one training run.

    Defaults follow openpi's pi0.5 fine-tuning recipe.

    :ivar steps: Optimiser steps in the run.
    :ivar batch_size: Samples per step.
    :ivar peak_lr: Learning rate reached after warm-up.
    :ivar final_lr: Learning rate at the last step (cosine decay from the peak).
    :ivar warmup_steps: Steps of linear warm-up.
    :ivar beta1: AdamW first-moment decay.
    :ivar beta2: AdamW second-moment decay.
    :ivar eps: AdamW epsilon.
    :ivar weight_decay: AdamW decoupled weight decay.
    :ivar grad_clip_norm: Global gradient-norm clipping threshold.
    :ivar log_freq: Steps between TensorBoard writes.
    :ivar save_freq: Steps between checkpoints (the last step is always saved).
    :ivar num_workers: Data-loading worker processes.
    :ivar backbone_dtype: dtype of the frozen backbone, ``"bfloat16"`` or ``"float32"``.
    :ivar autocast: Run the forward pass under bfloat16 autocast (CUDA only).
    :ivar seed: Seed of torch's generators and the data order.
    """

    steps: int = 20_000
    batch_size: int = 32
    peak_lr: float = 2.5e-5
    final_lr: float = 2.5e-6
    warmup_steps: int = 1_000
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    log_freq: int = 50
    save_freq: int = 5_000
    num_workers: int = 8
    backbone_dtype: str = "bfloat16"
    autocast: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        """
        Validate the settings.

        :raises ValueError: If ``backbone_dtype`` is unknown or a count is not positive.
        """
        if self.backbone_dtype not in _DTYPES:
            raise ValueError(f"backbone_dtype must be one of {sorted(_DTYPES)}")
        for name in ("steps", "batch_size", "log_freq", "save_freq"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def torch_backbone_dtype(self) -> torch.dtype:
        """
        The backbone dtype as a torch dtype.

        :returns: ``torch.bfloat16`` or ``torch.float32``.
        """
        return _DTYPES[self.backbone_dtype]


def load_train_config(path: str | Path = DEFAULT_TRAIN_CONFIG) -> TrainConfig:
    """
    Load a :class:`TrainConfig` from YAML. Missing keys keep defaults; unknown keys raise.

    :param path: YAML file with ``TrainConfig`` fields at the top level.

    :returns: The parsed configuration.
    """
    with Path(path).open() as fh:
        return TrainConfig(**(yaml.safe_load(fh) or {}))
