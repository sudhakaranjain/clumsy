"""
Training policies on recorded demonstrations. Needs the optional ``vla`` extra.

See ``README.md`` in this folder for the loop, the config and the checkpoint format.
"""

from clumsy.training.checkpoint import load_checkpoint, save_checkpoint
from clumsy.training.config import DEFAULT_TRAIN_CONFIG, TrainConfig, load_train_config
from clumsy.training.data import Pi05Collator, fit_normalizer, make_dataloader, open_dataset
from clumsy.training.trainer import Trainer, learning_rate

__all__ = [
    "DEFAULT_TRAIN_CONFIG",
    "Pi05Collator",
    "TrainConfig",
    "Trainer",
    "fit_normalizer",
    "learning_rate",
    "load_checkpoint",
    "load_train_config",
    "make_dataloader",
    "open_dataset",
    "save_checkpoint",
]
