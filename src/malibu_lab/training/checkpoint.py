"""
Checkpoints that hold only the trained weights.

The frozen backbone never changes, so a checkpoint stores just the parameters that require
gradients (for pi0.5: the action expert and its small heads), plus JSON metadata. To restore a
model, build it, load the pretrained base weights, then :func:`load_checkpoint` on top.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

WEIGHTS_FILE = "model.safetensors"
METADATA_FILE = "metadata.json"


def save_checkpoint(model: nn.Module, directory: Path, metadata: dict[str, Any]) -> None:
    """
    Write the trainable parameters and metadata to a new directory.

    :param model: Model whose parameters with ``requires_grad`` are saved.
    :param directory: Output directory; must not exist yet.
    :param metadata: JSON-serialisable information to store alongside.
    """
    directory.mkdir(parents=True)
    tensors = {
        name: param.detach().cpu().contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    save_file(tensors, str(directory / WEIGHTS_FILE))
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2))


def load_checkpoint(model: nn.Module, directory: Path) -> dict[str, Any]:
    """
    Copy a checkpoint's weights into ``model`` and return its metadata.

    :param model: Model with the same architecture as the one that was saved.
    :param directory: Checkpoint directory written by :func:`save_checkpoint`.

    :returns: The stored metadata.

    :raises KeyError: If the checkpoint names a parameter the model lacks.
    """
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in load_file(str(directory / WEIGHTS_FILE)).items():
            if name not in params:
                raise KeyError(f"checkpoint parameter {name} not in model")
            params[name].copy_(tensor)
    metadata: dict[str, Any] = json.loads((directory / METADATA_FILE).read_text())
    return metadata
