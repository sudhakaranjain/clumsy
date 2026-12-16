"""
Load the public ``lerobot/pi05_base`` checkpoint into :class:`~malibu_lab.policies.pi05.Pi05Policy`.

Our attribute paths mirror the checkpoint's tensor names, so loading is a name-for-name copy with
two exceptions: the expert's language-model head (unused) is skipped, and the text embedding is
read through ``paligemma.lm_head.weight``, the only name the file stores the tied tensor under.
"""

from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from malibu_lab.policies.pi05.model import Pi05Policy

PI05_BASE_REPO = "lerobot/pi05_base"
SKIPPED_KEYS = frozenset({"paligemma_with_expert.gemma_expert.lm_head.weight"})
TIED_KEYS = {
    # model key filled by tying -> file key holding the tensor
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight": (
        "paligemma_with_expert.paligemma.lm_head.weight"
    ),
}


def download_pi05_base(repo_id: str = PI05_BASE_REPO) -> Path:
    """
    Download (or reuse the cached copy of) the pretrained pi0.5 weights. No token needed.

    :param repo_id: Hugging Face model repository.

    :returns: Path of the local ``model.safetensors``.
    """
    return Path(hf_hub_download(repo_id, "model.safetensors"))


def load_pi05_base(model: Pi05Policy, path: Path) -> None:
    """
    Copy every tensor of a pi0.5 checkpoint into ``model``, one tensor at a time.

    Streaming from the memory-mapped file keeps peak RAM near the model size instead of double.

    :param model: Freshly built policy whose config matches the checkpoint.
    :param path: Path of the ``model.safetensors`` file.

    :raises KeyError: If the file lacks a model tensor or has a tensor the model lacks.
    :raises ValueError: If a tensor's shape differs from the model's.
    """
    params = model.state_dict(keep_vars=True)
    with torch.no_grad(), safe_open(str(path), framework="pt") as f:
        file_keys = set(f.keys()) - SKIPPED_KEYS
        missing = set(params) - file_keys - set(TIED_KEYS)
        unexpected = file_keys - set(params)
        if missing or unexpected:
            raise KeyError(
                f"checkpoint mismatch: missing {sorted(missing)[:5]} ({len(missing)}), "
                f"unexpected {sorted(unexpected)[:5]} ({len(unexpected)})"
            )
        for key in sorted(file_keys):
            target = params[key]
            tensor = f.get_tensor(key)
            if tensor.shape != target.shape:
                raise ValueError(
                    f"{key}: checkpoint {tuple(tensor.shape)}, model {tuple(target.shape)}"
                )
            target.copy_(tensor)
    for model_key, file_key in TIED_KEYS.items():
        if params[model_key].data_ptr() != params[file_key].data_ptr():
            raise ValueError(f"{model_key} is not tied to {file_key}")
