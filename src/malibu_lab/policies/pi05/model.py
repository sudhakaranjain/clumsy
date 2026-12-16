"""
The pi0.5 policy: a frozen PaliGemma backbone plus a flow-matching action expert.

Training teaches the expert a velocity field. For a clean action chunk ``a``, noise ``ε`` and a
time ``t ∈ (0, 1]``, the input is ``x_t = t·ε + (1 − t)·a`` and the target velocity is
``ε − a``; the loss is the mean squared error between predicted and target velocity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers import PaliGemmaForConditionalGeneration

from malibu_lab.policies.base import Policy
from malibu_lab.policies.pi05.backbone import PaliGemmaWithExpert
from malibu_lab.policies.pi05.config import Pi05Config
from malibu_lab.policies.pi05.layers import sinusoidal_embedding


@dataclass
class Pi05Batch:
    """
    Model-ready pi0.5 training batch.

    :ivar images: One tensor per camera, shape ``(B, 3, S, S)``, values in ``[-1, 1]``.
    :ivar tokens: Prompt token ids (instruction and discretised state), shape ``(B, T)``.
    :ivar token_mask: ``True`` for real tokens, ``False`` for padding, shape ``(B, T)``.
    :ivar actions: Normalised target action chunk, shape ``(B, chunk_size, action_dim)``.
    """

    images: list[Tensor]
    tokens: Tensor
    token_mask: Tensor
    actions: Tensor

    def to(self, device: torch.device) -> Self:
        """
        Return a copy whose tensors live on ``device``.

        :param device: Target device.

        :returns: The moved batch.
        """
        return type(self)(
            images=[img.to(device, non_blocking=True) for img in self.images],
            tokens=self.tokens.to(device, non_blocking=True),
            token_mask=self.token_mask.to(device, non_blocking=True),
            actions=self.actions.to(device, non_blocking=True),
        )


class Pi05Policy(Policy[Pi05Batch]):
    """
    pi0.5 with attribute paths that mirror the ``lerobot/pi05_base`` checkpoint.

    Randomness (noise and times) uses torch's global generator; seed it with ``torch.manual_seed``.
    """

    def __init__(self, config: Pi05Config) -> None:
        """
        Build the policy with random weights; see :func:`~malibu_lab.policies.pi05.load_pi05_base`.

        :param config: Architecture and flow-matching settings.
        """
        super().__init__()
        self.config = config
        self.paligemma_with_expert = PaliGemmaWithExpert(config)
        width = config.expert.width
        self.action_in_proj = nn.Linear(config.max_action_dim, width)
        self.action_out_proj = nn.Linear(width, config.max_action_dim)
        self.time_mlp_in = nn.Linear(width, width)
        self.time_mlp_out = nn.Linear(width, width)
        self._backbone_frozen = False

    @property
    def backbone(self) -> PaliGemmaForConditionalGeneration:
        """
        The vision-language backbone (SigLIP + Gemma).

        :returns: The Hugging Face PaliGemma module.
        """
        return self.paligemma_with_expert.paligemma

    def freeze_backbone(self, dtype: torch.dtype | None = None) -> None:
        """
        Stop training the backbone: no gradients, eval mode, optionally a smaller dtype.

        :param dtype: Cast the backbone to this dtype (e.g. ``torch.bfloat16``) if given.
        """
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        if dtype is not None:
            self.backbone.to(dtype)
        self._backbone_frozen = True

    def train(self, mode: bool = True) -> Self:
        """
        Set training mode, keeping a frozen backbone in eval mode.

        :param mode: ``True`` for training mode.

        :returns: This module.
        """
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        """
        Draw flow-matching times, skewed toward ``t = 1`` (mostly noise).

        :param batch_size: Number of times.
        :param device: Device of the result.

        :returns: Times in ``(0, 1]``, shape ``(B,)``, float32.
        """
        c = self.config
        beta = torch.distributions.Beta(
            torch.tensor(c.time_beta_alpha, device=device),
            torch.tensor(c.time_beta_beta, device=device),
        )
        return beta.sample((batch_size,)).float() * c.time_scale + c.time_offset

    def flow_matching_errors(
        self, batch: Pi05Batch, noise: Tensor | None = None, time: Tensor | None = None
    ) -> Tensor:
        """
        Squared error between predicted and target velocity for every element of every chunk.

        :param batch: Inputs and normalised target actions.
        :param noise: Noise ``ε`` of shape ``(B, chunk_size, max_action_dim)``; sampled if omitted.
        :param time: Times of shape ``(B,)``; sampled if omitted.

        :returns: Errors of shape ``(B, chunk_size, action_dim)`` (padding dimensions dropped).

        :raises ValueError: If the action chunk has the wrong length or too many dimensions.
        """
        c = self.config
        batch_size, chunk, action_dim = batch.actions.shape
        if chunk != c.chunk_size or action_dim > c.max_action_dim:
            raise ValueError(
                f"actions must be (B, {c.chunk_size}, <= {c.max_action_dim}), "
                f"got {tuple(batch.actions.shape)}"
            )
        device = batch.actions.device
        actions = F.pad(batch.actions.float(), (0, c.max_action_dim - action_dim))
        if noise is None:
            noise = torch.randn_like(actions)
        if time is None:
            time = self.sample_time(batch_size, device)
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions
        target = noise - actions

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self._backbone_frozen):
            prefix = self.paligemma_with_expert.encode_prefix(
                batch.images, batch.tokens, batch.token_mask
            )

        tokens = self.action_in_proj(x_t)
        time_emb = sinusoidal_embedding(time, tokens.shape[-1], c.min_period, c.max_period)
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time_emb))))
        positions = prefix.next_position[:, None] + torch.arange(chunk, device=device)
        cos, sin = self.backbone.model.language_model.rotary_emb(tokens, positions)
        out: Tensor = self.paligemma_with_expert.gemma_expert(tokens, cond, prefix, cos, sin)
        velocity: Tensor = self.action_out_proj(out.float()).float()
        return (velocity - target).pow(2)[..., :action_dim]

    def compute_loss(self, batch: Pi05Batch) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Mean flow-matching error over the batch, chunk and real action dimensions.

        :param batch: Inputs and normalised target actions.

        :returns: The loss, and metrics ``loss`` plus ``loss_dim_<i>`` for each action dimension.
        """
        errors = self.flow_matching_errors(batch)
        loss = errors.mean()
        per_dim = errors.detach().mean(dim=(0, 1))
        metrics = {"loss": loss.detach()}
        metrics.update({f"loss_dim_{i}": value for i, value in enumerate(per_dim)})
        return loss, metrics
