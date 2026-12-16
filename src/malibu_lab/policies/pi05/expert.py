"""
The action expert: a small Gemma that denoises an action chunk while reading the backbone.

At every layer the expert's queries attend to the backbone's cached keys and values (the images
and the prompt) plus the expert's own keys and values (all action tokens). Its norms are
adaptive, so the flow-matching time ``t`` modulates every layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from transformers.models.gemma.configuration_gemma import GemmaConfig as HFGemmaConfig

from malibu_lab.policies.pi05.layers import (
    AdaRMSNorm,
    ExpertDecoderLayer,
    attend,
    gated_residual,
    project_qkv,
)


@dataclass
class PrefixCache:
    """
    What the action expert needs from the backbone: every layer's keys and values.

    :ivar keys: Per layer, rotary-encoded keys of shape ``(B, kv_heads, P, head_dim)``.
    :ivar values: Per layer, values of the same shape.
    :ivar mask: ``True`` for real (non-padding) prefix tokens, shape ``(B, P)``.
    :ivar next_position: Rotary position of the first action token, shape ``(B,)``.
    """

    keys: list[Tensor]
    values: list[Tensor]
    mask: Tensor
    next_position: Tensor


class ExpertTransformer(nn.Module):
    """The expert's decoder layers and final adaptive norm."""

    def __init__(self, config: HFGemmaConfig) -> None:
        """
        Create the layer stack and final norm.

        :param config: Hugging Face Gemma config of the expert.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            ExpertDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = AdaRMSNorm(config.hidden_size, config.hidden_size, config.rms_norm_eps)

    def forward(
        self, x: Tensor, cond: Tensor, prefix: PrefixCache, cos: Tensor, sin: Tensor
    ) -> Tensor:
        """
        Run the action tokens through every layer.

        :param x: Action-token embeddings, shape ``(B, L, D)``.
        :param cond: Time conditioning for the adaptive norms, shape ``(B, D)``.
        :param prefix: Backbone keys and values, one entry per layer.
        :param cos: Rotary cosines for the action positions, shape ``(B, L, head_dim)``.
        :param sin: Rotary sines, same shape.

        :returns: Normalised output tokens, shape ``(B, L, D)``.

        :raises ValueError: If the prefix has a different number of layers.
        """
        if len(prefix.keys) != len(self.layers):
            raise ValueError(f"prefix has {len(prefix.keys)} layers, expert {len(self.layers)}")
        batch, length = x.shape[:2]
        # Action tokens see every real prefix token and every action token.
        allowed = torch.cat(
            [
                prefix.mask[:, None, :].expand(batch, length, -1),
                prefix.mask.new_ones(batch, length, length),
            ],
            dim=2,
        )
        layers = cast(list[ExpertDecoderLayer], list(self.layers))
        for layer, prefix_k, prefix_v in zip(layers, prefix.keys, prefix.values, strict=True):
            h, gate = layer.input_layernorm(x, cond)
            q, k, v = project_qkv(layer.self_attn, h, cos, sin)
            k = torch.cat([prefix_k.to(k.dtype), k], dim=2)
            v = torch.cat([prefix_v.to(v.dtype), v], dim=2)
            x = gated_residual(x, layer.self_attn.o_proj(attend(q, k, v, allowed)), gate)
            h, gate = layer.post_attention_layernorm(x, cond)
            x = gated_residual(x, layer.mlp(h), gate)
        out: Tensor = self.norm(x, cond)[0]
        return out


class ActionExpert(nn.Module):
    """Wrapper whose only job is the ``model`` attribute level the checkpoint's paths contain."""

    def __init__(self, config: HFGemmaConfig) -> None:
        """
        Create the wrapped transformer.

        :param config: Hugging Face Gemma config of the expert.
        """
        super().__init__()
        self.model = ExpertTransformer(config)

    def forward(
        self, x: Tensor, cond: Tensor, prefix: PrefixCache, cos: Tensor, sin: Tensor
    ) -> Tensor:
        """
        Delegate to :meth:`ExpertTransformer.forward`.

        :param x: Action-token embeddings, shape ``(B, L, D)``.
        :param cond: Time conditioning, shape ``(B, D)``.
        :param prefix: Backbone keys and values.
        :param cos: Rotary cosines for the action positions.
        :param sin: Rotary sines for the action positions.

        :returns: Normalised output tokens, shape ``(B, L, D)``.
        """
        out: Tensor = self.model(x, cond, prefix, cos, sin)
        return out
