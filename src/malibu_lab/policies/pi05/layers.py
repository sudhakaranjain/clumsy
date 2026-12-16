"""
Building blocks that pi0.5 adds on top of stock Gemma.

Stock transformers has no adaptive RMSNorm or gated residual, the two pieces that let the
flow-matching time condition the action expert. Both follow openpi's patched Gemma exactly, so the
``lerobot/pi05_base`` weights load and behave as trained.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers.models.gemma.configuration_gemma import GemmaConfig as HFGemmaConfig
from transformers.models.gemma.modeling_gemma import (
    GemmaAttention,
    GemmaMLP,
    apply_rotary_pos_emb,
)


def sinusoidal_embedding(t: Tensor, dim: int, min_period: float, max_period: float) -> Tensor:
    """
    Embed scalar flow-matching times with sines and cosines of geometrically spaced periods.

    :param t: Times, shape ``(B,)``.
    :param dim: Embedding width (even).
    :param min_period: Shortest period.
    :param max_period: Longest period.

    :returns: Embeddings ``[sin(2πt/p), cos(2πt/p)]``, shape ``(B, dim)``, dtype of ``t``.

    :raises ValueError: If ``dim`` is odd or ``t`` is not 1-D.
    """
    if dim % 2:
        raise ValueError(f"dim must be even, got {dim}")
    if t.ndim != 1:
        raise ValueError(f"t must have shape (B,), got {tuple(t.shape)}")
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64, device=t.device)
    period = min_period * (max_period / min_period) ** fraction
    angle = (2 * math.pi / period)[None, :] * t[:, None]
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1).to(t.dtype)


def gated_residual(x: Tensor, y: Tensor, gate: Tensor) -> Tensor:
    """
    Add a branch output to the residual stream, scaled per feature by a gate.

    :param x: Residual stream, shape ``(B, L, D)``.
    :param y: Branch output (attention or MLP), same shape.
    :param gate: Gate from :class:`AdaRMSNorm`, broadcastable to ``x``.

    :returns: ``x + y * gate``.
    """
    return x + y * gate


class AdaRMSNorm(nn.Module):
    """
    RMS normalisation whose scale, shift and residual gate are predicted from a condition.

    Like FiLM: ``dense(cond)`` gives ``[scale, shift, gate]``; the output is
    ``rms_norm(x) * (1 + scale) + shift``, and ``gate`` scales the branch this norm feeds when it
    rejoins the residual stream.
    """

    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6) -> None:
        """
        Create the norm with zero modulation weights.

        :param dim: Feature width of ``x``.
        :param cond_dim: Width of the condition vector.
        :param eps: Added to the mean square before the square root.
        """
        super().__init__()
        self.eps = eps
        self.dense = nn.Linear(cond_dim, 3 * dim)
        # openpi starts every modulation at zero (an ordinary RMS norm); pretrained weights
        # overwrite this when loaded.
        nn.init.zeros_(self.dense.weight)

    def forward(self, x: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        """
        Normalise ``x`` and modulate it by ``cond``.

        :param x: Input, shape ``(B, L, dim)``.
        :param cond: Condition, shape ``(B, cond_dim)``.

        :returns: ``(normalised x, gate)``, both shaped and typed like ``x`` (gate broadcasts
            over ``L``).
        """
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        scale, shift, gate = self.dense(cond)[:, None, :].chunk(3, dim=-1)
        out = normed * (1 + scale.float()) + shift.float()
        return out.to(x.dtype), gate.to(x.dtype)


def project_qkv(
    attn: GemmaAttention, x: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Compute rotary-encoded queries, keys and values with a Gemma attention block's projections.

    :param attn: The block whose ``q_proj``, ``k_proj`` and ``v_proj`` to use.
    :param x: Normalised hidden states, shape ``(B, L, D)``.
    :param cos: Rotary cosines for these positions, shape ``(B, L, head_dim)``.
    :param sin: Rotary sines, same shape.

    :returns: ``q`` of shape ``(B, heads, L, head_dim)`` and ``k``, ``v`` of shape
        ``(B, kv_heads, L, head_dim)``.
    """
    shape = (*x.shape[:-1], -1, attn.head_dim)
    q = attn.q_proj(x).view(shape).transpose(1, 2)
    k = attn.k_proj(x).view(shape).transpose(1, 2)
    v = attn.v_proj(x).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    """
    Scaled dot-product attention where groups of query heads share key/value heads.

    :param q: Queries, shape ``(B, heads, L, head_dim)``.
    :param k: Keys, shape ``(B, kv_heads, S, head_dim)``.
    :param v: Values, same shape as ``k``.
    :param mask: ``True`` where query ``l`` may attend to key ``s``, shape ``(B, L, S)``. Every
        row needs at least one ``True``.

    :returns: Attention output with heads merged, shape ``(B, L, heads * head_dim)``.
    """
    out = F.scaled_dot_product_attention(
        q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask[:, None], enable_gqa=True
    )
    return out.transpose(1, 2).flatten(2)


class ExpertDecoderLayer(nn.Module):
    """
    One action-expert layer: a Gemma layer whose two norms are :class:`AdaRMSNorm`.

    Attribute names mirror the checkpoint (``self_attn.q_proj``, ``input_layernorm.dense``, ...).
    The forward pass lives in :class:`~malibu_lab.policies.pi05.expert.ExpertTransformer`, because
    attention spans this layer's tokens and the cached backbone tokens.
    """

    def __init__(self, config: HFGemmaConfig, layer_idx: int) -> None:
        """
        Create the layer's projections, MLP and adaptive norms.

        :param config: Hugging Face Gemma config of the expert.
        :param layer_idx: Index of this layer in the stack.
        """
        super().__init__()
        self.self_attn = GemmaAttention(config, layer_idx)
        self.mlp = GemmaMLP(config)
        self.input_layernorm = AdaRMSNorm(
            config.hidden_size, config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = AdaRMSNorm(
            config.hidden_size, config.hidden_size, config.rms_norm_eps
        )
