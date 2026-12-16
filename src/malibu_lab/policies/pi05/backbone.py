"""
The frozen vision-language backbone of pi0.5 and the container that pairs it with the expert.

The backbone is stock Hugging Face PaliGemma (SigLIP + Gemma 2B). We use its modules and weights
but not its ``forward``: stock PaliGemma divides image tokens by √width and stock Gemma
multiplies *all* input embeddings by √width, whereas pi0.5 scales only text embeddings. So
:meth:`PaliGemmaWithExpert.encode_prefix` runs the layers itself and keeps every layer's keys and
values for the action expert.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration, SiglipVisionConfig
from transformers.models.gemma.configuration_gemma import GemmaConfig as HFGemmaConfig

from malibu_lab.policies.pi05.config import GemmaConfig, Pi05Config
from malibu_lab.policies.pi05.expert import ActionExpert, PrefixCache
from malibu_lab.policies.pi05.layers import attend, project_qkv


def hf_gemma_config(config: GemmaConfig, vocab_size: int, eps: float) -> HFGemmaConfig:
    """
    Translate a :class:`GemmaConfig` into the Hugging Face config its modules are built from.

    :param config: Our size description.
    :param vocab_size: Text vocabulary size.
    :param eps: RMS-norm epsilon.

    :returns: The equivalent ``transformers`` Gemma config.
    """
    return HFGemmaConfig(
        vocab_size=vocab_size,
        hidden_size=config.width,
        intermediate_size=config.mlp_dim,
        num_hidden_layers=config.depth,
        num_attention_heads=config.num_heads,
        num_key_value_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        hidden_act="gelu_pytorch_tanh",
        rms_norm_eps=eps,
    )


def hf_paligemma_config(config: Pi05Config) -> PaliGemmaConfig:
    """
    Build the Hugging Face PaliGemma config for the backbone.

    :param config: pi0.5 configuration.

    :returns: Config for a SigLIP (no pooling head) + Gemma PaliGemma model.
    """
    vision = SiglipVisionConfig(
        hidden_size=config.vision.width,
        intermediate_size=config.vision.mlp_dim,
        num_hidden_layers=config.vision.depth,
        num_attention_heads=config.vision.num_heads,
        patch_size=config.vision.patch_size,
        image_size=config.vision.image_size,
        vision_use_head=False,
    )
    text = hf_gemma_config(config.language, config.vocab_size, config.rms_norm_eps)
    return PaliGemmaConfig(
        vision_config=vision.to_dict(),
        text_config=text.to_dict(),
        projection_dim=config.language.width,
        hidden_size=config.language.width,
    )


class PaliGemmaWithExpert(nn.Module):
    """
    The backbone (``paligemma``) and the action expert (``gemma_expert``) side by side.

    Attribute names mirror the ``lerobot/pi05_base`` checkpoint so it loads without renaming.
    """

    def __init__(self, config: Pi05Config) -> None:
        """
        Build both networks with random weights.

        :param config: pi0.5 configuration.
        """
        super().__init__()
        self.paligemma = PaliGemmaForConditionalGeneration(hf_paligemma_config(config))
        self.gemma_expert = ActionExpert(
            hf_gemma_config(config.expert, config.vocab_size, config.rms_norm_eps)
        )

    def encode_prefix(
        self, images: list[Tensor], tokens: Tensor, token_mask: Tensor
    ) -> PrefixCache:
        """
        Run the backbone over the images and the prompt, keeping each layer's keys and values.

        Prefix tokens attend bidirectionally to every real prefix token. They never see action
        tokens, so this cache is exactly what joint attention would compute.

        :param images: One tensor per camera, shape ``(B, 3, S, S)`` with values in ``[-1, 1]``.
        :param tokens: Prompt token ids, shape ``(B, T)``.
        :param token_mask: ``True`` for real tokens, ``False`` for padding, shape ``(B, T)``.

        :returns: The per-layer cache.
        """
        model = self.paligemma.model
        lm = model.language_model
        dtype = lm.embed_tokens.weight.dtype
        embeddings = [
            model.multi_modal_projector(model.vision_tower(img.to(dtype)).last_hidden_state)
            for img in images
        ]
        text = lm.embed_tokens(tokens)
        embeddings.append(text * math.sqrt(text.shape[-1]))
        x = torch.cat(embeddings, dim=1)

        image_mask = token_mask.new_ones(tokens.shape[0], x.shape[1] - tokens.shape[1])
        mask = torch.cat([image_mask, token_mask], dim=1)
        positions = mask.long().cumsum(dim=1) - 1
        cos, sin = lm.rotary_emb(x, positions)
        # Padding queries see every key so their softmax stays finite; no real token reads them.
        allowed = mask[:, None, :] | ~mask[:, :, None]

        keys, values = [], []
        for i, layer in enumerate(lm.layers):
            q, k, v = project_qkv(layer.self_attn, layer.input_layernorm(x), cos, sin)
            keys.append(k)
            values.append(v)
            if i == len(lm.layers) - 1:
                break  # The expert needs only this layer's keys and values.
            x = x + layer.self_attn.o_proj(attend(q, k, v, allowed))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return PrefixCache(keys, values, mask, mask.sum(dim=1))
