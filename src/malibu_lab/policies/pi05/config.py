"""Architecture and flow-matching settings of the pi0.5 policy."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VisionConfig:
    """
    Size of the SigLIP vision encoder.

    :ivar width: Token width.
    :ivar depth: Number of transformer layers.
    :ivar mlp_dim: Hidden width of each MLP.
    :ivar num_heads: Attention heads.
    :ivar patch_size: Side of the square image patches, in pixels.
    :ivar image_size: Side of the square input image, in pixels.
    """

    width: int = 1152
    depth: int = 27
    mlp_dim: int = 4304
    num_heads: int = 16
    patch_size: int = 14
    image_size: int = 224

    @property
    def num_tokens(self) -> int:
        """
        Tokens produced per image (one per patch).

        :returns: ``(image_size // patch_size) ** 2``.
        """
        return (self.image_size // self.patch_size) ** 2


@dataclass(frozen=True)
class GemmaConfig:
    """
    Size of a Gemma decoder stack.

    :ivar width: Residual-stream width.
    :ivar depth: Number of decoder layers.
    :ivar mlp_dim: Hidden width of each gated MLP.
    :ivar num_heads: Query heads.
    :ivar num_kv_heads: Key/value heads (shared by groups of query heads).
    :ivar head_dim: Width of each attention head.
    """

    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


def _gemma_2b() -> GemmaConfig:
    return GemmaConfig(
        width=2048, depth=18, mlp_dim=16384, num_heads=8, num_kv_heads=1, head_dim=256
    )


def _gemma_300m() -> GemmaConfig:
    return GemmaConfig(
        width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256
    )


@dataclass(frozen=True)
class Pi05Config:
    """
    Full pi0.5 configuration. Defaults match the ``lerobot/pi05_base`` checkpoint.

    :ivar vision: SigLIP encoder size.
    :ivar language: Gemma backbone size (reads images and the prompt).
    :ivar expert: Action-expert size (denoises the action chunk).
    :ivar vocab_size: Text vocabulary size of the PaliGemma tokenizer.
    :ivar chunk_size: Actions predicted per forward pass.
    :ivar max_state_dim: Robot state is zero-padded to this many dimensions.
    :ivar max_action_dim: Actions are zero-padded to this many dimensions.
    :ivar time_beta_alpha: ``alpha`` of the Beta distribution flow-matching times come from.
    :ivar time_beta_beta: ``beta`` of that distribution.
    :ivar time_scale: Factor applied to each Beta sample.
    :ivar time_offset: Offset added after scaling, keeping ``t`` inside ``(0, 1]``.
    :ivar min_period: Shortest period of the sinusoidal time embedding.
    :ivar max_period: Longest period of the sinusoidal time embedding.
    :ivar rms_norm_eps: Epsilon of every RMS norm.
    """

    vision: VisionConfig = field(default_factory=VisionConfig)
    language: GemmaConfig = field(default_factory=_gemma_2b)
    expert: GemmaConfig = field(default_factory=_gemma_300m)
    vocab_size: int = 257152
    chunk_size: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32
    time_beta_alpha: float = 1.5
    time_beta_beta: float = 1.0
    time_scale: float = 0.999
    time_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        """
        Check that the configuration describes a buildable model.

        :raises ValueError: If the two Gemma stacks cannot attend jointly (different depth or
            head layout), or the image size is not a multiple of the patch size.
        """
        lang, exp = self.language, self.expert
        # Both streams' queries, keys and values are concatenated per layer, so the layer count
        # and the head layout must agree.
        if (lang.depth, lang.num_heads, lang.num_kv_heads, lang.head_dim) != (
            exp.depth,
            exp.num_heads,
            exp.num_kv_heads,
            exp.head_dim,
        ):
            raise ValueError("language and expert need the same depth and attention head layout")
        if self.vision.image_size % self.vision.patch_size:
            raise ValueError("vision.image_size must be a multiple of vision.patch_size")

    @classmethod
    def tiny(cls) -> Pi05Config:
        """
        Return a few-million-parameter model with the full vocabulary, for tests and smoke runs.

        :returns: A config with tiny widths and depths.
        """
        return cls(
            vision=VisionConfig(
                width=32, depth=2, mlp_dim=64, num_heads=2, patch_size=14, image_size=28
            ),
            language=GemmaConfig(
                width=64, depth=2, mlp_dim=128, num_heads=2, num_kv_heads=1, head_dim=16
            ),
            expert=GemmaConfig(
                width=32, depth=2, mlp_dim=64, num_heads=2, num_kv_heads=1, head_dim=16
            ),
            chunk_size=4,
            max_state_dim=16,
            max_action_dim=16,
        )
