import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra (make setup)")
pytest.importorskip("transformers", reason="needs the vla extra (make setup)")

import torch.nn.functional as F  # noqa: E402, N812
from torch import Tensor  # noqa: E402

from malibu_lab.policies.pi05 import Pi05Batch, Pi05Config, Pi05Policy  # noqa: E402
from malibu_lab.policies.pi05.layers import (  # noqa: E402
    attend,
    gated_residual,
    project_qkv,
    sinusoidal_embedding,
)

CFG = Pi05Config.tiny()
ACTION_DIM = 8


@pytest.fixture(scope="module")
def model() -> Pi05Policy:
    torch.manual_seed(0)
    model = Pi05Policy(CFG)
    # Random adaptive-norm weights so the time conditioning matters in these tests.
    for name, param in model.named_parameters():
        if name.endswith("dense.weight"):
            torch.nn.init.normal_(param, std=0.02)
    model.freeze_backbone()
    return model


def make_batch(seed: int = 0, lengths: tuple[int, ...] = (7, 5)) -> Pi05Batch:
    gen = torch.Generator().manual_seed(seed)
    size, batch, width = CFG.vision.image_size, len(lengths), max(lengths)
    tokens = torch.randint(1, 1000, (batch, width), generator=gen)
    mask = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    return Pi05Batch(
        images=[torch.rand(batch, 3, size, size, generator=gen) * 2 - 1 for _ in range(2)],
        tokens=tokens * mask,
        token_mask=mask,
        actions=torch.rand(batch, CFG.chunk_size, ACTION_DIM, generator=gen) * 2 - 1,
    )


def fixed_noise_and_time(batch: Pi05Batch) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(1)
    b = batch.actions.shape[0]
    noise = torch.randn(b, CFG.chunk_size, CFG.max_action_dim, generator=gen)
    return noise, torch.rand(b, generator=gen)


def naive_errors(model: Pi05Policy, batch: Pi05Batch, noise: Tensor, time: Tensor) -> Tensor:
    """Joint attention over the full [prefix; actions] sequence, as openpi computes it."""
    pg = model.backbone.model
    lm, expert = pg.language_model, model.paligemma_with_expert.gemma_expert.model
    actions = F.pad(batch.actions, (0, CFG.max_action_dim - ACTION_DIM))
    t = time[:, None, None]
    x_t = t * noise + (1 - t) * actions

    images = [pg.multi_modal_projector(pg.vision_tower(i).last_hidden_state) for i in batch.images]
    text = lm.embed_tokens(batch.tokens) * math.sqrt(CFG.language.width)
    prefix = torch.cat([*images, text], dim=1)
    suffix = model.action_in_proj(x_t)
    emb = sinusoidal_embedding(time, CFG.expert.width, CFG.min_period, CFG.max_period)
    cond = F.silu(model.time_mlp_out(F.silu(model.time_mlp_in(emb))))

    b, p, s = prefix.shape[0], prefix.shape[1], suffix.shape[1]
    valid = torch.cat(
        [
            torch.ones(b, p - batch.tokens.shape[1], dtype=torch.bool),
            batch.token_mask,
            torch.ones(b, s, dtype=torch.bool),
        ],
        dim=1,
    )
    block = torch.tensor([0] * p + [1] + [0] * (s - 1)).cumsum(0)
    allowed = (block[None, :] <= block[:, None])[None] & valid[:, None, :] & valid[:, :, None]
    allowed |= ~valid[:, :, None]
    positions = valid.long().cumsum(1) - 1
    cos, sin = lm.rotary_emb(prefix, positions)

    for lp, le in zip(lm.layers, expert.layers, strict=True):
        hp = lp.input_layernorm(prefix)
        hs, gate = le.input_layernorm(suffix, cond)
        qp, kp, vp = project_qkv(lp.self_attn, hp, cos[:, :p], sin[:, :p])
        qs, ks, vs = project_qkv(le.self_attn, hs, cos[:, p:], sin[:, p:])
        out = attend(
            torch.cat([qp, qs], 2), torch.cat([kp, ks], 2), torch.cat([vp, vs], 2), allowed
        )
        prefix = prefix + lp.self_attn.o_proj(out[:, :p])
        prefix = prefix + lp.mlp(lp.post_attention_layernorm(prefix))
        suffix = gated_residual(suffix, le.self_attn.o_proj(out[:, p:]), gate)
        hs, gate = le.post_attention_layernorm(suffix, cond)
        suffix = gated_residual(suffix, le.mlp(hs), gate)
    out, _ = expert.norm(suffix, cond)
    velocity = model.action_out_proj(out)
    return (velocity - (noise - actions)).pow(2)[..., :ACTION_DIM]


def test_cached_prefix_equals_joint_attention(model: Pi05Policy) -> None:
    batch = make_batch()
    noise, time = fixed_noise_and_time(batch)

    with torch.no_grad():
        ours = model.flow_matching_errors(batch, noise, time)
        reference = naive_errors(model, batch, noise, time)

    assert ours.shape == (2, CFG.chunk_size, ACTION_DIM)
    torch.testing.assert_close(ours, reference, rtol=1e-4, atol=1e-5)


def test_padding_tokens_do_not_change_the_loss(model: Pi05Policy) -> None:
    batch = make_batch()
    padded = replace(
        batch,
        tokens=F.pad(batch.tokens, (0, 3)),
        token_mask=F.pad(batch.token_mask, (0, 3)),
    )
    noise, time = fixed_noise_and_time(batch)

    with torch.no_grad():
        torch.testing.assert_close(
            model.flow_matching_errors(padded, noise, time),
            model.flow_matching_errors(batch, noise, time),
        )


def test_time_conditions_the_prediction(model: Pi05Policy) -> None:
    batch = make_batch()
    noise, time = fixed_noise_and_time(batch)

    with torch.no_grad():
        a = model.flow_matching_errors(batch, noise, time)
        b = model.flow_matching_errors(batch, noise, time * 0.5)

    assert not torch.allclose(a, b)


def test_only_expert_and_heads_get_gradients(model: Pi05Policy) -> None:
    model.zero_grad(set_to_none=True)
    loss, metrics = model.compute_loss(make_batch())
    loss.backward()

    for name, param in model.named_parameters():
        in_backbone = name.startswith("paligemma_with_expert.paligemma.")
        assert param.requires_grad != in_backbone, name
        if not in_backbone:
            assert param.grad is not None, name
    assert torch.isfinite(loss)
    assert set(metrics) == {"loss"} | {f"loss_dim_{i}" for i in range(ACTION_DIM)}


def test_train_mode_keeps_frozen_backbone_in_eval(model: Pi05Policy) -> None:
    model.train()

    assert not model.backbone.training
    assert model.paligemma_with_expert.gemma_expert.training


def test_freeze_backbone_casts_dtype() -> None:
    model = Pi05Policy(CFG)
    model.freeze_backbone(torch.bfloat16)

    assert {p.dtype for p in model.backbone.parameters()} == {torch.bfloat16}
    assert model.action_in_proj.weight.dtype == torch.float32
    loss, _ = model.compute_loss(make_batch())
    assert torch.isfinite(loss)


def test_rejects_wrong_chunk_length(model: Pi05Policy) -> None:
    batch = make_batch()
    with pytest.raises(ValueError):
        model.flow_matching_errors(replace(batch, actions=batch.actions[:, :-1]))


@pytest.mark.slow
def test_tiny_model_overfits_one_batch() -> None:
    torch.manual_seed(0)
    model = Pi05Policy(CFG)
    model.freeze_backbone()
    batch = make_batch()
    noise, time = fixed_noise_and_time(batch)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    # Fixed noise and time turn the loss into an ordinary regression target to memorise.
    losses = []
    for _ in range(150):
        loss = model.flow_matching_errors(batch, noise, time).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < 0.5 * losses[0]
