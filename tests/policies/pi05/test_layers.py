import math

import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra: make setup-vla")
pytest.importorskip("transformers", reason="needs the vla extra: make setup-vla")

from clumsy.policies.pi05.layers import (  # noqa: E402
    AdaRMSNorm,
    attend,
    gated_residual,
    sinusoidal_embedding,
)


def test_ada_rms_norm_matches_hand_computation() -> None:
    torch.manual_seed(0)
    norm = AdaRMSNorm(dim=4, cond_dim=3, eps=1e-6)
    torch.nn.init.normal_(norm.dense.weight)
    x = torch.randn(2, 5, 4)
    cond = torch.randn(2, 3)

    out, gate = norm(x, cond)

    scale, shift, expected_gate = norm.dense(cond).chunk(3, dim=-1)
    rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = x / rms * (1 + scale[:, None]) + shift[:, None]
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(gate, expected_gate[:, None].expand_as(gate))
    assert gate.shape == (2, 1, 4)


def test_ada_rms_norm_starts_as_plain_rms_norm() -> None:
    norm = AdaRMSNorm(dim=4, cond_dim=3)
    torch.nn.init.zeros_(norm.dense.bias)
    x = torch.randn(1, 2, 4)

    out, gate = norm(x, torch.randn(1, 3))

    torch.testing.assert_close(out, x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
    assert torch.all(gate == 0)


def test_gated_residual() -> None:
    x, y = torch.ones(1, 2, 3), torch.full((1, 2, 3), 2.0)
    gate = torch.tensor([[[0.0, 0.5, 1.0]]])

    torch.testing.assert_close(gated_residual(x, y, gate), torch.tensor([[[1.0, 2.0, 3.0]] * 2]))


def test_sinusoidal_embedding_values() -> None:
    t = torch.tensor([0.0, 0.25])

    emb = sinusoidal_embedding(t, dim=4, min_period=1.0, max_period=4.0)

    # Periods 1 and 4: angles 2πt and 2πt/4.
    angles = torch.tensor([[0.0, 0.0], [2 * math.pi * 0.25, 2 * math.pi * 0.25 / 4]])
    torch.testing.assert_close(emb, torch.cat([angles.sin(), angles.cos()], dim=1))
    assert emb.dtype == t.dtype


@pytest.mark.parametrize("dim, t", [(3, torch.zeros(2)), (4, torch.zeros(2, 1))])
def test_sinusoidal_embedding_rejects_bad_input(dim: int, t: "torch.Tensor") -> None:
    with pytest.raises(ValueError):
        sinusoidal_embedding(t, dim, 1.0, 4.0)


def test_attend_shares_kv_heads_and_respects_mask() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 2, 3, 4)
    k, v = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4)
    mask = torch.tensor([[[True, False, False], [True, True, False], [True, True, True]]])

    out = attend(q, k, v, mask)

    assert out.shape == (1, 3, 8)
    # The first query sees only the first key, so its output is that key's value in both heads.
    torch.testing.assert_close(out[0, 0], v[0, 0, 0].repeat(2))
