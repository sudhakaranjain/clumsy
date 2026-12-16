import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra (make setup)")

from malibu_lab.policies.pi05.normalize import QuantileNormalizer  # noqa: E402


@pytest.fixture
def normalizer() -> QuantileNormalizer:
    rng = np.random.default_rng(0)
    states = rng.uniform(0.0, 10.0, size=(10_000, 2))
    actions = rng.uniform(-2.0, 2.0, size=(10_000, 3))
    return QuantileNormalizer.fit(states, actions)


def test_percentiles_map_to_unit_range(normalizer: QuantileNormalizer) -> None:
    low = torch.tensor(normalizer.state_low)
    high = torch.tensor(normalizer.state_high)

    torch.testing.assert_close(normalizer.normalize_state(low), -torch.ones(2), atol=1e-5, rtol=0)
    torch.testing.assert_close(normalizer.normalize_state(high), torch.ones(2), atol=1e-5, rtol=0)
    np.testing.assert_allclose(normalizer.state_low, [0.1, 0.1], atol=0.05)


def test_values_beyond_the_percentiles_are_clipped(normalizer: QuantileNormalizer) -> None:
    out = normalizer.normalize_action(torch.tensor([[-100.0, 0.0, 100.0]]))

    assert out[0, 0] == -1.0 and out[0, 2] == 1.0


def test_action_round_trip_inside_range(normalizer: QuantileNormalizer) -> None:
    actions = torch.tensor([[-1.5, 0.0, 1.5]])

    restored = normalizer.unnormalize_action(normalizer.normalize_action(actions))

    torch.testing.assert_close(restored, actions, atol=1e-5, rtol=0)


def test_dict_round_trip(normalizer: QuantileNormalizer) -> None:
    assert QuantileNormalizer.from_dict(normalizer.to_dict()) == normalizer
