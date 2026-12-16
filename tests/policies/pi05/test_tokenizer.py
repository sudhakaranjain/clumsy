import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra: make setup-vla")
pytest.importorskip("sentencepiece", reason="needs the vla extra: make setup-vla")

from clumsy.policies.pi05.tokenizer import (  # noqa: E402
    Pi05Tokenizer,
    build_prompt,
    discretize_state,
)


def test_discretize_state_bin_edges() -> None:
    state = np.array([-1.0, -0.9999, 0.0, 0.9999, 1.0])

    np.testing.assert_array_equal(discretize_state(state), [0, 0, 128, 255, 255])


def test_discretize_state_rejects_unnormalised_values() -> None:
    with pytest.raises(ValueError):
        discretize_state(np.array([1.5]))


def test_build_prompt_format() -> None:
    prompt = build_prompt("  put_the red cube\nin the box ", np.array([-1.0, 0.0, 1.0]))

    assert prompt == "Task: put the red cube in the box, State: 0 128 255;\nAction: "


def test_tokenizer_pads_on_the_right_after_bos(tiny_tokenizer: Pi05Tokenizer) -> None:
    states = torch.zeros(2, 16)
    instructions = ["put the red cube in the box", "put the cube"]

    tokens, mask = tiny_tokenizer(instructions, states)

    lengths = mask.sum(dim=1)
    assert lengths[0] > lengths[1]
    assert tokens.shape == mask.shape == (2, int(lengths[0]))
    assert torch.all(tokens[:, 0] == 2)
    assert torch.all(tokens[~mask] == 0)
    assert torch.all(mask[1, : lengths[1]]) and not torch.any(mask[1, lengths[1] :])
    decoded = tiny_tokenizer._sp.decode(tokens[1, 1 : lengths[1]].tolist())
    assert decoded == build_prompt(instructions[1], states[1].numpy())


def test_tokenizer_rejects_batch_size_mismatch(tiny_tokenizer: Pi05Tokenizer) -> None:
    with pytest.raises(ValueError):
        tiny_tokenizer(["one"], torch.zeros(2, 16))
