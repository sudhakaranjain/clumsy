from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra (make setup)")
pytest.importorskip("transformers", reason="needs the vla extra (make setup)")

from safetensors.torch import save_file  # noqa: E402
from torch import Tensor  # noqa: E402

from malibu_lab.policies.pi05 import Pi05Config, Pi05Policy, load_pi05_base  # noqa: E402
from malibu_lab.policies.pi05.weights import SKIPPED_KEYS, TIED_KEYS  # noqa: E402

CFG = Pi05Config.tiny()
EMBED_KEY = next(iter(TIED_KEYS))
LM_HEAD_KEY = TIED_KEYS[EMBED_KEY]
(EXPERT_HEAD_KEY,) = SKIPPED_KEYS


def checkpoint_tensors(model: Pi05Policy) -> dict[str, Tensor]:
    """A model's tensors laid out like lerobot/pi05_base: no embed_tokens, an expert LM head."""
    tensors = {k: v.clone().contiguous() for k, v in model.state_dict().items() if k != EMBED_KEY}
    tensors[EXPERT_HEAD_KEY] = torch.randn(CFG.vocab_size, CFG.expert.width)
    return tensors


@pytest.fixture(scope="module")
def source() -> Pi05Policy:
    torch.manual_seed(0)
    return Pi05Policy(CFG)


def save(tensors: dict[str, Tensor], tmp_path: Path) -> Path:
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    return path


def test_loads_every_tensor(source: Pi05Policy, tmp_path: Path) -> None:
    torch.manual_seed(1)
    target = Pi05Policy(CFG)

    load_pi05_base(target, save(checkpoint_tensors(source), tmp_path))

    expected = source.state_dict()
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, expected[key], msg=key)
    pg = target.backbone
    assert pg.model.language_model.embed_tokens.weight is pg.lm_head.weight


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_rejects_key_mismatch(source: Pi05Policy, tmp_path: Path, change: str) -> None:
    tensors = checkpoint_tensors(source)
    if change == "missing":
        del tensors["action_in_proj.weight"]
    else:
        tensors["extra.weight"] = torch.zeros(1)

    with pytest.raises(KeyError):
        load_pi05_base(Pi05Policy(CFG), save(tensors, tmp_path))


def test_rejects_shape_mismatch(source: Pi05Policy, tmp_path: Path) -> None:
    tensors = checkpoint_tensors(source)
    tensors["action_in_proj.bias"] = torch.zeros(3)

    with pytest.raises(ValueError):
        load_pi05_base(Pi05Policy(CFG), save(tensors, tmp_path))
