import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra (make setup)")
pytest.importorskip("lerobot", reason="needs the vla extra (make setup)")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from malibu_lab.policies.pi05 import Pi05Config  # noqa: E402
from malibu_lab.training import Pi05Collator  # noqa: E402
from malibu_lab.training.data import resize_with_pad  # noqa: E402

CFG = Pi05Config.tiny()


def test_resize_with_pad_keeps_aspect_ratio() -> None:
    images = torch.ones(1, 3, 20, 40)

    out = resize_with_pad(images, 20)

    assert out.shape == (1, 3, 20, 20)
    assert torch.all(out[..., 5:15, :] == 1) and torch.all(out[..., :5, :] == 0)


@pytest.mark.slow
def test_collator_builds_model_ready_batches(
    dataset: LeRobotDataset, collate: Pi05Collator
) -> None:
    batch = collate([dataset[i] for i in (0, 10, 20)])

    size = CFG.vision.image_size
    assert [img.shape for img in batch.images] == [(3, 3, size, size)] * 2
    assert all(img.min() >= -1 and img.max() <= 1 for img in batch.images)
    assert batch.actions.shape == (3, CFG.chunk_size, 8)
    assert batch.actions.abs().max() <= 1
    assert batch.tokens.shape == batch.token_mask.shape
