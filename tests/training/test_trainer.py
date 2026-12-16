from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra (make setup)")
pytest.importorskip("lerobot", reason="needs the vla extra (make setup)")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from malibu_lab.policies.pi05 import Pi05Config, Pi05Policy  # noqa: E402
from malibu_lab.training import (  # noqa: E402
    Pi05Collator,
    TrainConfig,
    Trainer,
    learning_rate,
    load_checkpoint,
    make_dataloader,
)

CFG = Pi05Config.tiny()


def test_learning_rate_schedule() -> None:
    cfg = TrainConfig(steps=100, warmup_steps=10, peak_lr=1.0, final_lr=0.1)
    lrs = [learning_rate(step, cfg) for step in range(cfg.steps)]

    assert all(a < b for a, b in zip(lrs[:10], lrs[1:11], strict=True))
    assert lrs[10] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:], strict=False))
    assert learning_rate(cfg.steps, cfg) == pytest.approx(0.1)


@pytest.mark.slow
def test_trainer_logs_checkpoints_and_restores(
    dataset: LeRobotDataset, collate: Pi05Collator, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    policy = Pi05Policy(CFG)
    policy.freeze_backbone()
    cfg = TrainConfig(steps=4, batch_size=2, log_freq=2, save_freq=2, num_workers=0, warmup_steps=1)
    out = tmp_path / "run"

    trainer = Trainer(
        policy, make_dataloader(dataset, collate, cfg), cfg, out, torch.device("cpu"), {"x": 1}
    )
    trainer.fit()

    assert list((out / "tensorboard").glob("events.out.tfevents.*"))
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == ["000002", "000004"]
    restored = Pi05Policy(CFG)
    metadata = load_checkpoint(restored, out / "checkpoints" / "000004")
    assert metadata["x"] == 1 and metadata["step"] == 4
    trained = dict(policy.named_parameters())
    for name, param in restored.named_parameters():
        if trained[name].requires_grad:
            torch.testing.assert_close(param, trained[name], msg=name)
    with pytest.raises(FileExistsError):
        Trainer(policy, [], cfg, out, torch.device("cpu"), {})


def test_trainer_rejects_policy_without_trainable_parameters(tmp_path: Path) -> None:
    policy = Pi05Policy(CFG)
    policy.requires_grad_(False)

    with pytest.raises(ValueError):
        Trainer(
            policy, [], replace(TrainConfig(), steps=1), tmp_path / "run", torch.device("cpu"), {}
        )
