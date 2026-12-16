"""
Fine-tune pi0.5 (frozen backbone, trained action expert) on a recorded LeRobot dataset.

Usage: ``uv run python scripts/train_pi05.py --data data/pick_place --out outputs/train/run1``
(or ``make train-smoke`` for a tiny random model on CPU).
"""

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import tyro

from malibu_lab.policies.pi05 import (
    Pi05Config,
    Pi05Policy,
    Pi05Tokenizer,
    download_pi05_base,
    load_pi05_base,
)
from malibu_lab.policies.pi05.weights import PI05_BASE_REPO
from malibu_lab.training import (
    DEFAULT_TRAIN_CONFIG,
    Pi05Collator,
    Trainer,
    fit_normalizer,
    load_train_config,
    make_dataloader,
    open_dataset,
)


@dataclass(frozen=True)
class Args:
    """
    Train pi0.5 on a dataset.

    :ivar data: LeRobot dataset directory.
    :ivar out: New run directory for TensorBoard logs and checkpoints.
    :ivar config: Training YAML.
    :ivar tiny: Train a tiny randomly initialised model instead of pi05_base (smoke tests).
    :ivar steps: Override the number of steps in the config.
    :ivar num_workers: Override the number of data-loading workers in the config.
    :ivar device: ``cuda`` or ``cpu``; defaults to CUDA when available.
    """

    data: Path
    out: Path
    config: Path = DEFAULT_TRAIN_CONFIG
    tiny: bool = False
    steps: int | None = None
    num_workers: int | None = None
    device: str | None = None


def main(args: Args) -> None:
    """
    Build the data pipeline and the model, then train.

    :param args: Command-line arguments.

    :raises FileExistsError: If the run directory already exists.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; choose a new run directory")
    cfg = load_train_config(args.config)
    if args.steps is not None:
        cfg = replace(cfg, steps=args.steps)
    if args.num_workers is not None:
        cfg = replace(cfg, num_workers=args.num_workers)
    torch.manual_seed(cfg.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model_cfg = Pi05Config.tiny() if args.tiny else Pi05Config()
    dataset = open_dataset(args.data, model_cfg.chunk_size)
    normalizer = fit_normalizer(dataset)
    camera_keys = tuple(dataset.meta.camera_keys)
    collate = Pi05Collator(Pi05Tokenizer.download(), normalizer, camera_keys, model_cfg)

    with torch.device(device):
        policy = Pi05Policy(model_cfg)
    if not args.tiny:
        load_pi05_base(policy, download_pi05_base())
    policy.freeze_backbone(cfg.torch_backbone_dtype)

    metadata = {
        "pi05_config": asdict(model_cfg),
        "pretrained": None if args.tiny else PI05_BASE_REPO,
        "normalizer": normalizer.to_dict(),
        "camera_keys": list(camera_keys),
        "dataset": str(args.data),
    }
    loader = make_dataloader(dataset, collate, cfg)
    Trainer(policy, loader, cfg, args.out, device, metadata).fit()


if __name__ == "__main__":
    main(tyro.cli(Args))
