"""The training loop: AdamW with warm-up and cosine decay, TensorBoard logging, checkpoints."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter

from malibu_lab.policies.base import Batch, Policy
from malibu_lab.training.checkpoint import save_checkpoint
from malibu_lab.training.config import TrainConfig

logger = logging.getLogger(__name__)


def learning_rate(step: int, config: TrainConfig) -> float:
    """
    Learning rate at an optimiser step: linear warm-up, then cosine decay to ``final_lr``.

    :param step: Zero-based optimiser step.
    :param config: Schedule settings.

    :returns: The learning rate.
    """
    if step < config.warmup_steps:
        return config.peak_lr * (step + 1) / (config.warmup_steps + 1)
    decay_steps = max(config.steps - config.warmup_steps, 1)
    progress = min((step - config.warmup_steps) / decay_steps, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.final_lr + (config.peak_lr - config.final_lr) * cosine


def _forever[T](loader: Iterable[T]) -> Iterator[T]:
    while True:
        yield from loader


class Trainer[BatchT: Batch]:
    """
    Train the parameters of a policy that require gradients.

    Writes ``<out_dir>/tensorboard/`` (loss, per-dimension loss, learning rate, gradient norm,
    seconds per step, data-loading seconds, peak GPU memory) and
    ``<out_dir>/checkpoints/<step>/`` (see :mod:`malibu_lab.training.checkpoint`).
    """

    def __init__(
        self,
        policy: Policy[BatchT],
        loader: Iterable[BatchT],
        config: TrainConfig,
        out_dir: Path,
        device: torch.device,
        metadata: dict[str, Any],
    ) -> None:
        """
        Set up the optimiser and learning-rate schedule.

        :param policy: The policy, already on ``device`` with frozen parts frozen.
        :param loader: Yields training batches.
        :param config: Optimiser, schedule and logging settings.
        :param out_dir: Run directory; must not exist yet.
        :param device: Device the batches are moved to.
        :param metadata: Extra JSON-serialisable information stored in every checkpoint (e.g. the
            model config and the normaliser needed to use the weights later).

        :raises FileExistsError: If ``out_dir`` exists, so a run never overwrites another.
        :raises ValueError: If the policy has no trainable parameters.
        """
        if out_dir.exists():
            raise FileExistsError(f"{out_dir} exists; choose a new run directory")
        self.policy = policy
        self.loader = loader
        self.config = config
        self.out_dir = out_dir
        self.device = device
        self.metadata = metadata
        self.params = [p for p in policy.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("the policy has no trainable parameters")
        self.optimizer = AdamW(
            self.params,
            lr=config.peak_lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            weight_decay=config.weight_decay,
        )
        self.scheduler = LambdaLR(
            self.optimizer, lambda step: learning_rate(step, config) / config.peak_lr
        )

    def fit(self) -> None:
        """Run ``config.steps`` optimiser steps, logging and checkpointing along the way."""
        cfg = self.config
        cuda = self.device.type == "cuda"
        writer = SummaryWriter(str(self.out_dir / "tensorboard"))
        batches = _forever(self.loader)
        self.policy.train()
        sums: dict[str, Tensor] = {}
        data_time, interval_start, interval_steps = 0.0, time.perf_counter(), 0
        try:
            for step in range(1, cfg.steps + 1):
                fetch_start = time.perf_counter()
                batch = next(batches).to(self.device)
                data_time += time.perf_counter() - fetch_start

                with torch.autocast(
                    self.device.type, torch.bfloat16, enabled=cfg.autocast and cuda
                ):
                    loss, metrics = self.policy.compute_loss(batch)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                    self.params, cfg.grad_clip_norm
                ).detach()
                self.optimizer.step()
                self.scheduler.step()

                for name, metric in metrics.items():
                    sums[name] = sums.get(name, torch.zeros((), device=metric.device)) + metric
                interval_steps += 1

                if step % cfg.log_freq == 0 or step == cfg.steps:
                    elapsed = time.perf_counter() - interval_start
                    scalars = {f"train/{k}": float(v) / interval_steps for k, v in sums.items()}
                    scalars["train/lr"] = float(self.scheduler.get_last_lr()[0])
                    scalars["perf/step_s"] = elapsed / interval_steps
                    scalars["perf/data_s"] = data_time / interval_steps
                    if cuda:
                        scalars["perf/max_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    for tag, value in scalars.items():
                        writer.add_scalar(tag, value, step)
                    writer.flush()
                    logger.info(
                        "step %d/%d  loss %.4f  lr %.2e  %.2f s/step (data %.2f)",
                        step,
                        cfg.steps,
                        scalars["train/loss"],
                        scalars["train/lr"],
                        scalars["perf/step_s"],
                        scalars["perf/data_s"],
                    )
                    sums, data_time, interval_steps = {}, 0.0, 0
                    interval_start = time.perf_counter()

                if step % cfg.save_freq == 0 or step == cfg.steps:
                    directory = self.out_dir / "checkpoints" / f"{step:06d}"
                    save_checkpoint(
                        self.policy,
                        directory,
                        {**self.metadata, "step": step, "train_config": asdict(cfg)},
                    )
                    logger.info("saved %s", directory)
        finally:
            writer.close()
