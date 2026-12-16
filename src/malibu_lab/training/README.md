# `malibu_lab.training`

Fine-tunes a policy on a recorded LeRobot dataset. Today that is pi0.5 with a frozen backbone
(see [`../policies/pi05/README.md`](../policies/pi05/README.md)): only the action expert and its
small heads (430M parameters) train.

```bash
uv run python scripts/train_pi05.py --data data/pick_place --out outputs/train/run1
make train-smoke      # tiny random model, 20 CPU steps on data/pick_place
make tensorboard      # curves for every run in outputs/train
```

`train_pi05.py` downloads `lerobot/pi05_base` (14.5 GB, public) and the PaliGemma tokeniser
(public big_vision bucket, cached in `~/.cache/malibu-lab/`). The full model needs a GPU with ~16 GB
or more; the laptop only runs `--tiny`.

## Pieces

- **`data.py`**: LeRobot is only the reader. `open_dataset` returns samples with a chunk of the
  next 50 actions; `fit_normalizer` computes 1st/99th percentiles of state and actions from every
  frame; `Pi05Collator` (runs in the loader workers) resizes images, normalises, and tokenises the
  prompt; `make_dataloader` shuffles with a seeded generator.
- **`trainer.py`**: `Trainer` optimises the parameters that require gradients. AdamW (β = 0.9,
  0.95, weight decay 0.01), linear warm-up then cosine decay (`learning_rate`), gradient clipping
  at 1.0, bfloat16 autocast on CUDA.
- **`checkpoint.py`**: checkpoints hold only the trained parameters (~1.7 GB) plus
  `metadata.json` (model config, normaliser, camera order, step, training config). To use one:
  build the model, `load_pi05_base`, then `load_checkpoint` on top.
- **`config.py`** + **`configs/pi05_train.yaml`**: `TrainConfig`. Defaults follow openpi's
  recipe (peak lr 2.5e-5, 1k warm-up steps, batch 32).

## Run directory

```
outputs/train/<run>/
├── tensorboard/            train/loss, train/loss_dim_<i>, train/lr, train/grad_norm,
│                           perf/step_s, perf/data_s, perf/max_memory_gb
└── checkpoints/<step>/     model.safetensors, metadata.json
```

`perf/data_s` close to `perf/step_s` means the GPU is waiting on video decoding: raise
`num_workers`.
