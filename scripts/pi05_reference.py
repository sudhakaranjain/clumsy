r"""
Record reference outputs of LeRobot's pi0.5 so ``tests/test_pi05_parity.py`` can compare ours.

LeRobot's pi05 needs openpi's patched transformers, which conflicts with our environment, so
this script runs in a separate throwaway venv and imports nothing from ``malibu_lab`` (hence
argparse, not tyro). It needs the real weights (~15 GB RAM), so run it on the GPU machine:

    uv venv /tmp/pi05ref --python 3.12
    uv pip install --python /tmp/pi05ref/bin/python lerobot==0.4.4 transformers==4.53.2
    git clone --depth 1 https://github.com/Physical-Intelligence/openpi /tmp/openpi
    cp -r /tmp/openpi/src/openpi/models_pytorch/transformers_replace/* \
        /tmp/pi05ref/lib/python3.12/site-packages/transformers/
    /tmp/pi05ref/bin/python scripts/pi05_reference.py --out outputs/pi05_reference.pt

Then, in our environment: ``uv run pytest tests/test_pi05_parity.py``.
"""

import argparse
from pathlib import Path

import torch
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

BATCH = 2
TOKEN_LENGTHS = (48, 40)


def main() -> None:
    """Run LeRobot's pi0.5 training forward pass on fixed random inputs and save everything."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=Path("outputs/pi05_reference.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    policy = PI05Policy.from_pretrained("lerobot/pi05_base")
    model = policy.model.to(args.device).eval()
    cfg = policy.config

    gen = torch.Generator().manual_seed(0)
    size = cfg.image_resolution[0]
    images = [torch.rand(BATCH, 3, size, size, generator=gen) * 2 - 1 for _ in range(2)]
    width = max(TOKEN_LENGTHS)
    masks = torch.arange(width)[None, :] < torch.tensor(TOKEN_LENGTHS)[:, None]
    tokens = torch.randint(1, 257152, (BATCH, width), generator=gen) * masks
    actions = torch.rand(BATCH, cfg.chunk_size, cfg.max_action_dim, generator=gen) * 2 - 1
    noise = torch.randn(BATCH, cfg.chunk_size, cfg.max_action_dim, generator=gen)
    time = torch.rand(BATCH, generator=gen) * 0.999 + 0.001

    dev = args.device
    with torch.no_grad():
        errors = model.forward(
            [img.to(dev) for img in images],
            [torch.ones(BATCH, dtype=torch.bool, device=dev) for _ in images],
            tokens.to(dev),
            masks.to(dev),
            actions.to(dev),
            noise=noise.to(dev),
            time=time.to(dev),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": images,
            "tokens": tokens,
            "token_mask": masks,
            "actions": actions,
            "noise": noise,
            "time": time,
            "errors": errors.float().cpu(),
        },
        args.out,
    )
    print(f"{args.out}: mean error {errors.mean().item():.6f}")


if __name__ == "__main__":
    main()
