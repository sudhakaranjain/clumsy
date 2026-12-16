"""
Save the camera images of a freshly reset episode as one PNG.

Usage: ``uv run python scripts/snapshot.py --seed 3`` (or ``make snapshot SEED=3``).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio.v3 as iio  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from malibu_lab.robots.clumsy.config import DEFAULT_CONFIG, load_config  # noqa: E402
from malibu_lab.robots.clumsy.envs import ClumsyEnv  # noqa: E402


@dataclass(frozen=True)
class Args:
    """
    Save the cameras' view of one reset.

    :ivar seed: Episode seed; determines the scene and instruction.
    :ivar config: YAML configuration file.
    :ivar out_dir: Directory for ``snapshot_<seed>.png``.
    """

    seed: int = 0
    config: Path = DEFAULT_CONFIG
    out_dir: Path = Path("outputs")


def main(args: Args) -> Path:
    """
    Reset the environment and write all camera images side by side.

    :param args: Seed, configuration file and output directory.

    :returns: Path of the written image.
    """
    env = ClumsyEnv(load_config(args.config))
    obs, info = env.reset(seed=args.seed)
    env.close()
    out = args.out_dir / f"snapshot_{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out, np.concatenate(list(obs["images"].values()), axis=1))
    print(f"{out}: {info['instruction']}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
