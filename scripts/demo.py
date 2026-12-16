"""
Run the scripted expert for one episode and save the camera views as a video.

Usage: ``uv run python scripts/demo.py --seed 3`` (or ``make demo SEED=3``).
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
from malibu_lab.robots.clumsy.experts import PickPlaceExpert  # noqa: E402


@dataclass(frozen=True)
class Args:
    """
    Record one expert episode as a video.

    :ivar seed: Episode seed; determines the scene and instruction.
    :ivar config: YAML configuration file.
    :ivar out_dir: Directory for ``demo_<seed>.mp4``.
    """

    seed: int = 0
    config: Path = DEFAULT_CONFIG
    out_dir: Path = Path("outputs")


def main(args: Args) -> Path:
    """
    Run the expert until the episode ends and write the cameras side by side at the control rate.

    :param args: Seed, configuration file and output directory.

    :returns: Path of the written video.
    """
    cfg = load_config(args.config)
    env = ClumsyEnv(cfg)
    expert = PickPlaceExpert(env, cfg.expert)
    obs, info = env.reset(seed=args.seed)
    expert.reset()
    frames = [np.concatenate(list(obs["images"].values()), axis=1)]
    success = False
    for _ in range(env.max_episode_steps):
        obs, _, terminated, truncated, step_info = env.step(expert.act())
        frames.append(np.concatenate(list(obs["images"].values()), axis=1))
        if terminated or truncated:
            success = bool(step_info["is_success"])
            break
    env.close()
    out = args.out_dir / f"demo_{args.seed}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out, np.stack(frames), fps=cfg.sim.control_hz)
    print(f"{out}: {info['instruction']} | success={success} after {len(frames) - 1} steps")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
