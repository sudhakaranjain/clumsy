"""
Render the README demo: four expert episodes in a 2x2 grid, looping animated WebP.

Usage: ``uv run python scripts/readme_video.py`` (or ``make readme-video``).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import tyro  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from malibu_lab.robots.clumsy.config import DEFAULT_CONFIG, CameraConfig, load_config  # noqa: E402
from malibu_lab.robots.clumsy.envs import ClumsyEnv  # noqa: E402
from malibu_lab.robots.clumsy.experts import PickPlaceExpert  # noqa: E402

TILE = 320
"""Side of one episode's tile in pixels; the 2x2 grid is twice this."""
HOLD_FRAMES = 20
"""Frames all four episodes rest at their end before the loop restarts."""
FONT = ImageFont.load_default(size=15)


@dataclass(frozen=True)
class Args:
    """
    Render the README demo clip.

    :ivar config: YAML configuration file (randomisation as configured, no action noise).
    :ivar out: Output path of the animated WebP.
    :ivar fps: Playback rate; the control rate (20) plays in real time.
    :ivar quality: Lossy WebP quality, 0-100.
    """

    config: Path = DEFAULT_CONFIG
    out: Path = Path(".media/readme/pick_place_demo.webp")
    fps: int = 20
    quality: int = 70


@dataclass(frozen=True)
class Episode:
    """
    One recorded expert episode.

    :ivar seed: Seed it was reset with.
    :ivar instruction: Its language instruction.
    :ivar frames: Front-camera images from reset to the end.
    """

    seed: int
    instruction: str
    frames: list[NDArray[np.uint8]]


def record_episodes(config_path: Path, count: int) -> list[Episode]:
    """
    Record the first ``count`` successful episodes that each target a different colour.

    Seeds are tried in order from 0, so the selection is deterministic.

    :param config_path: YAML configuration file.
    :param count: Number of episodes to keep.

    :returns: The kept episodes, in seed order.
    """
    cfg = load_config(config_path)
    front = CameraConfig("front", TILE, TILE)
    cfg = replace(cfg, scene=replace(cfg.scene, cameras=(front,)))
    env = ClumsyEnv(cfg)
    expert = PickPlaceExpert(env, cfg.expert)
    episodes: list[Episode] = []
    colors: set[str] = set()
    seed = 0
    while len(episodes) < count:
        obs, info = env.reset(seed=seed)
        if info["target_color"] not in colors:
            expert.reset()
            frames = [obs["images"]["front"]]
            success = False
            for _ in range(env.max_episode_steps):
                obs, _, terminated, truncated, step_info = env.step(expert.act())
                frames.append(obs["images"]["front"])
                if terminated or truncated:
                    success = bool(step_info["is_success"])
                    break
            if success:
                episodes.append(Episode(seed, info["instruction"], frames))
                colors.add(info["target_color"])
        seed += 1
    env.close()
    return episodes


def caption_layer(text: str) -> Image.Image:
    """
    Draw an instruction as white text on a dark translucent bar, wrapped to the tile width.

    :param text: The instruction.

    :returns: A transparent ``TILE x TILE`` RGBA layer holding the caption.
    """
    layer = Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if draw.textlength(trial, font=FONT) <= TILE - 16:
            lines[-1] = trial
        else:
            lines.append(word)
    draw.rectangle((0, 0, TILE, 8 + 19 * len(lines)), fill=(0, 0, 0, 150))
    for i, line in enumerate(lines):
        draw.text((8, 5 + 19 * i), line, font=FONT, fill=(255, 255, 255, 255))
    return layer


def grid_frames(episodes: list[Episode]) -> list[Image.Image]:
    """
    Combine four captioned episodes into 2x2 frames; finished episodes hold their last frame.

    :param episodes: Exactly four episodes.

    :returns: The grid frames, ending with ``HOLD_FRAMES`` frames of all four finished.
    """
    layers = [caption_layer(ep.instruction) for ep in episodes]
    length = max(len(ep.frames) for ep in episodes) + HOLD_FRAMES

    def tile(k: int, i: int) -> NDArray[np.uint8]:
        frames = episodes[k].frames
        image = Image.fromarray(frames[min(i, len(frames) - 1)]).convert("RGBA")
        return np.asarray(Image.alpha_composite(image, layers[k]).convert("RGB"))

    grids = []
    for i in range(length):
        top = np.concatenate([tile(0, i), tile(1, i)], axis=1)
        bottom = np.concatenate([tile(2, i), tile(3, i)], axis=1)
        grids.append(Image.fromarray(np.concatenate([top, bottom], axis=0)))
    return grids


def main(args: Args) -> Path:
    """
    Record four episodes and write the looping 2x2 WebP.

    :param args: Configuration file, output path, frame rate and quality.

    :returns: Path of the written WebP.
    """
    episodes = record_episodes(args.config, count=4)
    frames = grid_frames(episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // args.fps,
        loop=0,
        quality=args.quality,
        method=6,
    )
    size_mb = args.out.stat().st_size / 1e6
    seeds = [ep.seed for ep in episodes]
    print(f"{args.out}: seeds {seeds}, {len(frames)} frames at {args.fps} fps, {size_mb:.2f} MB")
    return args.out


if __name__ == "__main__":
    main(tyro.cli(Args))
