"""
Open a randomised pick-and-place episode in MuJoCo's interactive viewer.

Usage: ``uv run python scripts/viewer.py --seed 3`` (or ``make viewer SEED=3``).
"""

import os

# The viewer opens a window with GLFW: it must not use the headless EGL backend, and GLFW's
# Wayland backend crashes the viewer, so force X11 (served by XWayland on Wayland desktops).
os.environ.pop("MUJOCO_GL", None)
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from malibu_lab.robots.clumsy.config import DEFAULT_CONFIG, load_config  # noqa: E402
from malibu_lab.robots.clumsy.sim import ClumsyRobot, SceneBuilder  # noqa: E402
from malibu_lab.robots.clumsy.tasks import PickPlaceTask  # noqa: E402


@dataclass(frozen=True)
class Args:
    """
    Open the workcell in the interactive viewer.

    :ivar seed: Episode seed; determines the layout and instruction.
    :ivar config: YAML configuration file.
    """

    seed: int = 0
    config: Path = DEFAULT_CONFIG


def main(args: Args) -> None:
    """
    Lay out one episode and hand it to the viewer.

    The scene is built directly rather than through ``ClumsyEnv``, whose offscreen camera
    renderers would mix EGL and GLFW contexts in one process.

    :param args: Seed and configuration file.
    """
    cfg = load_config(args.config)
    scene = SceneBuilder(cfg.scene, cfg.sim).build()
    data = mujoco.MjData(scene.model)
    ClumsyRobot(scene.model, data).reset_home()
    task = PickPlaceTask(scene, cfg.task)
    print(task.reset(scene.model, data, np.random.default_rng(args.seed)))
    mujoco.mj_forward(scene.model, data)
    mujoco.viewer.launch(scene.model, data)


if __name__ == "__main__":
    main(tyro.cli(Args))
