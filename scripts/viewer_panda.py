"""
Open the bare Menagerie Panda (with floor and lights) in MuJoCo's interactive viewer.

Usage: ``uv run python scripts/viewer_panda.py`` (or ``make viewer-panda``).
"""

import os

# Same window requirements as scripts/viewer.py: GLFW instead of EGL, and X11 instead of Wayland.
os.environ.pop("MUJOCO_GL", None)
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
from robot_descriptions import panda_mj_description  # noqa: E402


def main() -> None:
    """Load Menagerie's ``scene.xml`` next to the Panda model and open it."""
    scene_xml = Path(panda_mj_description.MJCF_PATH).with_name("scene.xml")
    print(scene_xml)
    mujoco.viewer.launch(mujoco.MjModel.from_xml_path(str(scene_xml)))


if __name__ == "__main__":
    main()
