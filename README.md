# Clumsy

A DUM-E inspired robot arm. Phase 1 builds a MuJoCo + Gymnasium simulation that generates
language-conditioned manipulation demonstrations (LeRobot format) for training a
Vision-Language-Action (VLA) model.

## Setup

```bash
uv sync                  # Python 3.12 env with core + dev dependencies
uv sync --extra vla      # add LeRobot / torch (needed for dataset writing and VLA models)
uv run pre-commit install
```

The Franka Panda model is fetched from MuJoCo Menagerie on first use (via `robot_descriptions`).
For headless rendering, set `MUJOCO_GL=egl`.

## Development

```bash
uv run pytest -m "not slow"          # fast tests
uv run pre-commit run --all-files    # ruff, ruff-format, pydoclint, mypy
```

Docstrings use the Sphinx (reST) format: `:param x:`, `:returns:`, `:raises Err:`, `:ivar attr:`.
Multi-line docstrings start the summary on the line after the opening quotes (ruff `D213`), and
pydoclint checks that every parameter and return value is documented.

## Layout

| Path | Purpose |
| --- | --- |
| `src/clumsy/config.py` | Dataclass configs + YAML loader |
| `src/clumsy/sim/` | Scene construction (`SceneBuilder`) and robot interface (`PandaRobot`) |
| `configs/` | YAML configurations |
| `tests/` | pytest suite |
