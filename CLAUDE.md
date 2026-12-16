# Clumsy

DUM-E inspired robot arm. Current phase: MuJoCo + Gymnasium simulation that generates
language-conditioned pick-and-place demonstrations (LeRobot format) for training a VLA model.
The phase plan is built step by step; finish and verify one step before starting the next.

## Commands

```bash
make help                            # all Makefile shortcuts (setup, test, lint, check, viewer, ...)
make check                           # lint + full tests
uv sync                              # core + dev deps (Python 3.12)
uv sync --extra vla --extra cpu      # LeRobot, transformers, CPU-only torch (vla tests skip without it)
uv sync --extra vla --extra cu128    # same on a CUDA machine (cpu and cu128 are mutually exclusive)
uv run pytest -m "not slow"          # fast tests
uv run pytest                        # full suite
uv run pre-commit run --all-files    # file checks, uv-lock, ruff, ruff-format, pydoclint, mypy
```

Headless rendering needs `MUJOCO_GL=egl`.

## Rules

### Docstrings
- Sphinx (reST) format only: `:param name:`, `:returns:`, `:raises Error:`, `:ivar attr:`. No Google/NumPy sections.
- Leave a blank line between the `:param` block and `:returns:` / `:raises`.
- Multi-line docstrings put the opening `"""` on its own line and start the summary on the next line.
  One-line docstrings stay on one line.

```python
def set_arm_targets(self, qpos: NDArray[np.float64]) -> None:
    """
    Command joint-angle targets for the arm, clipped to joint limits.

    :param qpos: Desired joint angles, shape ``(7,)``.

    :raises ValueError: If ``qpos`` does not have 7 elements.
    """
```

- Every public module, class, function and method has a docstring; every parameter and return value is documented (enforced by pydoclint).

### Code
- Object-oriented design with ABCs at extension points (tasks, experts, controllers, dataset writers, policies).
- Full type hints; mypy strict must pass.
- Configuration via frozen dataclasses loaded from YAML. Simulation and data settings live in
  `clumsy.config` with YAML in `configs/`; other packages keep theirs in their own `config.py`, with
  YAML in that package's `configs/` folder (e.g. `clumsy/training/configs/`).
- All randomness flows through a seeded `np.random.Generator`.
- Don't add comments that narrate a change or restate the code. Comment only non-obvious reasoning.

### Tests
- Every new module in `src/clumsy/` ships with pytest tests in `tests/`.
- Scripts in `scripts/` (thin command-line wrappers called by the Makefile) get no tests.
- Mark long-running tests with `@pytest.mark.slow`.

### Tooling
- Linters and type checkers (ruff, pydoclint, mypy) live only in `.pre-commit-config.yaml` with pinned revisions.
  Never add them to `pyproject.toml` dependency groups. Their settings stay in `pyproject.toml` under `[tool.*]`.
