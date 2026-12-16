# malibu-lab

Simulated robots, language-conditioned demonstrations (LeRobot format) and VLA policies trained on
them. Package `malibu_lab`: robots in `robots/` (each an optional extra), shared `policies/` and
`training/`. Robots so far: **Clumsy** (`robots/clumsy/`, extra `clumsy`), a DUM-E inspired
Franka Panda in a MuJoCo + Gymnasium pick-and-place workcell.
The phase plan is built step by step; finish and verify one step before starting the next.

## Commands

```bash
make help                            # all Makefile shortcuts (setup, test, lint, check, viewer, ...)
make setup                           # venv with core + dev deps and EXTRAS="clumsy vla cpu", hooks, stubs
make setup EXTRAS="vla cu128"        # GPU training machine: no simulator, CUDA torch
make check                           # lint + full tests
uv sync --extra clumsy --extra vla --extra cpu   # what `make setup` installs (uv sync drops unlisted extras)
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
- Configuration via frozen dataclasses loaded from YAML. Each package keeps its dataclasses in its
  `config.py` and its YAML in its `configs/` folder (e.g. `robots/clumsy/configs/pick_place.yaml`,
  `training/configs/pi05_train.yaml`).
- Robot-specific code lives under `robots/<name>/`; `policies/` and `training/` never import a robot.
- All randomness flows through a seeded `np.random.Generator`.
- Don't add comments that narrate a change or restate the code. Comment only non-obvious reasoning.

### Tests
- Every new module in `src/malibu_lab/` ships with pytest tests in `tests/`, at the mirrored path
  (e.g. `src/malibu_lab/robots/clumsy/sim/scene.py` → `tests/robots/clumsy/sim/test_scene.py`).
- Scripts in `scripts/` (thin command-line wrappers called by the Makefile) get no tests.
- Mark long-running tests with `@pytest.mark.slow`.

### Tooling
- Linters and type checkers (ruff, pydoclint, mypy) live only in `.pre-commit-config.yaml` with pinned revisions.
  Never add them to `pyproject.toml` dependency groups. Their settings stay in `pyproject.toml` under `[tool.*]`.
