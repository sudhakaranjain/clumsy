# malibu-lab

Simulated robots, the language-conditioned demonstrations they record (LeRobot format), and the
Vision-Language-Action (VLA) policies trained on them. Each robot is an optional install.

| Robot | What it is | Status |
| --- | --- | --- |
| [Clumsy](src/malibu_lab/robots/clumsy/README.md) | DUM-E inspired Franka Panda arm in a MuJoCo pick-and-place workcell | [⏳ 6/7 steps](src/malibu_lab/robots/clumsy/README.md#status) |

Shared across robots: the pi0.5 policy ([`policies/`](src/malibu_lab/policies/pi05/README.md)) and
its training loop ([`training/`](src/malibu_lab/training/README.md)), in the `vla` extra.

Each robot's README covers its status, a demo and a quickstart.

## Setup

```bash
make setup               # Python 3.12 venv: core + dev deps, EXTRAS, git hooks, MuJoCo stubs
make stubs               # regenerate MuJoCo type stubs (after upgrading mujoco)
make help                # list every command
```

| Extra | Adds |
| --- | --- |
| `clumsy` | MuJoCo, Gymnasium, the Panda model: simulating Clumsy and recording its demos |
| `vla` | LeRobot, `transformers`, SentencePiece, TensorBoard: datasets, pi0.5, training |
| `cpu` / `cu128` | PyTorch, CPU-only or CUDA 12.8 (RTX 50xx GPUs need it); pick exactly one |

`make setup` installs `EXTRAS="clumsy vla cpu"` by default. `uv sync` removes any extra you don't
list, so always pass the full set, e.g. `make setup EXTRAS="vla cu128"` on a GPU training machine
(no simulator needed there).

Add packages with `uv add <pkg>`. If you edit `pyproject.toml` by hand, `uv sync` re-locks; the
uv-lock pre-commit hook catches a forgotten lock at commit time.

Without `make`, use `uv sync --extra clumsy --extra vla --extra cpu` and
`uv run pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type post-checkout`.

Reading datasets (LeRobot's `torchcodec` decoder) needs system FFmpeg: `sudo apt install ffmpeg`.
Robot-specific setup (simulator assets, rendering backends) is in each robot's README.

## Development

```bash
make test-fast    # tests, skipping slow ones
make test         # full suite
make lint         # file checks, uv-lock, ruff, ruff-format, pydoclint, mypy (via pre-commit)
make check        # lint + full tests: run before committing
```

Tests mirror `src/malibu_lab/`. Clumsy's tests are skipped without the `clumsy` extra, the dataset
and pi0.5 tests without `vla`. `tests/policies/pi05/test_parity.py` also needs a reference file
from the GPU machine.

Docstrings use the Sphinx (reST) format (`:param x:`, `:returns:`, `:raises Err:`, `:ivar attr:`).
pydoclint checks that every parameter and return value is documented.

## Layout

Package code lives in `src/malibu_lab/`.

| Path | Purpose |
| --- | --- |
| [`robots/clumsy/`](src/malibu_lab/robots/clumsy/README.md) | The Clumsy robot: simulation, task, expert, dataset recording |
| [`policies/`](src/malibu_lab/policies/pi05/README.md) | Trainable policies: our pi0.5 model |
| [`training/`](src/malibu_lab/training/README.md) | Training loop, configs, checkpoints |
| `scripts/` | Command-line wrappers behind the `make` targets (each takes `--help`), plus `pi05_reference.py` |
| `tests/` | pytest suite, mirroring `src/malibu_lab/` |

## Tech stack

- Python 3.12
- uv
- MuJoCo
- Gymnasium
- LeRobot
- PyTorch
- Hugging Face `transformers`
- TensorBoard
