# malibu-lab

Simulated robots, the language-conditioned demonstrations they record (LeRobot format), and the
Vision-Language-Action (VLA) policies trained on them. Each robot is an optional install.

| Robot | What it is | Extra |
| --- | --- | --- |
| [Clumsy](#clumsy) | DUM-E inspired Franka Panda arm in a MuJoCo pick-and-place workcell | `clumsy` |

Shared across robots: the pi0.5 policy ([`policies/`](src/malibu_lab/policies/pi05/README.md)) and
its training loop ([`training/`](src/malibu_lab/training/README.md)), in the `vla` extra.

## Clumsy

A MuJoCo + Gymnasium simulation of a Franka Panda arm that generates language-conditioned
pick-and-place demonstrations ("put the red cube in the box") for training a VLA model.

| Step | Status |
| --- | --- |
| 1. Scene + robot interface | ✅ |
| 2. Task + Gymnasium environment | ✅ |
| 3. Inverse-kinematics controller | ✅ |
| 4. Scripted expert | ✅ |
| 5. LeRobot dataset writer | ✅ |
| 6. Generation CLI + domain randomisation | ✅ |
| 7. VLA training and evaluation | ⏳ |

### Demo: scripted Panda expert

<div align="center">
  <img src="./.media/readme/pick_place_demo.webp" width="640px"
       alt="Scripted Panda expert placing the instructed cube in the box, four randomised scenes">
</div>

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

The Franka Panda model is fetched from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) on first use (via
`robot_descriptions`) and cached in `~/.cache/robot_descriptions/`.

- Headless rendering (tests, data generation): `MUJOCO_GL=egl`.
- Interactive viewer on a Wayland desktop: prefix with `PYGLFW_LIBRARY_VARIANT=x11`, otherwise it
  segfaults.
- Reading datasets (LeRobot's `torchcodec` decoder) needs system FFmpeg: `sudo apt install ffmpeg`.

## Quickstart

```python
from malibu_lab.robots.clumsy.config import DEFAULT_CONFIG, load_config
from malibu_lab.robots.clumsy.envs import ClumsyEnv

env = ClumsyEnv(load_config(DEFAULT_CONFIG))
obs, info = env.reset(seed=0)
print(info["instruction"])  # e.g. "put the green cube in the box"
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Look at Clumsy's workcell:

```bash
make viewer SEED=3       # interactive viewer on a randomised episode
make viewer-panda        # the bare Panda arm
make snapshot SEED=3     # save the front + wrist camera images to outputs/snapshot_3.png
make demo SEED=3         # watch the scripted expert do the task: outputs/demo_3.mp4
make readme-video        # re-render the clip above (.media/readme/pick_place_demo.webp)
make generate EPISODES=500   # record a LeRobot dataset into data/pick_place
make train-smoke         # train a tiny random pi0.5 for 20 CPU steps on that dataset
```

## Clumsy: the robot

The Franka Emika Panda is a 7-joint research arm with a two-finger parallel gripper.

| Term | Meaning |
| --- | --- |
| Link | A rigid segment of the arm. |
| Joint | A rotating connection between two links. The Panda has 7, plus 2 sliding finger joints. |
| DOF | Degrees of freedom: independent numbers describing the pose (7 for the arm). |
| Joint angles (`qpos`) | One angle per joint, in radians. Together they fully determine the arm's pose. |
| TCP / end-effector | Tool centre point: the spot between the fingertips (`panda/tcp` site). |
| Actuator | A motor. The Panda's are *position* actuators: you set a target angle and a built-in controller drives the joint there. |
| Forward kinematics (FK) | Joint angles → TCP pose. Unique and cheap. MuJoCo computes it every step. |
| Inverse kinematics (IK) | Desired TCP pose → joint angles. Many or no solutions, so it's solved iteratively. |
| Jacobian | ∂(TCP position) / ∂(joint angles), shape 3×7. Used to solve IK (`PandaRobot.tcp_jacobian`). |

### Motors

| Actuator | Moves | Range |
| --- | --- | --- |
| `actuator1` | Base: turns the whole arm left/right | −2.90 … 2.90 rad |
| `actuator2` | Shoulder: leans the arm forward/back | −1.76 … 1.76 rad |
| `actuator3` | Upper-arm twist | −2.90 … 2.90 rad |
| `actuator4` | Elbow: bends the arm | −3.07 … −0.07 rad |
| `actuator5` | Forearm twist | −2.90 … 2.90 rad |
| `actuator6` | Wrist: tilts the hand | −0.02 … 3.75 rad |
| `actuator7` | Hand twist: spins the gripper | −2.90 … 2.90 rad |
| `actuator8` | Fingers (both, through a tendon) | 0 closed … 255 open (0.08 m) |

### Actions and observations in `ClumsyEnv`

- **Action**, `Box(8,)`: `[7 absolute joint-angle targets (rad, clipped to limits), gripper ∈ [0, 1]]`.
  Applied at 20 Hz; each action is held for 25 physics steps of 2 ms.
- **Observation**, `Dict`:
  - `images`: `front` (fixed scene camera) and `wrist` (on the hand), each 256×256×3 `uint8`.
  - `state`: 7 joint angles + gripper width in metres.
- **Instruction**: in `info["instruction"]`. `info` from `reset` also gives the target object and
  every object's colour.
- **Reward / termination**: reward 1 and `terminated` when the named cube rests inside the box;
  `truncated` after 20 s.

### World frame

The origin is on the floor directly below the robot base. +x points forward from the robot, +y to
its left, +z up. Units are metres. The table top is at z = 0.4 m.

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

| Path | Purpose |
| --- | --- |
| `src/malibu_lab/` | The package. |
| `src/malibu_lab/robots/clumsy/` | Clumsy. See [src/malibu_lab/robots/clumsy/README.md](src/malibu_lab/robots/clumsy/README.md) for a code map. |
| `src/malibu_lab/robots/clumsy/control/` | IK controller. See [src/malibu_lab/robots/clumsy/control/README.md](src/malibu_lab/robots/clumsy/control/README.md). |
| `src/malibu_lab/robots/clumsy/experts/` | Scripted expert. See [src/malibu_lab/robots/clumsy/experts/README.md](src/malibu_lab/robots/clumsy/experts/README.md). |
| `src/malibu_lab/robots/clumsy/data/` | Dataset recording and `make generate`. See [src/malibu_lab/robots/clumsy/data/README.md](src/malibu_lab/robots/clumsy/data/README.md). |
| `src/malibu_lab/robots/clumsy/randomization/` | Visual randomisation and action noise. See [src/malibu_lab/robots/clumsy/randomization/README.md](src/malibu_lab/robots/clumsy/randomization/README.md). |
| `src/malibu_lab/policies/` | Trainable policies: our pi0.5 model. See [src/malibu_lab/policies/pi05/README.md](src/malibu_lab/policies/pi05/README.md). |
| `src/malibu_lab/training/` | Training loop, configs, checkpoints. See [src/malibu_lab/training/README.md](src/malibu_lab/training/README.md). |
| `scripts/` | Command-line scripts behind `make viewer`, `snapshot`, `demo`, `readme-video`, `train-smoke` (each takes `--help`), plus `pi05_reference.py` |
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
