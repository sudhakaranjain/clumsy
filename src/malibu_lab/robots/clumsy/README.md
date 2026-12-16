# Clumsy

A DUM-E inspired MuJoCo + Gymnasium simulation of a Franka Panda arm that generates
language-conditioned pick-and-place demonstrations ("put the red cube in the box") for training a
VLA model. Install it with the `clumsy` extra.

## Status

| Step | Status |
| --- | --- |
| 1. Scene + robot interface | ✅ |
| 2. Task + Gymnasium environment | ✅ |
| 3. Inverse-kinematics controller | ✅ |
| 4. Scripted expert | ✅ |
| 5. LeRobot dataset writer | ✅ |
| 6. Generation CLI + domain randomisation | ✅ |
| 7. VLA training and evaluation | ⏳ |

## Demo: scripted Panda expert

<div align="center">
  <img src="../../../../.media/readme/pick_place_demo.webp" width="640px"
       alt="Scripted Panda expert placing the instructed cube in the box, four randomised scenes">
</div>

## Setup

The Franka Panda model is fetched from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) on first use (via
`robot_descriptions`) and cached in `~/.cache/robot_descriptions/`.

- Headless rendering (tests, data generation): `MUJOCO_GL=egl`.
- Interactive viewer on a Wayland desktop: prefix with `PYGLFW_LIBRARY_VARIANT=x11`, otherwise it
  segfaults.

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

## The robot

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
| Jacobian | ∂(TCP position) / ∂(joint angles), shape 3×7. Used to solve IK (`ClumsyRobot.tcp_jacobian`). |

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

## Conventions

- **Units and frame:** metres, radians, seconds. World origin on the floor directly below the
  robot base; +x points forward from the robot, +y to its left, +z up. The table top is at
  z = 0.4 m. Quaternions are `(w, x, y, z)`.
- **Randomness:** every random draw comes from a seeded `np.random.Generator`. In the env that is
  `self.np_random` (seeded by `reset(seed=...)`), passed down to `task.reset`. Never use
  `np.random.*` globals.
- **Model mutation:** tasks may change the `MjModel` (object colours, container position), so each
  `ClumsyEnv` builds its own scene. Don't share a `Scene` between environments.
- **Physics vs control rate:** 500 Hz physics (`sim.timestep`), 20 Hz actions (`sim.control_hz`);
  `SimConfig.n_substeps` connects the two.

## More docs

| Path | Purpose |
| --- | --- |
| [`control/`](control/README.md) | IK controller: hand poses to joint angles |
| [`experts/`](experts/README.md) | Scripted pick-and-place demonstrator |
| [`data/`](data/README.md) | Recording LeRobot datasets, `make generate` |
| [`randomization/`](randomization/README.md) | Visual randomisation and action noise |
