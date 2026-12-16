# `clumsy` package: code map

Module docstrings hold the details. This page shows how the pieces fit together.

```
load_config(yaml) ─► ClumsyConfig ─► SceneBuilder.build() ─► Scene (MjModel + names)
                                                              │
                         ClumsyEnv ── owns ──► MjData, PandaRobot, Task, renderers
                         reset(seed) ─► robot.reset_home() ─► task.reset(model, data, np_random)
                         step(action) ─► robot.set_* ─► mj_step × n_substeps ─► task.is_success()

DifferentialIKController(robot).solve(hand pose) ─► 7 joint targets ─► the arm part of an action

PickPlaceExpert(env).reset() after env.reset(); then each step: env.step(expert.act())
    (waypoints from the true cube/box poses ─► IK ─► [joint targets, gripper])

record_episode(env, expert, writer, seed) ─► per step writer.add_frame(obs, action, instruction)
    ─► save_episode() if the task succeeded, else discard ─► LeRobot dataset on disk
```

## Packages

**`config.py`**: frozen dataclasses for all settings (`SimConfig`, `SceneConfig`, `CameraConfig`,
`TaskConfig`, `NamedColor`, `IKConfig`, `ExpertConfig`, `DatasetConfig`,
`RandomizationConfig`, `ActionNoiseConfig`, bundled in `ClumsyConfig`) and `load_config()` for YAML. Missing keys fall back to defaults; unknown keys raise `TypeError`.

**`sim/`**: the physical world.
- `SceneBuilder` composes the workcell with `mujoco.MjSpec`: table, Panda (prefixed `panda/`),
  cubes with free joints, an open-top container, cameras and lighting.
- `Scene` holds the compiled model and its element names. Use `object_body_name(i)`,
  `object_geom_name(i)` and `object_joint_name(i)` instead of hard-coding names.
- `PandaRobot` reads arm state (joint angles, gripper width, TCP pose, Jacobian) and writes
  actuator targets. The arm's links are gravity-compensated, as on the real Franka, so position
  targets are tracked without sagging.

**`tasks/`**: what an episode asks for.
- `Task` (ABC) randomises the scene, returns the instruction and judges success.
- `PickPlaceTask`: "put the {color} cube in the box". It assigns distinct colours, samples a
  non-overlapping layout (moving the container) and picks the target.

**`control/`**: from hand poses to joint angles. See [control/README.md](control/README.md).
- `Controller` (ABC) maps a desired TCP pose to 7 joint targets.
- `DifferentialIKController`: damped-least-squares IK with a pull toward the home posture.
  `top_down_quat(yaw)` builds the "fingers pointing down" grasp orientation.

**`envs/`**: the Gymnasium interface.
- `ClumsyEnv` defines the action and observation spaces, steps physics at the control rate and
  renders the cameras.

**`experts/`**: scripted demonstrators. See [experts/README.md](experts/README.md).
- `Expert` (ABC): `reset()` after `env.reset()`, then `act()` returns the next action.
- `PickPlaceExpert`: a state machine (approach, descend, grasp, lift, transport, lower, release,
  retreat) that reads the true cube and box poses and drives the arm through the IK controller.

**`data/`**: recording demonstrations. See [data/README.md](data/README.md).
- `DatasetWriter` (ABC): buffer frames, save or discard each episode, finalize; a context manager.
- `LeRobotDatasetWriter` (in `data/lerobot_writer.py`, needs the `vla` extra) writes a LeRobot v3.0
  dataset with AV1 videos.
- `record_episode()` runs the expert for one seed and keeps the episode only if it succeeds;
  with `noise`, the robot executes a perturbed action while the clean one is stored.
- `generate.py`: `make generate`, parallel workers writing partial datasets that are merged.

**`randomization/`**: variety for the data. See [randomization/README.md](randomization/README.md).
- `VisualRandomizer`: per-episode lighting, table/floor colours and front-camera jitter; applied
  by `ClumsyEnv.reset()` when `randomization.enabled`.
- `ActionNoise`: DART-style held, bursty noise on the executed joint targets while recording.

**`policies/`**: trainable policies (needs the `vla` extra).
- `Policy` (ABC): `compute_loss(batch)` for the trainer.
- `pi05/`: our pi0.5 (`Pi05Policy`), built from stock Hugging Face SigLIP and Gemma modules,
  loading `lerobot/pi05_base` with `load_pi05_base`; plus its tokeniser and normaliser. See
  [policies/pi05/README.md](policies/pi05/README.md).

**`training/`**: fine-tuning (needs the `vla` extra). See [training/README.md](training/README.md).
- `Trainer`: AdamW, warm-up + cosine schedule, TensorBoard, checkpoints of the trained weights.
- `data.py`: LeRobot as the dataset reader, plus the pi0.5 collator.

## Conventions

- **Units and frame:** metres, radians, seconds. World origin on the floor below the robot base;
  +x forward, +z up. Quaternions are `(w, x, y, z)`.
- **Action:** `[7 joint targets, gripper ∈ [0, 1]]`.
  **Observation:** `{"images": {camera: HxWx3 uint8}, "state": 7 joint angles + gripper width}`.
  **Instruction:** in `info`.
- **Randomness:** every random draw comes from a seeded `np.random.Generator`. In the env that is
  `self.np_random` (seeded by `reset(seed=...)`), passed down to `task.reset`. Never use
  `np.random.*` globals.
- **Model mutation:** tasks may change the `MjModel` (object colours, container position), so each
  `ClumsyEnv` builds its own scene. Don't share a `Scene` between environments.
- **Physics vs control rate:** 500 Hz physics (`sim.timestep`), 20 Hz actions (`sim.control_hz`);
  `SimConfig.n_substeps` connects the two.
