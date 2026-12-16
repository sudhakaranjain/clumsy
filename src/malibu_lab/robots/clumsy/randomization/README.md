# `malibu_lab.robots.clumsy.randomization`: variety for the recorded data

Back to the [package code map](../README.md). Used by [`make generate`](../data/README.md).

A VLA trained on demonstrations from one fixed-looking scene, all following one perfect path,
memorises that scene and that path. This package adds two kinds of variety so it learns the
*skill* instead:

| | What changes | When | Fights |
| --- | --- | --- | --- |
| `VisualRandomizer` | how the scene **looks** (light, colours, camera) | every `env.reset()` | overfitting to one appearance |
| `ActionNoise` | the path the arm **takes** while recording | every step of a recorded episode | covariate shift (no recovery examples) |

Both draw all their randomness from the episode's seeded generator, so a seed always reproduces
the same episode.

## Visual randomisation (domain randomisation)

The robotics version of **data augmentation**. Every episode, `ClumsyEnv.reset()` changes:

- **Key light:** brightness × [0.6, 1.4], and its direction tilted by up to 0.4 rad.
- **Headlight:** ambient level in [0.2, 0.4].
- **Table and floor colours:** any hue, but **low saturation (≤ 0.3)** and brightness in
  [0.3, 0.8]. The low saturation is a safety rule: a surface must never look like a red, green,
  blue or yellow cube, or the instruction "the red cube" would become ambiguous.
- **Front camera:** position and aim point each moved by up to ±3 cm.

The wrist camera doesn't move, because it's bolted to the hand. The task layout (which cubes,
where they are, the target) comes from the task, not from here.

The randomiser remembers the scene's original values when it is created, and every episode sets
fresh values relative to those. So changes never pile up over episodes.

## Action noise (DART)

**The problem: behaviour cloning has exposure bias.** Training a policy on expert demonstrations
is like **teacher forcing** in a seq2seq model:
- During training the model only ever sees the expert's own states, with the arm always exactly
  on the expert's path.
- At test time the model drives. Its small mistakes (2 mm too far left) put the arm in states the
  expert never visited, so it has never seen what to do there. The errors compound, just as an
  autoregressive model drifts once it is fed its own slightly wrong outputs.

Robotics calls this **covariate shift**. It's the main reason behaviour-cloned policies fail.

**The fix: DART ("Disturbances for Augmenting Robot Trajectories").** While recording, push the
arm a little off course, but **label each frame with what the expert wanted**:

```
expert says:     action = A            ──► saved in the dataset as the label
robot executes:  A + small noise       ──► the arm drifts a bit off the ideal path
next frame:      the camera sees the drifted arm; the expert's next action points back to the path
```

Now the dataset contains frames of the form "arm slightly off → action that corrects it". Those
are exactly the recovery examples the policy needs at test time. ML analogy: **scheduled
sampling**, or noise-augmented teacher forcing, which trains on slightly-wrong inputs with correct
targets.

**Why it works with our expert:** its action is an *absolute* joint-angle target computed from
its planned hand path, not from wherever the arm happens to be. After a nudge, the next action
automatically aims back at the path, so no extra recovery logic is needed.

**How `ActionNoise` perturbs:**
- **Arm joints only.** The gripper command stays clean, so it never half-opens while carrying.
- **Held noise.** A noise sample is kept for `hold_steps` control steps (0.25 s). Noise that
  changes every 50 ms is mostly smoothed away by the motors; held noise makes real, visible
  drifts.
- **Bursts.** Each hold window is perturbed only with probability `active_fraction` (30%) and
  left clean otherwise. We measured why: with noise on all the time, only 7 of 12 episodes
  succeeded. The hand never got within the expert's 5 mm "waypoint reached" tolerance, so the
  expert stalled until time ran out. With bursts, 12 of 12 succeeded, and the clean windows show
  the arm *recovering*, which is the point.
- **A level per episode.** Each episode draws its noise strength from `[0, max_std]`, so the
  dataset mixes clean and wobbly demonstrations, as in the DART paper.

`record_episode(..., noise=...)` applies it: the writer stores the clean action, and the
environment executes the noisy one. Episodes that still fail are discarded, as always.

## Settings

`randomization:` in the YAML (`RandomizationConfig`). `enabled` defaults to `false` in code, so
tests and `ClumsyConfig()` keep the fixed scene; `configs/pick_place.yaml` (next to `config.py`) turns it on.

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` (`true` in the YAML) | randomise on every reset |
| `light_scale` | [0.6, 1.4] | key-light brightness factor |
| `light_tilt` | 0.4 rad | largest tilt of the key light |
| `headlight_ambient` | [0.2, 0.4] | headlight ambient level |
| `surface_max_saturation` | 0.3 | table/floor colour saturation cap (cube-colour safety) |
| `surface_value` | [0.3, 0.8] | table/floor brightness |
| `camera_pos_jitter` | 0.03 m | front camera position offset per axis |
| `camera_target_jitter` | 0.03 m | front camera aim-point offset per axis |

`noise:` in the YAML (`ActionNoiseConfig`):

| Field | Default | Meaning |
| --- | --- | --- |
| `max_std` | 0.03 rad | per-episode noise level is drawn from [0, this] (~1–2 cm at the hand) |
| `hold_steps` | 5 | control steps a noise sample is held |
| `active_fraction` | 0.3 | probability that a hold window is perturbed |
