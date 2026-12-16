# `malibu_lab.robots.clumsy.experts`: scripted demonstrators

Back to the [package code map](../README.md).

An expert solves the task by reading the **true** cube and box positions from the simulator. The
VLA will only ever see the camera images; the expert's actions become its training labels (a
"perfect labeller" for behaviour cloning).

```python
from malibu_lab.robots.clumsy.experts import PickPlaceExpert

expert = PickPlaceExpert(env, env.config.expert)
obs, info = env.reset(seed=0)
expert.reset()  # plan from this episode's scene
while True:
    obs, reward, terminated, truncated, info = env.step(expert.act())
    if terminated or truncated:
        break
```

To watch one episode: `make demo SEED=3` writes `outputs/demo_3.mp4` (front and wrist cameras).

## How `PickPlaceExpert` works

A state machine over hand (TCP) waypoints. Heights are relative to the grasp point, the cube's
centre:

| Phase | Hand goes to | Speed | Gripper | Ends when |
| --- | --- | --- | --- | --- |
| APPROACH | `approach_height` above the cube, turning the wrist to the cube's yaw on the way | transit | open | reached |
| DESCEND | the cube's centre | fine | open | reached |
| GRASP | stays | – | close | `grasp_steps` passed |
| LIFT | `lift_height` above the grasp point | fine | closed | reached |
| TRANSPORT | above the box centre, same height | transit | closed | reached |
| LOWER | `release_height` above grasp height, just clear of the walls | fine | closed | reached |
| RELEASE | stays | – | open | `release_steps` passed |
| RETREAT | back up to `lift_height` | transit | open | reached, then DONE (holds) |

Each `act()`:
1. Moves a commanded point toward the phase's waypoint by at most `speed / control_hz`, so the hand
   travels in straight lines at a steady speed.
2. Solves IK for it with the fingers pointing down (`top_down_quat`).
3. Returns `[7 joint targets, gripper]`.

A moving phase is "reached" once the commanded point is at the waypoint and the real hand is
within `position_tolerance` of it.

The cube's yaw is folded into ±45° (a cube looks the same every 90°), so the wrist never turns more
than 45°. The episode usually ends during RELEASE: the env terminates as soon as the cube rests in
the box.

**Why two speeds:** lifting at transit speed (0.25 m/s) let the cube slip out of the fingers in
about 1 in 10 episodes. Near the cube the hand moves at 0.10 m/s and waits 0.6 s for the grip to
settle. With that, the expert succeeds on 100% of the seeds tried.

## Settings (`ExpertConfig`, `expert:` in the YAML)

| Field | Default | Meaning |
| --- | --- | --- |
| `approach_height` | 0.10 m | line up this far above the cube before descending |
| `lift_height` | 0.15 m | carry height above the grasp point |
| `release_height` | 0.05 m | let go this far above grasp height, over the box |
| `transit_speed` | 0.25 m/s | approach, transport, retreat |
| `fine_speed` | 0.10 m/s | descend, lift, lower |
| `position_tolerance` | 5 mm | how close counts as "reached" |
| `grasp_steps` | 12 (0.6 s) | wait for the fingers to close |
| `release_steps` | 10 (0.5 s) | wait for the fingers to open |
