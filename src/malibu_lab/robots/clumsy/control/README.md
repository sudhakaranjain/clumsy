# `malibu_lab.robots.clumsy.control`: hand poses to joint angles

Back to the [package code map](../README.md).

The env's action is 7 joint angles + gripper, but tasks are described as hand poses ("10 cm above
the red cube, fingers pointing down"). A controller translates between the two:

```python
from malibu_lab.robots.clumsy.control import DifferentialIKController, top_down_quat

ik = DifferentialIKController(env.robot, env.config.ik)
joints = ik.solve(target_pos, top_down_quat(cube_yaw))  # shape (7,)
action = np.append(joints, gripper_opening)  # ready for env.step
```

The hand pose is that of the **TCP** (tool-centre point), the spot between the fingertips. Its
orientation is a quaternion `(w, x, y, z)`. `top_down_quat(yaw)` builds the grasp orientation:
fingers pointing straight down, turned by `yaw` about the vertical axis.

## How `DifferentialIKController` solves

It runs an iterative optimisation, much like gradient descent on the pose error. The input it
optimises is the joint angles:

1. **Error:** target pose minus the current TCP pose. That's 3 position numbers plus 3 rotation
   numbers (axis × angle).
2. **Jacobian `J`** (6×7): how the TCP moves per small turn of each joint.
3. **Step:** `Δq = Jᵀ(JJᵀ + λ²I)⁻¹ · error`. This is least squares with ridge damping `λ`, so steps
   stay sane near singular (fully stretched) poses.
4. **Posture:** add `(I − J⁺J) · k · (q_home − q)`. This pulls the spare 7th degree of freedom
   (the elbow swing) toward the home posture. It's projected so it can't move the hand, and it
   keeps the arm shape consistent and away from joint limits.
5. **Clip and repeat:** cap the step, clip to the joint limits, and repeat until within tolerance.

The solver works on a private copy of the simulation state, warm-started from the live arm, so
calling `solve` never disturbs the running simulation.

It is a **local** solver: it finds a solution near the current arm shape. Every pose over the
table is reached to within 1 mm. Poses that need a very different arm shape, such as the hand
behind the robot, can stall at a joint limit. Moving in small steps avoids this, and that's how the
scripted expert (Step 4) will use it.

## Settings (`IKConfig`, `ik:` in the YAML)

| Field | Default | Tunes |
| --- | --- | --- |
| `damping` | 0.05 | `λ`: larger gives smoother but slower convergence |
| `max_iters` | 100 | iterations per `solve` (typically 5–30 are used) |
| `pos_tolerance` | 1 mm | stop when the position error is below this |
| `rot_tolerance` | 0.01 rad | stop when the orientation error is below this |
| `max_step` | 0.2 rad | largest change of any joint in one iteration |
| `nullspace_gain` | 0.5 | `k`: strength of the pull toward the home posture |

## Theory

Frames, rotation formats, forward kinematics, the Jacobian, damping and the null space are
explained with ML analogies in the kinematics primer, `~/Desktop/clumsy_kinematics_primer.pdf`.
