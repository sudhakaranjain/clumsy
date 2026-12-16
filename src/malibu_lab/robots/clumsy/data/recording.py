"""Run an expert in the environment and record the episode."""

from __future__ import annotations

from malibu_lab.robots.clumsy.data.base import DatasetWriter
from malibu_lab.robots.clumsy.envs.clumsy_env import ClumsyEnv
from malibu_lab.robots.clumsy.experts.base import Expert
from malibu_lab.robots.clumsy.randomization import ActionNoise


def record_episode(
    env: ClumsyEnv,
    expert: Expert,
    writer: DatasetWriter,
    seed: int,
    noise: ActionNoise | None = None,
) -> bool:
    """
    Record one expert episode; keep it only if the task succeeds.

    Each frame pairs the observation *before* a step with the action taken from it,
    which is the (input, label) pair behaviour cloning trains on. The final observation
    has no action and is not recorded. With ``noise``, the robot executes a perturbed
    action while the clean expert action is stored, so the data shows recoveries (DART).

    :param env: The environment to run.
    :param expert: The expert choosing the actions.
    :param writer: Where the frames go.
    :param seed: Seed for ``env.reset``; determines the scene and instruction.
    :param noise: Optional action noise; drawn from the environment's seeded generator.

    :returns: ``True`` if the episode succeeded and was saved, ``False`` if discarded.
    """
    observation, info = env.reset(seed=seed)
    expert.reset()
    if noise is not None:
        noise.reset(env.np_random)
    instruction = info["instruction"]
    while True:
        action = expert.act()
        writer.add_frame(observation, action, instruction)
        executed = action if noise is None else noise.apply(action)
        observation, _, terminated, truncated, step_info = env.step(executed)
        if terminated or truncated:
            break
    success = bool(step_info["is_success"])
    if success:
        writer.save_episode()
    else:
        writer.discard_episode()
    return success
