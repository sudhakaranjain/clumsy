"""Run an expert in the environment and record the episode."""

from __future__ import annotations

from clumsy.data.base import DatasetWriter
from clumsy.envs.clumsy_env import ClumsyEnv
from clumsy.experts.base import Expert


def record_episode(env: ClumsyEnv, expert: Expert, writer: DatasetWriter, seed: int) -> bool:
    """
    Record one expert episode; keep it only if the task succeeds.

    Each frame pairs the observation *before* a step with the action taken from it,
    which is the (input, label) pair behaviour cloning trains on. The final observation
    has no action and is not recorded.

    :param env: The environment to run.
    :param expert: The expert choosing the actions.
    :param writer: Where the frames go.
    :param seed: Seed for ``env.reset``; determines the scene and instruction.

    :returns: ``True`` if the episode succeeded and was saved, ``False`` if discarded.
    """
    observation, info = env.reset(seed=seed)
    expert.reset()
    instruction = info["instruction"]
    while True:
        action = expert.act()
        writer.add_frame(observation, action, instruction)
        observation, _, terminated, truncated, step_info = env.step(action)
        if terminated or truncated:
            break
    success = bool(step_info["is_success"])
    if success:
        writer.save_episode()
    else:
        writer.discard_episode()
    return success
