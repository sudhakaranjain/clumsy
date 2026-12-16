from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest
from numpy.typing import NDArray

from malibu_lab.robots.clumsy.config import ClumsyConfig
from malibu_lab.robots.clumsy.envs import ClumsyEnv
from malibu_lab.robots.clumsy.experts import Phase, PickPlaceExpert

CLOSED = {Phase.GRASP, Phase.LIFT, Phase.TRANSPORT, Phase.LOWER}


@dataclass
class Episode:
    """What happened at every step of one expert episode."""

    actions: list[NDArray[np.float32]] = field(default_factory=list)
    phases: list[Phase] = field(default_factory=list)
    cube_z: list[float] = field(default_factory=list)
    success: bool = False


def run_episode(env: ClumsyEnv, expert: PickPlaceExpert, seed: int, max_steps: int) -> Episode:
    _, info = env.reset(seed=seed)
    expert.reset()
    target = info["target_object"]
    episode = Episode()
    for _ in range(max_steps):
        action = expert.act()
        *_, terminated, truncated, step_info = env.step(action)
        episode.actions.append(action)
        episode.phases.append(expert.phase)
        episode.cube_z.append(float(env.data.body(target).xpos[2]))
        if terminated or truncated:
            episode.success = bool(step_info["is_success"])
            break
    return episode


@pytest.fixture(scope="module")
def module_env(config: ClumsyConfig) -> Iterator[ClumsyEnv]:
    env = ClumsyEnv(config)
    yield env
    env.close()


@pytest.fixture(scope="module")
def episode(module_env: ClumsyEnv, config: ClumsyConfig) -> Episode:
    expert = PickPlaceExpert(module_env, config.expert)
    return run_episode(module_env, expert, seed=3, max_steps=module_env.max_episode_steps)


def test_actions_are_valid(module_env: ClumsyEnv, episode: Episode) -> None:
    for action in episode.actions:
        assert action.shape == (8,)
        assert action.dtype == np.float32
        assert module_env.action_space.contains(action)


def test_phases_run_in_order(episode: Episode) -> None:
    visited = [p for i, p in enumerate(episode.phases) if i == 0 or p != episode.phases[i - 1]]
    order = list(Phase)
    assert visited == order[: len(visited)]
    assert Phase.RELEASE in visited


def test_gripper_closes_only_while_holding(episode: Episode) -> None:
    for action, phase in zip(episode.actions, episode.phases, strict=True):
        assert action[7] == (0.0 if phase in CLOSED else 1.0)


def test_grasp_holds_during_lift(episode: Episode) -> None:
    start_z = episode.cube_z[0]
    carried_z = episode.cube_z[episode.phases.index(Phase.TRANSPORT)]
    assert carried_z - start_z > 0.10


def test_episode_succeeds(episode: Episode) -> None:
    assert episode.success


def test_same_seed_gives_same_actions(module_env: ClumsyEnv, config: ClumsyConfig) -> None:
    expert = PickPlaceExpert(module_env, config.expert)
    first = run_episode(module_env, expert, seed=5, max_steps=60)
    second = run_episode(module_env, expert, seed=5, max_steps=60)
    np.testing.assert_array_equal(np.array(first.actions), np.array(second.actions))


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(10))
def test_succeeds_on_fixed_seeds(module_env: ClumsyEnv, config: ClumsyConfig, seed: int) -> None:
    expert = PickPlaceExpert(module_env, config.expert)
    episode = run_episode(module_env, expert, seed=seed, max_steps=module_env.max_episode_steps)
    assert episode.success
