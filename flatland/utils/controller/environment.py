"""Loading a test case into a rail environment."""

from typing import Callable, Optional, Union

from flatland.core.env_observation_builder import DummyObservationBuilder
from flatland.envs.malfunction_generators import malfunction_from_file
from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_generators import rail_from_file
from flatland.envs.schedule_generators import schedule_from_file

__all__ = ["load_test_case"]

#: An episode limit, or a rule for working one out from the level itself.
#: The callable is passed ``(rail, num_agents)``, which is the signature
#: :func:`flatland.envs.schedule_generators.episode_horizon` already has.
EpisodeLimit = Union[int, Callable[..., int]]


def load_test_case(
    test_case: str,
    with_malfunctions: bool,
    max_steps: Optional[EpisodeLimit] = None,
) -> RailEnv:
    """Build and reset the environment for one test case file.

    ``max_steps`` overrides the episode limit recorded in the file. Pass an
    integer to set it directly, or a callable to derive it from the level: the
    callable is given ``(rail, num_agents)`` and its result is used, which is
    how one rule can be applied to levels whose recorded limits came from
    different generators.

    Either way the override has to be applied after the reset, never before:
    ``reset()`` takes ``_max_episode_steps`` from the schedule generator, so a
    limit set any earlier is silently overwritten.
    """
    env = RailEnv(
        width=1,
        height=1,
        rail_generator=rail_from_file(test_case),
        schedule_generator=schedule_from_file(test_case),
        # Take agents off the grid once they arrive, to make room for others.
        remove_agents_at_target=True,
        malfunction_generator_and_process_data=(
            malfunction_from_file(test_case) if with_malfunctions else None
        ),
        # This harness never reads the observations step() returns, and the
        # default GlobalObsForRailEnv builds full grid arrays per agent per
        # step, which on large levels was most of the episode runtime.
        obs_builder_object=DummyObservationBuilder(),
    )
    env.reset()
    if callable(max_steps):
        env._max_episode_steps = max_steps(env.rail, env.get_num_agents())
    elif max_steps is not None:
        env._max_episode_steps = max_steps
    assert (
        env._max_episode_steps is not None
    ), "the env must be reset before it can be evaluated."
    return env
