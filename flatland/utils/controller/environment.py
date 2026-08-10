"""Loading a test case into a rail environment."""

from typing import Optional

from flatland.core.env_observation_builder import DummyObservationBuilder
from flatland.envs.malfunction_generators import malfunction_from_file
from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_generators import rail_from_file
from flatland.envs.schedule_generators import schedule_from_file

__all__ = ["load_test_case"]


def load_test_case(
    test_case: str, with_malfunctions: bool, max_steps: Optional[int] = None
) -> RailEnv:
    """Build and reset the environment for one test case file.

    ``max_steps`` overrides the episode limit recorded in the file. It has to
    be applied after the reset, never before: ``reset()`` takes
    ``_max_episode_steps`` from the schedule generator, so a cap set any
    earlier is silently overwritten.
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
    if max_steps is not None:
        env._max_episode_steps = max_steps
    assert (
        env._max_episode_steps is not None
    ), "the env must be reset before it can be evaluated."
    return env
