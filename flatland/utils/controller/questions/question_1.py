"""Question type 1: plan one path for one agent."""

import copy
from typing import List

from flatland.envs.rail_env import RailEnv

from ..printing import dprint_path
from .base import Question

__all__ = ["Question1"]


class Question1(Question):
    number = 1
    blurb = "one agent, one path from get_path()"

    def plan(self, env: RailEnv) -> List[list]:
        """Ask the planner for agent 0's path.

        Only agent 0 is planned for, so this question expects a test case with
        a single agent. Given more, the extra agents have no path at all and
        the episode ends as soon as agent 0 runs out of its own.
        """
        agent = env.agents[0]
        with self.quiet():
            path = self.get_path(
                agent.initial_position,
                agent.initial_direction,
                agent.target,
                copy.deepcopy(env.rail),
                env._max_episode_steps,
            )
        if self.debug:
            dprint_path(0, path)
        return [path[:]]
