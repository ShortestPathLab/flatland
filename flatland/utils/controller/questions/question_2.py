"""Question type 2: plan the agents one at a time, each aware of the last."""

import copy
from typing import List

from flatland.envs.rail_env import RailEnv

from ..printing import dprint_path
from .base import Question

__all__ = ["Question2"]


class Question2(Question):
    number = 2
    blurb = "several agents, one path each from get_path(), planned in turn"

    def plan(self, env: RailEnv) -> List[list]:
        """Ask the planner for one path per agent, in handle order.

        Each call is given the paths already planned for the agents before it,
        so a planner can route around them. Nothing is replanned afterwards,
        so an agent that is blocked by a later one simply loses the race.
        """
        path_all: List[list] = []
        for agent_id in range(0, len(env.agents)):
            agent = env.agents[agent_id]
            with self.quiet():
                path = self.get_path(
                    agent.initial_position,
                    agent.initial_direction,
                    agent.target,
                    copy.deepcopy(env.rail),
                    agent_id,
                    path_all[:],
                    env._max_episode_steps,
                )
            path_all.append(path[:])
            if self.debug:
                dprint_path(agent_id, path)
        return path_all
