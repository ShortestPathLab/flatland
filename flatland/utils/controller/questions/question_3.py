"""Question type 3: deadlines, malfunctions, and replanning on disruption."""

import copy
import time
from typing import List, Optional

from flatland.envs.rail_env import RailEnv

from ..actions import check_conflict
from ..paths import fast_copy_paths
from ..printing import debug_pause, dprint, dprint_path, wprint
from ..report import fmt
from .base import Question

__all__ = ["Question3"]

#: An agent removed from the grid after reaching its target (RailAgentStatus).
DONE_REMOVED = 3
#: Statuses below this mean the agent is still travelling.
FIRST_DONE_STATUS = 2


class Question3(Question):
    number = 3
    blurb = "several agents with deadlines and malfunctions, replan() on disruption"
    uses_deadlines = True
    uses_malfunctions = True

    def prepare(self, env: RailEnv, test_case: str, index: int) -> None:
        """Give every agent a deadline before the episode starts.

        Deadlines either come from the files the caller supplied, one per test
        case, or are generated and saved beside the test case so that a later
        run can be scored against the same ones.
        """
        super().prepare(env, test_case, index)
        if self.ddl:
            deadlines = env.read_deadlines(self.ddl[index])
        else:
            deadlines = env.generate_deadlines(
                self.ddl_scale,
                group_size=max(1, len(env.agents) // 5),
                malfunction_scale=self._malfunction_slack(env),
            )
            env.save_deadlines(test_case[:-4], deadlines)
        env.set_deadlines(deadlines)

    @staticmethod
    def _malfunction_slack(env: RailEnv) -> float:
        """How far to stretch generated deadlines to allow for breakdowns.

        A deadline set from the shortest path alone would be unreachable on a
        level where agents break down regularly, so it is scaled by the delay
        an average agent can expect to accumulate crossing the grid.
        """
        process = env.malfunction_process_data
        span = env.width + env.height
        average_duration = (process.min_duration + process.max_duration) / 2
        expected_delay = process.malfunction_rate * span * average_duration
        return 1 + expected_delay / span / 2

    def describe_deadlines(self) -> Optional[str]:
        if self.ddl:
            return "read from the given .ddl files"
        return "generated per test case, ddl_scale={}".format(fmt(self.ddl_scale))

    def plan(self, env: RailEnv) -> List[list]:
        """Ask the planner for every path at once, knowing every deadline."""
        with self.quiet():
            path_all = self.get_path(
                copy.deepcopy(env.agents),
                copy.deepcopy(env.rail),
                env._max_episode_steps,
            )
        if self.debug:
            if len(path_all) != len(env.agents):
                wprint(
                    "get_path() returned {} path(s) for {} agents.".format(
                        len(path_all), len(env.agents)
                    )
                )
            for agent_id in range(0, min(len(path_all), len(env.agents))):
                dprint_path(agent_id, path_all[agent_id])
        return path_all

    def revise(
        self,
        env: RailEnv,
        time_step: int,
        path_all: List[list],
        malfunctioning_before: List[bool],
    ) -> List[list]:
        """Call replan() if anything has gone wrong since the last timestep.

        Two things count as going wrong: an agent has just broken down, or an
        agent is not where its path said it would be, because its move was
        blocked. Agents that have simply run off the end of their path are
        reported to replan() as well, but on their own they are not a reason
        to call it: a plan that is merely finished is not a plan that failed.
        """
        conflict, failed_agents = self._failed_moves(env, time_step, path_all)
        stranded = self._agents_without_a_path(env, time_step, path_all)
        broken = self._newly_broken(env, malfunctioning_before)
        failed_agents = failed_agents + stranded

        if self.debug:
            for handle in broken:
                agent = env.agents[handle]
                wprint(
                    "Timestep {}: agent {} malfunctioned at {}, immobilised for the next {} timestep(s).".format(
                        time_step,
                        handle,
                        agent.position,
                        agent.malfunction_data["malfunction"],
                    )
                )

        if not broken and not conflict:
            return path_all

        if self.debug:
            dprint(
                "Timestep {}: calling replan() (malfunctioning agents: {}; off-plan or out-of-path agents: {}) ...".format(
                    time_step, broken, failed_agents
                )
            )
        assert (
            self.replan is not None
        ), "a replan function is required for question type 3."
        started = time.time()
        with self.quiet():
            new_paths = self.replan(
                copy.deepcopy(env.agents),
                copy.deepcopy(env.rail),
                time_step,
                fast_copy_paths(path_all),
                env._max_episode_steps,
                broken,
                failed_agents,
            )
        elapsed = time.time() - started
        self.revision_seconds += elapsed
        if self.debug:
            dprint("replan() returned in {}s.".format(fmt(elapsed)))
        return new_paths

    def _failed_moves(self, env: RailEnv, time_step: int, path_all: List[list]):
        """Agents that are not where their path said they would be by now."""
        if time_step == 0:
            # Nothing has been asked of anyone yet, so nothing can have failed.
            return False, []
        conflict, failed_agents = check_conflict(time_step, path_all, env, self.debug)
        if conflict and self.debug:
            debug_pause()
        return conflict, failed_agents

    @staticmethod
    def _agents_without_a_path(env: RailEnv, time_step: int, path_all: List[list]):
        """Agents still travelling whose path has run out."""
        return [
            agent.handle
            for agent in env.agents
            if agent.status != DONE_REMOVED and time_step >= len(path_all[agent.handle])
        ]

    @staticmethod
    def _newly_broken(env: RailEnv, malfunctioning_before: List[bool]):
        """Agents that broke down on this timestep, not before it."""
        return [
            agent.handle
            for agent in env.agents
            if agent.malfunction_data["malfunction"] > 0
            and agent.status < FIRST_DONE_STATUS
            and not malfunctioning_before[agent.handle]
        ]
