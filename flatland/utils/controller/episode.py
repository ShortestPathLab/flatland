"""Running a single episode: step the environment until the agents are done.

The loop is the same whatever the question type. Everything that differs sits
behind :meth:`Question.revise`, which question type 3 uses to replan after a
breakdown or a blocked move and the others leave alone.
"""

from typing import List, Optional, Set

from flatland.envs.rail_env import RailEnv

from .actions import path_controller
from .printing import debug_pause, dprint, wprint
from .questions import Question
from .rendering import Renderer
from .scoring import RunStatistics, tally_timestep

__all__ = ["run_episode"]

#: An agent is still travelling while its status is below this (RailAgentStatus
#: DONE). Used to spot breakdowns that matter, as an arrived agent that is
#: flagged as malfunctioning is of no interest to anyone.
FIRST_DONE_STATUS = 2


def run_episode(
    env: RailEnv,
    question: Question,
    path_all: List[list],
    statistic: RunStatistics,
    renderer: Optional[Renderer] = None,
    debug: bool = False,
) -> None:
    """Follow ``path_all`` until every agent has arrived or the episode ends.

    Updates ``statistic`` in place as it goes; scoring reads the result from
    there and from the agents themselves.

    An episode ends in one of three ways: every agent arrives, the timestep
    limit is reached, or every path runs out. The last of these stops the loop
    early because there is genuinely nothing left to simulate, and the agents
    that never arrived are scored at the full limit regardless. See
    :mod:`flatland.utils.controller.scoring`.
    """
    max_episode_steps = env._max_episode_steps
    assert max_episode_steps is not None, "the env must be reset before it is run"

    time_step = 0
    out_of_path = False
    inconsistent = False
    already_done: Set[int] = set()
    # step() returns this very dict, so this is the state before the first step.
    done = env.dones

    while time_step < max_episode_steps:
        if out_of_path:
            _report_exhausted_paths(statistic, env, time_step, debug)
            break
        if inconsistent and debug:
            debug_pause()

        action_dict, out_of_path, inconsistent = path_controller(
            time_step, env, path_all, debug
        )
        statistic["time_step"] = time_step

        malfunctioning_before = _malfunctioning(env)
        _obs, _rewards, done, _info = env.step(action_dict)

        if renderer is not None:
            renderer.draw()

        path_all = question.revise(env, time_step, path_all, malfunctioning_before)

        newly_done = tally_timestep(
            env, statistic, time_step, question.uses_deadlines, already_done
        )
        if debug and newly_done:
            dprint(
                "Timestep {}: agent(s) {} reached their target ({}/{} done).".format(
                    time_step, newly_done, statistic["num_done"], len(env.agents)
                )
            )

        # From the agents' own statuses, not from done["__all__"]: the
        # environment flips every agent to done once the timestep limit is
        # reached, so trusting it here would report a timed out episode as a
        # completed one.
        statistic["all_done"] = statistic["num_done"] == len(env.agents)

        if done["__all__"]:
            # The environment also raises this flag when it runs out of
            # timesteps, so it does not on its own mean everyone made it. The
            # report for that case is printed after the loop.
            if debug and statistic["all_done"]:
                dprint(
                    "Timestep {}: all {} agents reached their targets. Moving to the next test.".format(
                        time_step, len(env.agents)
                    )
                )
            break
        time_step += 1

    if debug and not statistic["all_done"] and not out_of_path:
        dprint(
            "Timestep limit ({}) reached with {}/{} agents at their target. Moving to the next test.".format(
                max_episode_steps, statistic["num_done"], len(env.agents)
            )
        )


def _malfunctioning(env: RailEnv) -> List[bool]:
    """Which agents are broken down right now, one flag per handle.

    Taken before the step so that the step after it can tell a fresh breakdown
    from one that was already under way.
    """
    return [
        agent.malfunction_data["malfunction"] > 0 and agent.status < FIRST_DONE_STATUS
        for agent in env.agents
    ]


def _report_exhausted_paths(
    statistic: RunStatistics, env: RailEnv, time_step: int, debug: bool
) -> None:
    if not debug:
        return
    wprint(
        "Timestep {}: every path is exhausted, but only {}/{} agents reached their target.".format(
            time_step, statistic["num_done"], len(env.agents)
        )
    )
    wprint(
        "The paths are too short to finish test {}. Ending this test.".format(
            statistic["test_case"]
        )
    )
    debug_pause("[DEBUG]  Press Enter to move to the next test: ")
