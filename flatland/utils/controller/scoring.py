"""How a run is turned into a score.

The scoring model lives here, apart from the episode loop, so that it can be
read (and tested) without a rail environment in the way. Every rule stated
below is pinned by ``tests/test_controller_scoring.py``; change one and that
file should fail.

Two counters are kept per agent. The episode loop ticks both once per timestep,
for as long as that agent has not yet reached its target:

    ``cost[i]``     every timestep agent ``i`` is still travelling
    ``penalty[i]``  every one of those timesteps from agent ``i``'s deadline
                    onwards. Question type 3 only: there are no deadlines in
                    question types 1 and 2, so penalty stays zero throughout.

A late agent therefore pays for each late timestep twice, once in each counter.
That is deliberate: lateness is meant to hurt roughly double what ordinary
travel time does. ``penalty_scale`` tilts that ratio further if you want it.

A deadline of ``D`` is a budget of ``D`` timesteps of travel, so an agent that
arrives at ``T`` owes ``max(0, T - D)``, which is exactly the number of
timesteps by which it is late. Arriving at ``D`` is on time and free. This is
the same boundary the reported ``DDLs met`` count uses, so the two never
disagree. ``None`` means an agent has no deadline; ``0`` is a real deadline
that happens to be immediate, not a missing one.

**An agent that never arrives is scored as though it arrived at the failure
charge**: cost is charged at ``failure_cost``, and penalty is *restated* by
:func:`deadline_penalty` rather than left at whatever it happened to accrue.

``failure_cost`` defaults to the episode limit, which is the smallest value
that keeps failing at least as bad as the slowest possible arrival. It is a
separate knob from the limit because the two want different things: the limit
is how long we are willing to simulate, and raising it to make failure hurt
also hands every planner more time to succeed, which pulls the other way. Set
``failure_cost`` above the limit to make failure strictly worse than any
arrival, without lengthening a single episode.
The restatement is the part that is easy to get wrong. The episode loop can
stop early: once every path is exhausted there is nothing left to simulate, so
it breaks out. If penalty were left as accrued, a planner could hand back empty
paths, end the episode at timestep 2 with a near-zero penalty, and still pay
only the same capped cost as a planner that ran the full episode and failed
honestly. Giving up would score strictly better than trying. It must not.

The three reported numbers:

    ``SIC``        ``sum(cost)``, the sum of individual costs
    ``Final SIC``  ``SIC + penalty_scale * sum(penalty)``
    ``P Score``    ``Final SIC / number of agents``, rounded down

All three are costs, so lower is better.
"""

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, TypedDict

if TYPE_CHECKING:
    from flatland.envs.rail_env import RailEnv

__all__ = [
    "RunStatistics",
    "accrues_penalty",
    "deadline_penalty",
    "final_sic",
    "has_arrived",
    "new_statistics",
    "p_score",
    "score_episode",
    "tally_timestep",
]

#: Agent statuses that mean "has reached its target" (RailAgentStatus DONE and
#: DONE_REMOVED). Which of the two an agent ends up in depends only on whether
#: the environment takes arrived agents off the grid.
DONE_STATUSES = (2, 3)


def has_arrived(agent) -> bool:
    """True if ``agent`` reached its target.

    Use this, never the environment's ``dones`` dict. ``RailEnv.step`` sets
    ``dones[i]`` for *every* agent once the timestep limit is reached, arrived
    or not, so at the end of a full length episode ``dones`` says everyone
    finished even when nobody did. The agent's own status stays truthful.
    """
    return agent.status in DONE_STATUSES

#: One row of the per-test-case statistics table produced by ``evaluator``.
#: Declared with the functional syntax because some keys are not valid identifiers.
RunStatistics = TypedDict(
    "RunStatistics",
    {
        "test_case": str,
        "No. of agents": int,
        "time_step": int,
        "num_done": int,
        "deadlines_met": int,
        "sum_of_cost": int,
        "done_percentage": float,
        "all_done": bool,
        "cost": List[int],
        "penalty": List[int],
        # A scalar: sum_of_cost + penalty_scale * sum(penalty).
        "sic_final": int,
        "p": int,
    },
)


def new_statistics(test_name: str, num_agents: int) -> RunStatistics:
    """A zeroed statistics row for one test case."""
    return {
        "test_case": test_name,
        "No. of agents": num_agents,
        "time_step": 0,
        "num_done": 0,
        "deadlines_met": 0,
        "sum_of_cost": 0,
        "done_percentage": 0,
        "all_done": False,
        "cost": [0] * num_agents,
        "penalty": [0] * num_agents,
        "sic_final": 0,
        "p": 0,
    }


def accrues_penalty(time_step: int, deadline: Optional[int]) -> bool:
    """True if a still travelling agent owes one penalty for ``time_step``.

    The per-timestep rule, called from the episode loop.
    :func:`deadline_penalty` is its closed form, and the two are checked
    against each other in the tests.

    The comparison is ``>=``, not ``>``. A deadline of ``D`` is a budget of
    ``D`` timesteps of travel, namely ``0 .. D - 1``; an agent still going at
    timestep ``D`` has already spent the whole budget, so that timestep is the
    first late one. Ticking on ``>`` instead would let every late agent off by
    exactly one timestep, and an agent that missed its deadline by one would
    pay nothing at all while still being reported as having missed it.
    """
    return deadline is not None and time_step >= deadline


def deadline_penalty(arrival: int, deadline: Optional[int]) -> int:
    """Total penalty owed by an agent that reaches its target at ``arrival``.

    An agent arriving at timestep ``arrival`` was still travelling at timesteps
    ``0 .. arrival - 1`` and owes one for each of those from ``deadline``
    onwards, which comes to ``max(0, arrival - deadline)``: exactly the number
    of timesteps by which it is late.

    Arriving *at* the deadline is free, and one timestep later costs one. This
    is the same boundary that ``deadlines_met`` reports on, so the two always
    agree: an agent owes a penalty if and only if it missed its deadline.

    Agents with no deadline (every agent in question types 1 and 2) owe
    nothing. A deadline of ``0`` is a real deadline, not a missing one; only
    ``None`` means there is none.
    """
    if deadline is None:
        return 0
    return max(0, arrival - deadline)


def final_sic(
    sum_of_cost: int, penalties: Sequence[int], penalty_scale: float
) -> int:
    """``Final SIC``: travel cost plus weighted lateness."""
    return sum_of_cost + round(penalty_scale * sum(penalties))


def p_score(sic: int, num_agents: int) -> int:
    """``P Score``: ``Final SIC`` per agent, rounded down. Lower is better."""
    return int(sic / num_agents)


def tally_timestep(
    env: "RailEnv",
    statistic: RunStatistics,
    time_step: int,
    with_deadlines: bool,
    already_done: Set[int],
) -> List[int]:
    """Charge one timestep to every agent that has not reached its target.

    Called once per timestep, after the environment has stepped. Returns the
    handles of the agents that arrived on this timestep, which is only used for
    reporting.
    """
    num_done = 0
    num_deadlines_met = 0
    newly_done = []
    for agent_id in range(0, len(env.agents)):
        deadline: Optional[int] = env.agents[agent_id].deadline
        if has_arrived(env.agents[agent_id]):
            num_done += 1
            if agent_id not in already_done:
                already_done.add(agent_id)
                newly_done.append(agent_id)
            # An agent with no deadline cannot miss one, so it counts as met.
            # The test is "is not None", not truthiness: a deadline of 0 is a
            # real deadline (arrive before moving), and treating it as absent
            # here while the penalty side charges it made the two halves of
            # the same rule disagree.
            if with_deadlines and deadline is not None:
                if statistic["cost"][agent_id] <= deadline:
                    num_deadlines_met += 1
            else:
                num_deadlines_met += 1
        else:
            if with_deadlines and accrues_penalty(time_step, deadline):
                statistic["penalty"][agent_id] += 1
            statistic["cost"][agent_id] += 1

    statistic["num_done"] = num_done
    statistic["done_percentage"] = round(num_done / len(env.agents), 2)
    statistic["deadlines_met"] = num_deadlines_met
    return newly_done


def score_episode(
    env: "RailEnv",
    statistic: RunStatistics,
    penalty_scale: float,
    failure_cost: Optional[int] = None,
) -> None:
    """Close out an episode: charge the agents that never arrived, then score.

    An agent that never arrived is scored as if it arrived at ``failure_cost``,
    in *both* counters. Charging the cost but keeping the penalty as accrued is
    the bug this restatement exists to prevent: the loop can stop early once
    every path is exhausted, so a planner handing back empty paths would end
    the episode almost immediately with a near zero penalty, yet pay the same
    capped cost as one that ran the full episode and failed honestly.

    ``failure_cost`` defaults to the episode limit. Raise it to make failing
    strictly worse than arriving slowly; that is what it is for, and unlike
    raising the episode limit it costs nothing to simulate. Below the limit it
    would make failing *cheaper* than a slow arrival, which is why the default
    is the floor rather than something smaller.

    Which agents arrived is read from :func:`has_arrived`, never from the
    environment's ``dones``. See that function for why they are not the same
    thing at the end of a full length episode.
    """
    if failure_cost is None:
        failure_cost = env._max_episode_steps
    assert failure_cost is not None, "the env must be reset before scoring"
    for agent_id in range(0, len(env.agents)):
        if has_arrived(env.agents[agent_id]):
            statistic["sum_of_cost"] += statistic["cost"][agent_id]
        else:
            statistic["sum_of_cost"] += failure_cost
            statistic["penalty"][agent_id] = deadline_penalty(
                failure_cost, env.agents[agent_id].deadline
            )
    statistic["sic_final"] = final_sic(
        statistic["sum_of_cost"], statistic["penalty"], penalty_scale
    )
    statistic["p"] = p_score(statistic["sic_final"], len(env.agents))
