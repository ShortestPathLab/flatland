"""What the evaluation harness scores, and why.

These tests are the specification for
:mod:`flatland.utils.controller.scoring`. They are written to be read: if you
are changing how runs are scored, the assertions below say what the current
rules are and the docstrings say why each one is there. Breaking one should be
a deliberate decision, not a surprise.

The end-to-end cases run against ``examples/test_0.pkl``, an 8x8 two-agent
level whose recorded malfunction rate is 0.0. Nothing in a run of it is random,
so exact scores can be asserted.
"""

import copy
import inspect
import io
import os
import pickle
from contextlib import redirect_stdout

import numpy as np
import pytest

from flatland.core.env_observation_builder import DummyObservationBuilder
from flatland.envs.malfunction_generators import malfunction_from_file
from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_env_shortest_paths import get_shortest_paths
from flatland.envs.rail_generators import rail_from_file
from flatland.envs.schedule_generators import episode_horizon, schedule_from_file
from flatland.utils.controller import (
    build_question,
    evaluator,
    fast_copy_paths,
    has_arrived,
    load_test_case,
    run_episode,
    score_episode,
)
from flatland.utils.controller.report import fmt, setup_lines
from flatland.utils.controller.scoring import (
    RunStatistics,
    accrues_penalty,
    deadline_penalty,
    final_sic,
    new_statistics,
    p_score,
)

TEST_CASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "test_0.pkl"
)

#: Every episode below is capped here rather than at the level's own limit, so
#: the expected scores are stated in the tests instead of read out of a pickle.
HORIZON = 60


# helpers


def _load_env():
    """The environment exactly as ``evaluator`` builds it for question type 3."""
    env = RailEnv(
        width=1,
        height=1,
        rail_generator=rail_from_file(TEST_CASE),
        schedule_generator=schedule_from_file(TEST_CASE),
        remove_agents_at_target=True,
        malfunction_generator_and_process_data=malfunction_from_file(TEST_CASE),
        obs_builder_object=DummyObservationBuilder(),
    )
    env.reset()
    return env


def shortest_paths():
    """A working path per agent, in the harness's ``[(x, y), ...]`` format."""
    env = _load_env()
    return {
        handle: [tuple(int(v) for v in wp.position) for wp in waypoints]
        for handle, waypoints in get_shortest_paths(env.distance_map).items()
    }


def deadline_file(tmp_path, deadlines):
    """Write a ``.ddl`` file, so tests pin deadlines instead of generating them.

    ``evaluator`` only generates deadlines when it is not given any, and
    ``generate_deadlines`` is unseeded, so passing a file keeps runs repeatable.
    """
    path = tmp_path / "{}.ddl".format("_".join(str(d) for d in deadlines))
    with open(path, "wb") as handle:
        pickle.dump(list(deadlines), handle)
    return str(path)


def keep_the_plan(agents, rail, time_step, path_all, max_ep_steps, broken, failed):
    """A replan() that changes nothing. Question type 3 requires one."""
    return path_all


def parse_table(output):
    """Every data row of the results table, keyed by column name."""
    rows = [
        [cell.strip() for cell in line.split("|")]
        for line in output.splitlines()
        if "|" in line
    ]
    header = rows[0]
    return [dict(zip(header, row)) for row in rows[1:]]


def evaluate_cases(
    get_path,
    cases,
    ddl=None,
    question_type=3,
    penalty_scale=1.0,
    max_steps=HORIZON,
    replan=None,
    failure_cost=None,
):
    """Run the evaluator and parse its table back off stdout.

    Returns ``(rows, output)``, where the last row is always the summary.
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        evaluator(
            get_path,
            cases,
            False,
            False,
            question_type,
            ddl,
            failure_cost=failure_cost,
            penalty_scale=penalty_scale,
            max_steps=max_steps,
            replan=replan or keep_the_plan,
        )
    output = buf.getvalue()
    return parse_table(output), output


def run(
    get_path,
    ddl=None,
    question_type=3,
    penalty_scale=1.0,
    max_steps=HORIZON,
    replan=None,
    failure_cost=None,
):
    """One test case. Returns ``(row, output)`` for that case."""
    rows, output = evaluate_cases(
        get_path,
        [TEST_CASE],
        [ddl] if ddl else None,
        question_type,
        penalty_scale,
        max_steps,
        replan,
        failure_cost,
    )
    return rows[0], output


def episode_statistic(paths, deadlines, max_steps=HORIZON, replan=None):
    """Run one episode directly, without the evaluator around it.

    The table only shows what a run scored. This reaches the ``RunStatistics``
    behind it, so flags that are never printed can be asserted on. Returns
    ``(statistic, env)``.
    """
    env = load_test_case(TEST_CASE, True, max_steps)
    env.set_deadlines(list(deadlines))
    question = build_question(
        3, get_path=lambda agents, rail, m: paths, replan=replan or keep_the_plan
    )
    statistic = new_statistics("direct", env.get_num_agents())
    run_episode(env, question, question.plan(env), statistic)
    score_episode(env, statistic, 1.0)
    return statistic, env


def malfunctioning_test_case(tmp_path, rate=10.0, min_duration=3, max_duration=5):
    """A copy of the level whose agents break down constantly.

    The shipped level records a malfunction rate of 0.0, so nothing ever breaks
    and the replan path for breakdowns would never be reached. Raising the rate
    in a throwaway copy keeps that path under test without committing another
    binary fixture.
    """
    with open(TEST_CASE, "rb") as handle:
        env_dict = pickle.load(handle)
    env_dict["malfunction"] = (rate, min_duration, max_duration)
    path = tmp_path / "malfunctioning.pkl"
    with open(path, "wb") as handle:
        pickle.dump(env_dict, handle)
    return str(path)


def waiting_at_the_start(path, timesteps):
    """``path`` with the agent standing still at its start for a while.

    The two shortest paths on this level cross head on in row 0, so one agent
    has to give way for both of them to arrive.
    """
    return [path[0]] * timesteps + path


def no_paths(agents, rail, max_ep_steps):
    """A planner that gives up: every agent gets an empty path."""
    return [[] for _ in agents]


def stalling_paths(agents, rail, max_ep_steps):
    """A planner that fills the episode but never gets anywhere."""
    return [[agent.initial_position] * max_ep_steps for agent in agents]


# the penalty rule


def test_deadline_penalty_is_the_closed_form_of_the_per_timestep_rule():
    """The two ways of counting lateness must never disagree.

    The episode loop ticks penalty one timestep at a time with
    ``accrues_penalty``; anything scoring an agent that never arrived uses the
    closed form ``deadline_penalty``. If they drift apart, an agent's score
    starts depending on whether the episode happened to run to completion,
    which is exactly the class of bug this module is arranged to prevent.
    """
    for deadline in (None, 0, 1, 5, 20):
        for arrival in range(0, 30):
            ticked = sum(accrues_penalty(t, deadline) for t in range(arrival))
            assert deadline_penalty(arrival, deadline) == ticked, (deadline, arrival)


def test_arriving_on_time_is_free_and_lateness_is_linear():
    """Penalty is one per late timestep, with no fixed charge for being late.

    A deadline of D is a budget of D timesteps of travel, so arriving at D is
    on time and each timestep beyond it costs one. Watch the boundary: 13
    against a deadline of 12 is one timestep late and owes one, not nothing.
    """
    assert deadline_penalty(arrival=10, deadline=12) == 0
    assert deadline_penalty(arrival=12, deadline=12) == 0
    assert deadline_penalty(arrival=13, deadline=12) == 1
    assert deadline_penalty(arrival=14, deadline=12) == 2
    assert deadline_penalty(arrival=20, deadline=12) == 8


def test_owing_a_penalty_means_the_same_thing_as_missing_the_deadline():
    """The penalty and the reported DDLs met count share one boundary.

    ``deadlines_met`` credits an agent whose arrival is at or before its
    deadline. Nothing may fall between the two rules: an agent reported as
    having missed its deadline must owe something for it, and one reported as
    having met it must owe nothing.
    """
    for deadline in (0, 1, 5, 20):
        for arrival in range(0, 30):
            met = arrival <= deadline
            owed = deadline_penalty(arrival, deadline)
            assert met == (owed == 0), (deadline, arrival, owed)


def test_an_agent_without_a_deadline_never_owes_a_penalty():
    """Question types 1 and 2 have no deadlines at all."""
    assert deadline_penalty(10_000, None) == 0
    assert not accrues_penalty(10_000, None)


def test_a_deadline_of_zero_is_a_real_deadline_not_a_missing_one():
    """Only None means "no deadline"; 0 means "arrive before moving".

    ``generate_deadlines`` produces 0 for an agent that starts on its target,
    so the value does occur. Reading it as "no deadline" would hand the
    tightest possible deadline a free pass.
    """
    assert accrues_penalty(0, 0)
    assert deadline_penalty(1, 0) == 1
    assert deadline_penalty(9, 0) == 9
    assert deadline_penalty(0, 0) == 0


def test_final_sic_weights_only_the_penalty():
    assert final_sic(100, [], 1.0) == 100
    assert final_sic(100, [3, 4], 1.0) == 107
    assert final_sic(100, [3, 4], 2.0) == 114


def test_p_score_is_cost_per_agent_rounded_down():
    assert p_score(101, 2) == 50
    assert p_score(100, 2) == 50


def test_a_fresh_statistics_row_starts_at_zero():
    stat = new_statistics("level_0/test_0", 3)
    assert stat["cost"] == [0, 0, 0]
    assert stat["penalty"] == [0, 0, 0]
    assert stat["No. of agents"] == 3


# scoring a whole run


def test_giving_up_early_scores_the_same_as_failing_slowly(tmp_path):
    """Regression test for the give-up-early loophole.

    The episode loop stops as soon as every path is exhausted, because there
    is nothing left to simulate. A planner that hands back empty paths
    ends its episode almost immediately, while one that stalls in place burns
    the whole horizon. Neither delivers a single agent, so neither may score
    better than the other. Before the penalty of an unfinished agent was
    restated at the episode limit, the quitter collected a near-zero penalty
    and won by a wide margin.
    """
    ddl = deadline_file(tmp_path, [10, 10])
    quitter, _ = run(no_paths, ddl=ddl)
    staller, _ = run(stalling_paths, ddl=ddl)

    assert quitter["Agents done"] == "0"
    assert staller["Agents done"] == "0"
    # The episodes really did run for different lengths ...
    assert int(quitter["Makespan"]) < int(staller["Makespan"])
    # ... and it made no difference to any scored quantity.
    for column in ("SIC", "Penalty", "Final SIC", "P Score"):
        assert quitter[column] == staller[column], column


def test_an_agent_that_never_arrives_is_scored_at_the_episode_limit(tmp_path):
    """Both counters are charged as though the agent arrived at the limit."""
    deadlines = [10, 40]
    row, _ = run(no_paths, ddl=deadline_file(tmp_path, deadlines))

    assert row["SIC"] == str(HORIZON * len(deadlines))
    assert row["Penalty"] == str(
        sum(deadline_penalty(HORIZON, d) for d in deadlines)
    )
    assert row["Final SIC"] == str(int(row["SIC"]) + int(row["Penalty"]))


def test_cost_is_arrival_time_and_lateness_is_charged_on_top(tmp_path):
    """A late timestep costs twice: once in cost, once in penalty.

    Agent 0 walks its shortest path and arrives; agent 1 is given no path and
    never departs, so it is scored at the episode limit. Running the same plan
    against two different deadlines for agent 0 isolates the penalty: the
    travel cost cannot move, because the plan did not.
    """
    paths = shortest_paths()
    arrival = len(paths[0]) - 1

    def plan(agents, rail, max_ep_steps):
        return [paths[0], []]

    # A deadline agent 1 cannot miss, so only agent 0's lateness is in play.
    on_time, _ = run(plan, ddl=deadline_file(tmp_path, [arrival, HORIZON]))
    late, _ = run(plan, ddl=deadline_file(tmp_path, [arrival - 5, HORIZON]))

    assert on_time["Agents done"] == "1"
    # Agent 0 pays its arrival time; agent 1 never arrives, so it pays the limit.
    assert on_time["SIC"] == str(arrival + HORIZON)
    assert on_time["Penalty"] == "0"

    # Same plan, same journey, same cost: the deadline moved, nothing else.
    assert late["SIC"] == on_time["SIC"]
    assert late["Penalty"] == str(deadline_penalty(arrival, arrival - 5))
    assert int(late["Final SIC"]) - int(on_time["Final SIC"]) == int(late["Penalty"])


def test_missing_a_deadline_by_one_timestep_costs_one(tmp_path):
    """The two reported deadline columns flip at the same point, end to end.

    Agent 0 arrives at ``arrival``. Given exactly that deadline it is on time
    and owes nothing; given one less it has missed by one and owes one. There
    is no gap in between where an agent is reported late but charged nothing.
    """
    paths = shortest_paths()
    arrival = len(paths[0]) - 1

    def plan(agents, rail, max_ep_steps):
        return [paths[0], []]

    on_time, _ = run(plan, ddl=deadline_file(tmp_path, [arrival, HORIZON]))
    one_late, _ = run(plan, ddl=deadline_file(tmp_path, [arrival - 1, HORIZON]))

    assert on_time["DDLs met"] == "1"
    assert on_time["Penalty"] == "0"
    assert one_late["DDLs met"] == "0"
    assert one_late["Penalty"] == "1"


def test_a_deadline_of_zero_is_charged_in_a_real_run(tmp_path):
    """An agent told to arrive before it moves owes its whole journey."""
    paths = shortest_paths()
    arrival = len(paths[0]) - 1

    row, _ = run(
        lambda agents, rail, m: [paths[0], []],
        ddl=deadline_file(tmp_path, [0, HORIZON]),
    )
    assert row["DDLs met"] == "0"
    assert row["Penalty"] == str(arrival)


def test_failure_cost_defaults_to_the_episode_limit(tmp_path):
    """Leaving it alone changes nothing, and the default is the sensible floor.

    Below the episode limit, failing would cost less than the slowest possible
    arrival, which would put the incentive back the wrong way round.
    """
    ddl = deadline_file(tmp_path, [10, 40])
    default, _ = run(no_paths, ddl=ddl)
    spelled_out, _ = run(no_paths, ddl=ddl, failure_cost=HORIZON)
    # Plan Time is wall clock and never repeats exactly.
    scored = [column for column in default if column != "Plan Time"]
    assert {c: default[c] for c in scored} == {c: spelled_out[c] for c in scored}


def test_failure_cost_charges_non_arrival_without_running_any_longer(tmp_path):
    """The point of separating it from the episode limit.

    Raising the limit to make failing hurt also hands every planner more time
    to succeed, so it cannot pull failing away from arriving slowly. This can:
    the episode is identical, only the charge for not finishing moves.
    """
    deadlines = [10, 40]
    ddl = deadline_file(tmp_path, deadlines)
    charge = 10 * HORIZON

    cheap, _ = run(no_paths, ddl=ddl)
    dear, _ = run(no_paths, ddl=ddl, failure_cost=charge)

    assert cheap["Makespan"] == dear["Makespan"], "the episode ran no longer"
    assert dear["SIC"] == str(charge * len(deadlines))
    assert dear["Penalty"] == str(
        sum(deadline_penalty(charge, deadline) for deadline in deadlines)
    )
    assert int(dear["P Score"]) > int(cheap["P Score"])


def test_failure_cost_is_charged_only_to_the_agents_that_failed(tmp_path):
    """Agent 0 walks to its target and pays its arrival time; agent 1 never
    departs and pays the failure charge."""
    paths = shortest_paths()
    arrival = len(paths[0]) - 1
    charge = 10 * HORIZON

    row, _ = run(
        lambda agents, rail, m: [paths[0], []],
        ddl=deadline_file(tmp_path, [HORIZON, HORIZON]),
        failure_cost=charge,
    )
    assert row["Agents done"] == "1"
    assert row["SIC"] == str(arrival + charge)
    assert row["Penalty"] == str(deadline_penalty(charge, HORIZON))


def test_the_episode_limit_is_recomputed_at_evaluation_time(tmp_path):
    """TEMPORARY(horizon-at-eval). Delete with the block of that name.

    With no ``max_steps`` given, the limit recorded in the test case is ignored
    and ``episode_horizon()`` is used instead, so levels built by different
    generators are scored under one rule. The example level records 96; its 8x8
    grid with 2 agents computes 192.

    Neither agent moves here, so every agent is charged the limit and SIC is
    exactly twice it.
    """
    env = _load_env()
    computed = episode_horizon(env.rail, env.get_num_agents())
    assert computed != env._max_episode_steps, "the recorded limit already matches"

    row, output = run(no_paths, ddl=deadline_file(tmp_path, [10, 40]), max_steps=None)

    assert row["SIC"] == str(computed * env.get_num_agents())
    assert "computed per test case by episode_horizon()" in output


def test_an_explicit_max_steps_still_wins(tmp_path):
    """The override has to keep working while the above is in place."""
    row, output = run(no_paths, ddl=deadline_file(tmp_path, [10, 40]), max_steps=40)
    assert row["SIC"] == str(40 * 2)
    assert "40 timesteps (overridden)" in output


def test_penalty_scale_multiplies_the_penalty_and_nothing_else(tmp_path):
    ddl = deadline_file(tmp_path, [10, 40])
    single, _ = run(no_paths, ddl=ddl, penalty_scale=1.0)
    double, _ = run(no_paths, ddl=ddl, penalty_scale=2.0)

    assert single["SIC"] == double["SIC"]
    assert single["Penalty"] == double["Penalty"]
    assert int(double["Final SIC"]) - int(single["Final SIC"]) == int(single["Penalty"])


def test_question_types_without_deadlines_never_accrue_penalty():
    """There are no deadlines outside question type 3, so penalty stays zero.

    Question type 2 stands in for both here. Question type 1 plans a single
    agent, so it cannot be run against this two agent level at all.
    """
    q2, _ = run(
        lambda pos, direction, target, rail, handle, planned, m: [],
        question_type=2,
    )
    assert q2["Penalty"] == "0"
    assert q2["Final SIC"] == q2["SIC"]


def test_every_agent_arriving_is_scored_and_reported_as_complete(tmp_path):
    """The success case: both agents reach their target and the run is clean.

    Agent 1 gives way for four timesteps first, because the two shortest paths
    cross head on. With generous deadlines nobody is late, so Final SIC is just
    the two arrival times added together.
    """
    paths = shortest_paths()
    plan = [paths[0], waiting_at_the_start(paths[1], 4)]
    arrivals = [len(path) - 1 for path in plan]

    row, _ = run(
        lambda agents, rail, m: plan, ddl=deadline_file(tmp_path, [HORIZON, HORIZON])
    )
    assert row["Agents done"] == "2"
    assert row["DDLs met"] == "2"
    assert row["SIC"] == str(sum(arrivals))
    assert row["Penalty"] == "0"
    assert row["Final SIC"] == row["SIC"]

    statistic, env = episode_statistic(plan, [HORIZON, HORIZON])
    assert statistic["all_done"] is True
    assert statistic["num_done"] == 2
    assert statistic["cost"] == arrivals
    assert all(has_arrived(agent) for agent in env.agents)


def test_a_timed_out_episode_is_not_reported_as_complete():
    """Regression: RailEnv marks every agent done when time runs out.

    ``RailEnv.step`` sets ``dones[i]`` for all agents once the timestep limit
    is reached, arrived or not. Reading completion from there reported a run in
    which nobody arrived as one in which everybody did, and sent the scoring
    down its "this agent arrived" branch for agents still stuck on the grid.
    Completion is now read from the agents themselves.
    """
    env = _load_env()
    stalling = [[agent.initial_position] * HORIZON for agent in env.agents]

    statistic, ran = episode_statistic(stalling, [HORIZON, HORIZON])

    assert statistic["num_done"] == 0
    assert statistic["all_done"] is False
    assert not any(has_arrived(agent) for agent in ran.agents)
    # The environment says otherwise, which is the whole trap.
    assert ran.dones["__all__"] is True
    assert all(ran.dones[handle] for handle in range(len(ran.agents)))


# replanning


def test_replan_is_called_when_a_move_is_blocked(tmp_path):
    """A failed move is enough to trigger replan(); no breakdown is needed.

    The two shortest paths on this level try to swap cells in row 0. The
    environment refuses the swap, both agents fall behind their plan, and that
    is exactly the situation replan() exists for.
    """
    paths = shortest_paths()
    plan = [paths[0], paths[1]]
    calls = []

    def replan(agents, rail, time_step, path_all, max_ep_steps, broken, failed):
        calls.append(
            {
                "time_step": time_step,
                "broken": list(broken),
                "failed": list(failed),
                "shares_lists_with_the_plan": any(
                    given is planned for given, planned in zip(path_all, plan)
                ),
            }
        )
        return path_all

    run(
        lambda agents, rail, m: plan,
        ddl=deadline_file(tmp_path, [HORIZON, HORIZON]),
        replan=replan,
    )

    assert calls, "replan() was never called"
    first = calls[0]
    assert first["time_step"] > 0, "nothing can have failed before the first move"
    assert first["broken"] == [], "this level records no malfunctions"
    assert set(first["failed"]) & {0, 1}
    # The plan is copied on the way out, so a careless planner cannot reach
    # back into the harness through the lists it is handed.
    assert not first["shares_lists_with_the_plan"]


def test_replan_is_called_when_an_agent_breaks_down(tmp_path):
    """The other trigger: an agent that has just malfunctioned.

    Only agents that broke down on *this* timestep are reported, not ones that
    were already immobilised, so every handle passed to replan() must belong to
    an agent with time left on its breakdown.
    """
    breakdowns = []

    def replan(agents, rail, time_step, path_all, max_ep_steps, broken, failed):
        if broken:
            breakdowns.append(
                [agents[handle].malfunction_data["malfunction"] for handle in broken]
            )
        return path_all

    evaluate_cases(
        lambda agents, rail, m: [[agent.initial_position] * m for agent in agents],
        [malfunctioning_test_case(tmp_path)],
        [deadline_file(tmp_path, [HORIZON, HORIZON])],
        max_steps=25,
        replan=replan,
    )

    assert breakdowns, "no agent ever broke down"
    for remaining in breakdowns:
        assert all(steps > 0 for steps in remaining), remaining


# copying paths across the boundary to the planner


def test_fast_copy_paths_isolates_the_caller_from_the_planner():
    """What the planner does to the paths it is given cannot come back."""
    original = [[(0, 1), (0, 2)], [(3, 4)]]
    copied = fast_copy_paths(original)

    assert copied == original
    assert copied is not original
    assert all(new is not old for new, old in zip(copied, original))

    copied[0].append((9, 9))
    copied[1].clear()
    assert original == [[(0, 1), (0, 2)], [(3, 4)]]


def test_fast_copy_paths_shares_the_location_tuples():
    """The optimisation this function exists for.

    Locations are immutable, so they are shared rather than rebuilt.
    copy.deepcopy reconstructed every tuple of every path on every replan call,
    which made it the largest single cost of an assessment run.
    """
    original = [[(0, 1), (0, 2)]]
    copied = fast_copy_paths(original)
    assert copied[0][0] is original[0][0]


def test_fast_copy_paths_accepts_numpy_coordinates():
    """Paths built from grid indices carry numpy ints, and are still shareable."""
    original = [[(np.int64(0), np.int64(1))]]
    copied = fast_copy_paths(original)
    assert copied[0] is not original[0]
    assert copied[0][0] is original[0][0]


def test_fast_copy_paths_deep_copies_anything_else():
    """Off format input is deep copied, never shared.

    A path whose locations are mutable must not be shared, or the planner could
    reach back into the harness through them.
    """
    original = [[[0, 1], [0, 2]]]
    copied = fast_copy_paths(original)

    assert copied == original
    assert copied[0][0] is not original[0][0]
    copied[0][0].append(99)
    assert original[0][0] == [0, 1]


def test_fast_copy_paths_agrees_with_deepcopy():
    for value in ([[(0, 1)], []], [], [[]], [[(0, 1.5)]], [{"odd": 1}], "not a list"):
        assert fast_copy_paths(value) == copy.deepcopy(value), value


# what gets printed


def test_the_summary_row_totals_every_test_case(tmp_path):
    """The last row sums the others, and its P Score is not their mean.

    P is a cost per agent, so the summary divides the total Final SIC by the
    total agent count. A test case with more agents in it therefore pulls
    harder than one with fewer, which averaging the per-case scores would lose.
    """
    ddl = deadline_file(tmp_path, [10, 40])
    rows, _ = evaluate_cases(no_paths, [TEST_CASE, TEST_CASE], [ddl, ddl])
    per_case, summary = rows[:-1], rows[-1]

    assert len(per_case) == 2
    assert summary["Test case"] == "Summary"
    assert len(summary) == len(per_case[0])

    for column in (
        "Total agents",
        "Agents done",
        "DDLs met",
        "SIC",
        "Makespan",
        "Penalty",
        "Final SIC",
    ):
        total = sum(int(row[column]) for row in per_case)
        assert summary[column] == "{} (sum)".format(total), column

    assert summary["Plan Time"].endswith(" (sum)")

    total_agents = sum(int(row["Total agents"]) for row in per_case)
    total_final = sum(int(row["Final SIC"]) for row in per_case)
    assert summary["P Score"] == "{} (final)".format(int(total_final / total_agents))


def test_no_f_score_is_reported_anywhere(tmp_path):
    """The f score and its baseline were removed; only P is reported now.

    Callers compute their own ratio from the P scores, so the harness must not
    glue a parenthesised value onto the P Score column the way it used to.
    """
    assert "f" not in RunStatistics.__annotations__
    assert "baseline_pscore" not in inspect.signature(evaluator).parameters

    row, output = run(no_paths, ddl=deadline_file(tmp_path, [10, 10]))
    int(row["P Score"])  # a bare integer, not "94(0.8)"
    assert "(" not in row["P Score"]
    assert "f score" not in output.lower()


def test_the_setup_banner_comes_before_the_table_and_explains_the_score(tmp_path):
    row, output = run(no_paths, ddl=deadline_file(tmp_path, [10, 10]))
    banner, _, table = output.partition("Test case ")

    assert "Flatland evaluation" in banner
    assert "Question type" in banner
    assert "Penalty scale" in banner
    assert "Failure charge" in banner
    # The rules a reader needs to interpret the table are stated above it.
    assert "Final SIC" in banner and "P Score" in banner
    assert "level_0/test_0" in banner or "examples/test_0" in banner
    assert row["P Score"] in table


def test_the_banner_leaves_out_what_does_not_apply():
    """Question types 1 and 2 have no deadlines, malfunctions or penalties."""
    banner = "\n".join(
        setup_lines(
            question=build_question(2, get_path=lambda *a: []),
            test_cases=["a/level_0/test_0.pkl"],
            penalty_scale=1.0,
            max_steps=None,
            failure_cost=None,
            visualiser=None,
            debug=False,
            csv_path=None,
        )
    )
    assert "Deadline" not in banner
    assert "Penalty scale" not in banner
    assert "Malfunction" not in banner


def test_an_unknown_question_type_is_rejected_before_anything_is_loaded():
    with pytest.raises(ValueError, match="No such question type: 4"):
        build_question(4, get_path=lambda *a: [])


def test_printed_numbers_are_rounded_to_four_decimals():
    """Runtimes are sums of measured intervals and arrive carrying float error.

    Nothing reading the table off stdout should ever have to see
    ``2.0000000000000004``.
    """
    assert fmt(0.1 + 0.2) == "0.3"
    assert fmt(2.0000000000000004) == "2"
    assert fmt(1.23456789) == "1.2346"
    assert fmt(1.00005) == "1.0001"
    assert fmt(3) == "3"
    assert fmt(np.int64(3)) == "3"
    assert fmt(np.float64(0.1) + np.float64(0.2)) == "0.3"
    assert fmt("Summary") == "Summary"
    assert fmt(None) == "None"
