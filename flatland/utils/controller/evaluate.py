"""The top level of the harness: run a planner over a set of test cases.

One test case at a time: load it, let the question type plan it, run the
episode, score it, print a row. The parts that do the work live next door.
"""

import json
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Union

from .environment import load_test_case
from .episode import run_episode
from .options import VisualiserOptions
from .printing import dprint
from .questions import build_question
from .rendering import Renderer
from .report import (
    csv_row,
    fmt,
    result_row,
    setup_lines,
    summary_row,
    table_header,
    table_row,
    test_case_name,
)
from .scoring import RunStatistics, new_statistics, score_episode

__all__ = ["evaluator"]


def evaluator(
    get_path,
    test_cases: list,
    debug: bool = False,
    visualizer: Union[bool, VisualiserOptions] = False,
    question_type: int = 1,
    ddl: Optional[List[str]] = None,
    ddl_scale: float = 0.2,
    save_pscore: Optional[str] = None,
    penalty_scale: float = 1.0,
    mute: bool = False,
    write: Optional[str] = None,
    replan: Optional[Callable[..., Any]] = None,
    max_steps: Optional[int] = None,
    failure_cost: Optional[int] = None,
):
    """Run ``get_path`` against each test case and print a statistics table.

    A banner describing the configuration and the scoring rules is printed
    first, then one table row per test case, then a summary row. All of that
    goes to stdout and is meant to be parsed; warnings and debug traces go to
    stderr so that they cannot land in the middle of it.

    See :mod:`flatland.utils.controller.scoring` for what the numbers mean.

    get_path / replan
        The planner under evaluation. What ``get_path`` is called with depends
        on ``question_type`` (1, 2 or 3); ``replan`` is used only by question
        type 3, which calls it whenever an agent breaks down or a move fails.
    debug
        Print a step by step account of the run: what was planned, which agents
        malfunctioned or were blocked, and why each episode ended. Pauses for
        Enter after problems when run from a terminal.
    visualizer
        ``False`` (default): run headless. ``True``: watch the run with the
        default :class:`VisualiserOptions`. A :class:`VisualiserOptions`
        instance: watch the run with custom settings, such as play speed or
        browser rather than native window.
    ddl / ddl_scale
        Question type 3 only. ``ddl`` is a list of deadline files, one per test
        case; without it, deadlines are generated at ``ddl_scale`` and saved
        beside each test case.
    save_pscore
        Write every P Score to this path as JSON, keyed by test case path, plus
        a ``"summary"`` key holding the overall score. Use it to capture a
        reference run to compare later runs against.
    penalty_scale
        Weight on the deadline penalty in the final score:
        ``sic_final = sum_of_cost + penalty_scale * sum(penalty)``. Question
        type 3 only. Every timestep an agent spends past its deadline without
        having arrived already costs 1 in ``sum_of_cost``, so the default of
        1.0 makes a late timestep cost double. Raise it to punish lateness
        harder relative to plain travel time.
    max_steps
        Cap the timesteps per episode. Default: each test case's own limit.
        How long a run is willing to simulate, and nothing more: what an agent
        that never arrives costs is ``failure_cost``. Unfinished agents are
        charged at ``failure_cost``, which defaults to this, so changing the
        cap alone still changes scores.
    failure_cost
        What one agent that never reaches its target costs, in both cost and
        penalty. Default: the episode limit, which is the smallest value that
        keeps failing at least as bad as the slowest possible arrival. Raise it
        to make failing strictly worse than arriving slowly, rather than merely
        as bad. Doing it here rather than by raising the episode limit means no
        episode gets longer and no test case has to be regenerated.
    """
    question = build_question(
        question_type,
        get_path=get_path,
        replan=replan,
        ddl=ddl,
        ddl_scale=ddl_scale,
        mute=mute,
        debug=debug,
    )
    if isinstance(visualizer, VisualiserOptions):
        vis_options: Optional[VisualiserOptions] = visualizer
    elif visualizer:
        vis_options = VisualiserOptions()
    else:
        vis_options = None
    renderer = Renderer(vis_options)

    for line in setup_lines(
        question=question,
        test_cases=test_cases,
        penalty_scale=penalty_scale,
        max_steps=max_steps,
        failure_cost=failure_cost,
        visualiser=vis_options,
        debug=debug,
        csv_path=write,
    ):
        print(line)
    print(table_header(), flush=True)

    statistics: List[RunStatistics] = []
    runtimes: List[float] = []
    pscores: Dict[str, int] = {}
    out = open(write, "w+", 1) if write is not None else None

    for index, test_case in enumerate(test_cases):
        statistic, runtime = _run_test_case(
            test_case=test_case,
            index=index,
            total=len(test_cases),
            question=question,
            renderer=renderer,
            penalty_scale=penalty_scale,
            max_steps=max_steps,
            failure_cost=failure_cost,
            debug=debug,
        )
        statistics.append(statistic)
        runtimes.append(runtime)
        pscores[test_case] = statistic["p"]

        cells = result_row(statistic, runtime)
        print(table_row(cells), flush=True)
        if out is not None:
            out.write(csv_row(cells))

    cells = summary_row(statistics, sum(runtimes))
    print(table_row(cells), flush=True)
    if out is not None:
        out.write(csv_row(cells))
        out.close()

    if save_pscore:
        if statistics:
            pscores["summary"] = int(
                sum(s["sic_final"] for s in statistics)
                / sum(s["No. of agents"] for s in statistics)
            )
        with open(save_pscore, "w+") as handle:
            handle.write(json.dumps(pscores))

    _wait_for_the_viewer(mute)


def _run_test_case(
    test_case: str,
    index: int,
    total: int,
    question,
    renderer: Renderer,
    penalty_scale: float,
    max_steps: Optional[int],
    failure_cost: Optional[int],
    debug: bool,
):
    """Plan, run and score one test case. Returns its row and its runtime."""
    name = test_case_name(test_case)
    if debug:
        dprint("")
        dprint("=== Test {}/{}: {} ===".format(index + 1, total, name))
        dprint("Loading {}".format(test_case))

    env = load_test_case(test_case, question.uses_malfunctions, max_steps)
    if debug:
        dprint(
            "{} agent(s) on a {}x{} grid; episode ends at timestep {}.".format(
                env.get_num_agents(), env.width, env.height, env._max_episode_steps
            )
        )

    statistic = new_statistics(name, env.get_num_agents())
    question.prepare(env, test_case, index)
    renderer.attach(env)

    if debug:
        dprint("Planning initial paths with get_path() ...")
    started = time.time()
    path_all = question.plan(env)
    planning_seconds = time.time() - started
    if debug:
        dprint(
            "Planning finished in {}s. Running the episode ...".format(
                fmt(planning_seconds)
            )
        )

    run_episode(env, question, path_all, statistic, renderer, debug)
    score_episode(env, statistic, penalty_scale, failure_cost)
    return statistic, planning_seconds + question.revision_seconds


def _wait_for_the_viewer(mute: bool) -> None:
    """Hold the process open so a rendered view stays up until the user is done.

    Only meaningful with a human at a terminal: under CI, a pipe, or a
    redirected stdin there is nobody to press Enter. isatty() covers the usual
    non-interactive cases, but a stdin can also claim to be a terminal and
    still be at EOF (redirecting from /dev/null under MSYS does exactly that),
    so swallow the EOFError too rather than dying on the last line of a long
    run.
    """
    if mute or not sys.stdin.isatty():
        return
    try:
        input("Press enter to exit:")
    except EOFError:
        pass
