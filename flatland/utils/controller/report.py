"""Everything the harness writes to stdout: the setup banner and the results table.

Column order is defined once, in :data:`COLUMNS`, and both the printed table and
the CSV are built from it. Every number goes through :func:`fmt` on the way out.
"""

import os
from typing import List, Optional, Sequence

import numpy as np

from .options import VisualiserOptions
from .scoring import RunStatistics

__all__ = [
    "COLUMNS",
    "csv_row",
    "fmt",
    "result_row",
    "setup_lines",
    "summary_row",
    "table_header",
    "table_row",
    "test_case_name",
]

#: Decimal places kept for any float that reaches stdout.
PLACES = 4

#: Table columns, in order, with the width each is printed at.
COLUMNS = (
    ("Test case", 18),
    ("Total agents", 12),
    ("Agents done", 12),
    ("DDLs met", 12),
    ("Plan Time", 12),
    ("SIC", 12),
    ("Makespan", 12),
    ("Penalty", 12),
    ("Final SIC", 12),
    ("P Score", 12),
)

_RULE = "=" * 78


def fmt(value, places: int = PLACES) -> str:
    """Render one table cell.

    Floats are rounded to ``places`` decimals and stripped of trailing zeros.
    Runtimes in particular are sums of independently measured intervals, so
    they arrive carrying binary representation error (2.0000000000000004
    rather than 2.0), and anything reading this table off stdout should never
    have to see that. Anything that is not a number passes through as ``str``.
    """
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    rounded = round(float(value), places)
    if rounded == int(rounded):
        return str(int(rounded))
    return "{:.{}f}".format(rounded, places).rstrip("0").rstrip(".")


def test_case_name(test_case: str) -> str:
    """Short display name for a test case path: ``<parent dir>/<file stem>``."""
    return (
        os.path.basename(os.path.dirname(test_case))
        + "/"
        + os.path.basename(test_case).replace(".pkl", "")
    )


def table_header() -> str:
    return " | ".join("{:{}}".format(name, width) for name, width in COLUMNS)


def table_row(cells: Sequence[str]) -> str:
    return " | ".join(
        "{:{}}".format(cell, width) for cell, (_, width) in zip(cells, COLUMNS)
    )


def csv_row(cells: Sequence[str]) -> str:
    return ",".join(cells) + "\n"


def result_row(stat: RunStatistics, runtime: float) -> List[str]:
    """The cells for one finished test case, in :data:`COLUMNS` order."""
    return [
        stat["test_case"],
        fmt(stat["No. of agents"]),
        fmt(stat["num_done"]),
        fmt(stat["deadlines_met"]),
        fmt(runtime),
        fmt(stat["sum_of_cost"]),
        fmt(stat["time_step"]),
        fmt(sum(stat["penalty"])),
        fmt(stat["sic_final"]),
        fmt(stat["p"]),
    ]


def summary_row(statistics: Sequence[RunStatistics], runtime: float) -> List[str]:
    """The closing row: totals across every test case, and the overall P Score.

    ``P Score`` here is the total ``Final SIC`` over the total agent count,
    not the mean of the per-test P Scores. A test case with more agents in it
    therefore pulls harder, which is what you want from a cost per agent.
    """
    total_agents = sum(s["No. of agents"] for s in statistics)
    total_sic_final = sum(s["sic_final"] for s in statistics)
    return [
        "Summary",
        fmt(total_agents) + " (sum)",
        fmt(sum(s["num_done"] for s in statistics)) + " (sum)",
        fmt(sum(s["deadlines_met"] for s in statistics)) + " (sum)",
        fmt(runtime) + " (sum)",
        fmt(sum(s["sum_of_cost"] for s in statistics)) + " (sum)",
        fmt(sum(s["time_step"] for s in statistics)) + " (sum)",
        fmt(sum(sum(s["penalty"]) for s in statistics)) + " (sum)",
        fmt(total_sic_final) + " (sum)",
        (fmt(int(total_sic_final / total_agents)) if total_agents else "-") + " (final)",
    ]


def _describe_episode_limit(max_steps) -> str:
    """One line for the banner: where each episode's timestep limit comes from.

    A callable derives the limit from each level, so there is no single number
    to print here. The resolved value for a given test case appears in the
    debug trace.
    """
    if callable(max_steps):
        return "computed per test case by {}()".format(
            getattr(max_steps, "__name__", "a supplied rule")
        )
    if max_steps is not None:
        return "{} timesteps (overridden)".format(fmt(max_steps))
    return "each test case's own limit"


def setup_lines(
    question,
    test_cases: Sequence[str],
    penalty_scale: float,
    max_steps: Optional[int],
    failure_cost: Optional[int],
    visualiser: Optional[VisualiserOptions],
    debug: bool,
    csv_path: Optional[str],
) -> List[str]:
    """The banner printed above the results table.

    States the configuration a run was launched with and how its numbers are
    derived, so that a table captured on its own is still readable months
    later. Deadlines and penalties exist only in question type 3, so for the
    other two those lines are left out rather than shown as "not applicable".
    """
    late = question.uses_deadlines

    config = [
        ("Question type", "{}, {}".format(question.number, question.blurb)),
        ("Test cases", fmt(len(test_cases))),
        ("Episode limit", _describe_episode_limit(max_steps)),
        (
            "Failure charge",
            "{} per agent that never arrives".format(fmt(failure_cost))
            if failure_cost is not None
            else "the episode limit, per agent that never arrives",
        ),
    ]
    if late:
        config.append(("Deadlines", question.describe_deadlines()))
        config.append(("Penalty scale", fmt(penalty_scale)))
    if question.uses_malfunctions:
        config.append(("Malfunctions", "as recorded in each test case"))
    config.append(
        ("Renderer", visualiser.describe() if visualiser is not None else "off")
    )
    config.append(("Debug output", "on (stderr)" if debug else "off"))
    config.append(("CSV output", csv_path if csv_path else "off"))

    lines = [_RULE, "Flatland evaluation", _RULE]
    width = max(len(label) for label, _ in config)
    lines += ["{:{}} : {}".format(label, width, value) for label, value in config]

    lines += ["", "Scoring (every number below is a cost, so lower is better)"]
    scoring = [("cost[i]", "+1 for each timestep agent i has not reached its target")]
    if late:
        scoring += [
            (
                "penalty[i]",
                "+1 for each of those timesteps from agent i's deadline on,",
            ),
            ("", "so a late timestep costs 2, once in each counter"),
            ("", "arriving at T with deadline D therefore owes max(0, T - D)"),
        ]
    scoring += [
        ("unfinished", "an agent that never arrives is scored as if it arrived"),
        ("", "at the failure charge above, in both counters alike"),
        ("SIC", "sum of cost over all agents"),
        (
            "Final SIC",
            "SIC + {} x sum of penalty".format(fmt(penalty_scale))
            if late
            else "SIC, as there are no deadlines to miss in this question",
        ),
        ("P Score", "Final SIC / number of agents, rounded down"),
    ]
    label_width = max(len(label) for label, _ in scoring)
    lines += ["  {:{}}  {}".format(label, label_width, text) for label, text in scoring]

    lines += ["", "Test cases"]
    index_width = len(str(len(test_cases)))
    lines += [
        "  {:>{}}. {}".format(i, index_width, test_case_name(case))
        for i, case in enumerate(test_cases, start=1)
    ]
    lines.append(_RULE)
    return lines
