"""The evaluation harness: run a planner against test cases and score it.

This was a single module until it grew past the point where anyone could find
anything in it. Every name it used to export is re-exported here, so
``from flatland.utils.controller import evaluator`` still works.

Where things live:

``scoring``      what the numbers mean and how they are computed. Start here.
``evaluate``     :func:`evaluator`, the loop over test cases and the reporting.
``episode``      running one episode: step, tally, stop.
``questions``    one handler per question type, holding everything that differs
                 between them.
``environment``  loading a test case into a rail environment.
``report``       the setup banner and the results table written to stdout.
``actions``      turning a planned path into environment actions.
``paths``        copying paths across the boundary to the planner.
``printing``     stderr helpers, and muting the planner's own output.
``rendering``    the live view of a running episode.
``options``      :class:`VisualiserOptions`.
``remote``       the command line entry point used for graded runs.
"""

from .actions import (
    Directions,
    Train_Actions,
    check_conflict,
    get_action,
    path_controller,
)
from .environment import load_test_case
from .episode import run_episode
from .evaluate import evaluator
from .options import VisualiserOptions
from .paths import fast_copy_paths
from .printing import (
    HiddenPrints,
    debug_pause,
    dprint,
    dprint_path,
    eprint,
    mute_print,
    unmute_print,
    wprint,
)
from .questions import (
    QUESTIONS,
    Question,
    Question1,
    Question2,
    Question3,
    build_question,
)
from .remote import parser, remote_evaluator
from .rendering import Renderer
from .report import COLUMNS, fmt, setup_lines, table_header, table_row, test_case_name
from .scoring import (
    RunStatistics,
    accrues_penalty,
    deadline_penalty,
    final_sic,
    has_arrived,
    new_statistics,
    p_score,
    score_episode,
    tally_timestep,
)

__all__ = [
    "COLUMNS",
    "Directions",
    "HiddenPrints",
    "QUESTIONS",
    "Question",
    "Question1",
    "Question2",
    "Question3",
    "Renderer",
    "RunStatistics",
    "Train_Actions",
    "VisualiserOptions",
    "accrues_penalty",
    "build_question",
    "check_conflict",
    "deadline_penalty",
    "debug_pause",
    "dprint",
    "dprint_path",
    "eprint",
    "evaluator",
    "fast_copy_paths",
    "final_sic",
    "fmt",
    "get_action",
    "has_arrived",
    "load_test_case",
    "mute_print",
    "new_statistics",
    "p_score",
    "parser",
    "path_controller",
    "remote_evaluator",
    "run_episode",
    "score_episode",
    "setup_lines",
    "table_header",
    "table_row",
    "tally_timestep",
    "test_case_name",
    "unmute_print",
    "wprint",
]
