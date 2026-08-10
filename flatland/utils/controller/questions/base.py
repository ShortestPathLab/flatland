"""What every question type has in common."""

from contextlib import contextmanager
from typing import Any, Callable, List, Optional

from flatland.envs.rail_env import RailEnv

from ..printing import mute_print, unmute_print

__all__ = ["Question"]


class Question:
    """One assignment question: how paths are planned, and how they are revised.

    Each question type hands the planner a different signature and expects
    something different back, and only question type 3 revises its plan once
    the episode is under way. Subclasses fill in :meth:`plan`, and question
    type 3 also fills in :meth:`revise`; everything else about running an
    episode is the same for all three and lives in
    :mod:`flatland.utils.controller.episode`.
    """

    #: The question number, as used by ``evaluator(question_type=...)``.
    number = 0
    #: One line for the setup banner.
    blurb = ""
    #: Whether agents are given deadlines, and therefore whether a penalty can
    #: ever be charged. Question type 3 only.
    uses_deadlines = False
    #: Whether agents can break down mid episode. Question type 3 only.
    uses_malfunctions = False

    def __init__(
        self,
        get_path: Callable[..., Any],
        replan: Optional[Callable[..., Any]] = None,
        ddl: Optional[List[str]] = None,
        ddl_scale: float = 0.2,
        mute: bool = False,
        debug: bool = False,
    ):
        self.get_path = get_path
        self.replan = replan
        self.ddl = ddl
        self.ddl_scale = ddl_scale
        self.mute = mute
        self.debug = debug
        #: Seconds spent inside the planner *after* the initial plan, i.e. in
        #: replan(). The evaluator adds this to the reported plan time.
        self.revision_seconds = 0.0

    def prepare(self, env: RailEnv, test_case: str, index: int) -> None:
        """Set up one test case before any planning happens.

        ``index`` is the position of this test case in the list the evaluator
        was given, which question type 3 uses to pick the matching deadline
        file.
        """
        self.revision_seconds = 0.0

    def plan(self, env: RailEnv) -> List[list]:
        """The initial path for every agent, one list of locations each."""
        raise NotImplementedError

    def revise(
        self,
        env: RailEnv,
        time_step: int,
        path_all: List[list],
        malfunctioning_before: List[bool],
    ) -> List[list]:
        """The paths to follow from here on, given what just happened.

        Called once per timestep, after the environment has stepped. The
        default keeps the plan as it is, which is right for any question in
        which nothing can go wrong.
        """
        return path_all

    def describe_deadlines(self) -> Optional[str]:
        """How deadlines were obtained, for the setup banner, or None."""
        return None

    @contextmanager
    def quiet(self):
        """Swallow whatever the planner prints, if the run asked for that.

        What a planner prints is its own business, and in a graded run it must
        not end up interleaved with the results table.
        """
        if self.mute:
            mute_print()
        try:
            yield
        finally:
            if self.mute:
                unmute_print()
