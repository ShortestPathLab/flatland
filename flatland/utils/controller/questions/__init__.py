"""The three question types the harness can evaluate.

Each one is a :class:`Question` subclass holding everything that differs
between them: the signature the planner is called with, and whether the plan is
revised while the episode runs. The episode loop itself is shared.
"""

from typing import Any, Callable, List, Optional

from .base import Question
from .question_1 import Question1
from .question_2 import Question2
from .question_3 import Question3

__all__ = ["QUESTIONS", "Question", "Question1", "Question2", "Question3", "build_question"]

#: Question number to handler, as used by ``evaluator(question_type=...)``.
QUESTIONS = {
    question.number: question for question in (Question1, Question2, Question3)
}


def build_question(
    question_type: int,
    get_path: Callable[..., Any],
    replan: Optional[Callable[..., Any]] = None,
    ddl: Optional[List[str]] = None,
    ddl_scale: float = 0.2,
    mute: bool = False,
    debug: bool = False,
) -> Question:
    """The handler for ``question_type``.

    Raises ``ValueError`` for an unknown question type, before any test case is
    loaded, rather than failing partway through the first episode.
    """
    try:
        handler = QUESTIONS[question_type]
    except KeyError:
        raise ValueError(
            "No such question type: {}. Expected one of {}.".format(
                question_type, ", ".join(str(number) for number in sorted(QUESTIONS))
            )
        ) from None
    return handler(
        get_path=get_path,
        replan=replan,
        ddl=ddl,
        ddl_scale=ddl_scale,
        mute=mute,
        debug=debug,
    )
