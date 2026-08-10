"""Console output helpers shared by the evaluation harness.

Everything a run reports about *itself* (warnings about blocked agents,
malfunction notices, debug traces) goes to stderr. Only the setup banner and
the results table go to stdout, because callers parse that table off stdout and
a stray warning in the middle of it would break them.
"""

import os
import sys

__all__ = [
    "HiddenPrints",
    "debug_pause",
    "dprint",
    "dprint_path",
    "eprint",
    "mute_print",
    "unmute_print",
    "wprint",
]


class HiddenPrints:
    """Context manager that swallows anything written to stdout inside it."""

    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


#: Stack of the stdout objects displaced by mute_print(), so unmute_print() can
#: put back whatever was in place at the time rather than a stdout captured when
#: this module was first imported. The difference matters when the harness is
#: run under contextlib.redirect_stdout (as the tests do, and as anything
#: capturing the results table in process would), where restoring an
#: import time stdout would silently escape the capture.
_stdout_stack = []


def mute_print():
    """Discard stdout until the matching unmute_print().

    Used around calls into the planner under evaluation: what it prints is its
    own business, and in a graded run it must not end up interleaved with the
    results table.
    """
    _stdout_stack.append(sys.stdout)
    sys.stdout = open(os.devnull, "w")


def unmute_print():
    sys.stdout.close()
    sys.stdout = _stdout_stack.pop() if _stdout_stack else sys.__stdout__


def eprint(*args, **kwargs):
    print("[ERROR] ", *args, file=sys.stderr, **kwargs)


def wprint(*args, **kwargs):
    print("[WARN] ", *args, file=sys.stderr, **kwargs)


def dprint(*args, **kwargs):
    print("[DEBUG] ", *args, file=sys.stderr, **kwargs)


def debug_pause(prompt="[DEBUG]  Press Enter to continue: "):
    """Pause so the user can read what was just printed, but never hang a
    non-interactive run (CI, piped stdin) on an input() nobody can answer."""
    if not sys.stdin.isatty():
        return
    try:
        input(prompt)
    except EOFError:
        pass


def dprint_path(agent_id, path):
    """Report the path a planner handed back for one agent."""
    if not path:
        wprint(
            "Agent {}: get_path() returned an empty path, so this agent will never depart.".format(
                agent_id
            )
        )
    else:
        dprint(
            "Agent {}: {} location(s), {} -> {}. Full path: {}".format(
                agent_id, len(path), path[0], path[-1], path
            )
        )
