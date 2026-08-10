"""Command-line entry point used when the harness runs as a grading job."""

import argparse
import glob

from .evaluate import evaluator

__all__ = ["parser", "remote_evaluator"]

parser = argparse.ArgumentParser(description="Args for remote evaluation")
parser.add_argument(
    "--remote-mode",
    default=False,
    action="store_true",
    help="If running in remote mode",
)
parser.add_argument("--tests", type=str, default=None, help="Path for test cases")
parser.add_argument("-q", type=int, default=1, help="Question type")
parser.add_argument("-o", type=str, default=None, help="Output file")


def remote_evaluator(get_path, args, replan=None):
    args = parser.parse_args(args[1:])
    path = args.tests
    q = args.q
    tests = glob.glob("{}/level_*/test_*.pkl".format(path))
    tests.sort()
    if q == 1:
        evaluator(get_path, tests, False, False, 1, mute=True, write=args.o)
    elif q == 2:
        evaluator(get_path, tests, False, False, 2, mute=True, write=args.o)
    elif q == 3:
        deadline_files = [test.replace(".pkl", ".ddl") for test in tests]
        evaluator(
            get_path,
            tests,
            False,
            False,
            3,
            deadline_files,
            mute=True,
            write=args.o,
            replan=replan,
        )
