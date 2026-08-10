"""
Week 1 tutorial exercise.
"""

import glob
import os

#########################
# Your Task
#########################

# Run this script and it will print the start and goal location of each train.
# Then replace the lists below with lists of location tuples, so that each train
# can follow its path to reach its goal.
# For example: [(2, 3), (2, 4), (3, 4)]
train_1 = [(0, 1)]
train_2 = [(1, 5)]

# Set debug to True to find out what is wrong with your path.
debug = False


#########################
# Do not modify anything below this line. You can read it to see how we run the
# flatland environment.
#########################
print("A location (x, y) is the cell in row x and column y.")
print("Train 1: Start  (0, 1)  Goal  (6, 7)")
print("Train 2: Start  (1, 5)  Goal  (6, 1)")


def get_path(agents, rail, max_ep_steps):
    return [train_1, train_2]


# Import the modules this script needs.
try:
    from flatland.utils.controller import evaluator
except Exception as e:
    print("Cannot load the flatland modules. Make sure flatland is installed correctly.")
    print(e)
    exit(1)

script_path = os.path.dirname(os.path.abspath(__file__))
test_cases = glob.glob(os.path.join(script_path, "test_0.pkl"))
evaluator(get_path, test_cases, debug, True, 3)
