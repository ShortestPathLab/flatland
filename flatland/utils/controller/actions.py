"""Turning a planned path into the actions the rail environment expects.

A path is a list of grid locations, one per timestep. The environment does not
take locations, it takes moves relative to where an agent is facing, so every
timestep the harness diffs the agent's current cell against the cell its path
asks for next and works backwards to the action that gets it there.
"""

from enum import IntEnum
from typing import Tuple

from flatland.envs.rail_env import RailEnv

from .printing import eprint, wprint

__all__ = [
    "Directions",
    "Train_Actions",
    "check_conflict",
    "get_action",
    "path_controller",
]


class Train_Actions(IntEnum):
    NOTHING = 0
    LEFT = 1
    FORWARD = 2
    RIGHT = 3
    STOP = 4


class Directions(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


def path_controller(time_step, local_env: RailEnv, path_all: list, debug=False):
    """Actions for every agent at ``time_step``.

    Returns ``(action_dict, out_of_path, inconsistent)``. ``out_of_path`` is
    True only when *every* agent has run off the end of its path, which means
    there is nothing left to simulate and the episode can stop early.
    ``inconsistent`` flags a path that asks an agent to teleport.
    """
    action_dict = {}
    out_of_path = True
    inconsistent = False
    for agent_id in range(0, len(local_env.agents)):
        if time_step == 0:
            if len(path_all[agent_id]) > 0:
                action_dict[agent_id] = Train_Actions.FORWARD
            else:
                action_dict[agent_id] = Train_Actions.NOTHING
            out_of_path = False
        elif (
            time_step >= len(path_all[agent_id])
            or local_env.agents[agent_id].status == 3
        ):
            action_dict[agent_id] = Train_Actions.NOTHING
        else:
            action_dict[agent_id] = get_action(
                agent_id, path_all[agent_id][time_step], local_env
            )
            if action_dict[agent_id] == -1:
                action_dict[agent_id] = Train_Actions.STOP
                if debug:
                    eprint(
                        "Timestep {}: agent {} is at {} but its path says {} next, which is not reachable in one move. "
                        "Consecutive path locations must be adjacent grid cells, so this path is inconsistent; issuing STOP instead.".format(
                            time_step,
                            agent_id,
                            local_env.agents[agent_id].position,
                            path_all[agent_id][time_step],
                        )
                    )
                inconsistent = True

            out_of_path = False
    return action_dict, out_of_path, inconsistent


def get_action(agent_id: int, next_loc: Tuple[int, int], env: RailEnv) -> int:
    """The action that moves ``agent_id`` from where it is to ``next_loc``.

    Returns -1 if ``next_loc`` is not an adjacent cell, i.e. the path is
    inconsistent.
    """
    current_loc = env.agents[agent_id].position
    current_direction = env.agents[agent_id].direction
    if current_loc == next_loc:
        return Train_Actions.STOP

    assert (
        current_loc is not None
    ), "Agent {} is not on the grid, it has no position to move from.".format(agent_id)

    move_direction = 0
    if next_loc[0] - current_loc[0] == 1:
        move_direction = Directions.SOUTH
    elif next_loc[0] - current_loc[0] == -1:
        move_direction = Directions.NORTH
    elif next_loc[1] - current_loc[1] == -1:
        move_direction = Directions.WEST
    elif next_loc[1] - current_loc[1] == 1:
        move_direction = Directions.EAST
    else:
        move_direction = -1

    if move_direction == -1:
        return -1

    if move_direction == current_direction:
        return Train_Actions.FORWARD
    elif (
        move_direction - current_direction == 1
        or move_direction - current_direction == -3
    ):
        return Train_Actions.RIGHT
    elif (
        move_direction - current_direction == -1
        or move_direction - current_direction == 3
    ):
        return Train_Actions.LEFT
    elif (
        move_direction - current_direction == 2
        or move_direction - current_direction == -2
    ):
        return Train_Actions.FORWARD

    return -1


def check_conflict(time_step, path_all, local_env: RailEnv, debug=False):
    """Find agents that are not where their path said they would be.

    A move can fail because another agent got to the cell first or because the
    agent is malfunctioning. Either way the plan no longer matches reality, so
    question type 3 calls ``replan()``.
    """
    conflict = False
    failed_agents = []
    for agent_id in range(0, len(local_env.agents)):
        if (
            local_env.agents[agent_id].position is not None
            and len(path_all[agent_id]) > time_step
            and local_env.agents[agent_id].position != path_all[agent_id][time_step]
        ):
            conflict_id = -1
            failed_agents.append(agent_id)
            for i in range(0, len(local_env.agents)):
                if (
                    i != agent_id
                    and path_all[agent_id][time_step] == local_env.agents[i].position
                ):
                    conflict_id = i

            if debug:
                if conflict_id == -1:
                    wprint(
                        "Timestep {}: agent {} should be at {} but is at {}; its move failed (blocked or malfunctioning). replan() will be called.".format(
                            time_step,
                            agent_id,
                            path_all[agent_id][time_step],
                            local_env.agents[agent_id].position,
                        )
                    )
                else:
                    wprint(
                        "Timestep {}: agent {} cannot enter {}: agent {} is occupying that cell. replan() will be called.".format(
                            time_step,
                            agent_id,
                            path_all[agent_id][time_step],
                            conflict_id,
                        )
                    )
            conflict = True
    return conflict, failed_agents
