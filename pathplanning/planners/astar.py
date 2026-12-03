"""
astar.py -- A* search on a grid laid over the robot's 6-D joint space.

THE IDEA (think "graph paper", but 6-dimensional)
-------------------------------------------------
A* is usually taught on a 2-D map of squares. Here the "map" is joint space:
each grid point is a set of 6 joint angles. The grid spacing is the STEP SIZE
(setting `step_size`, default 0.2 rad = about 11 degrees) and the grid is centered
on the start pose.

A grid point is stored as 6 whole numbers ("grid coordinates"), e.g. (0, 0, 1, 0, -2, 0)
= "the start pose, plus 1 step on joint 3, minus 2 steps on joint 5".

NEIGHBORS: from a grid point you may move one step forward or back along ONE joint,
so every point has 2 x 6 = 12 neighbors.

A* keeps a priority queue (the "open list") of grid points waiting to be explored
and always takes the one with the smallest
        f = g + h
    g = cost of the best path found so far from the start to this point
    h = "heuristic" = a guess of the remaining cost to the goal. Two choices (setting
        `heuristic`): "manhattan" (default, sum of joint differences) or "euclidean"
        (straight-line distance). A guess that never overestimates makes A* return the
        shortest path that exists ON THE GRID. See heuristic() below for the trade-off.

WHY A* STRUGGLES HERE (the point of including it): the number of grid points is
(range / step)^6. With a 0.2 rad step and +/-pi limits that is about 31^6 ~ 900
million points -- the "curse of dimensionality". Halving the step size makes the
grid 2^6 = 64 times bigger. A* failing or timing out in the harder scenes is an
expected, useful result.

COMPLEXITY (N = number of grid points A* ends up touching, b = 12 neighbors)
    time  : O(b * N * log N)   each expansion tries b neighbors; the queue costs log N
    space : O(N)               every touched point is stored (g-cost + parent)
"""

import heapq          # Python's built-in priority queue: heappop always returns the smallest item
import itertools      # for a simple counter
import numpy as np

from .base import Planner


class AStar(Planner):
    NAME = "astar"
    LABEL = "A*"
    DESCRIPTION = "Grid search in joint space (resolution-complete, optimal on the grid)"
    USES_RANDOMNESS = False   # deterministic: same result every run
    SETTINGS = {
        "step_size": (0.2, "grid spacing in radians (smaller = finer grid, much slower)"),
        "heuristic": ("manhattan", "manhattan = sum of joint differences (matches the grid moves, fast); euclidean = straight-line distance (textbook, slower)"),
        "heuristic_weight": (1.0, "1.0 = normal A*; >1 = 'weighted A*' (faster, longer paths)"),
    }

    def search(self, start, goal):
        world = self.world
        step = self.settings["step_size"]
        weight = self.settings["heuristic_weight"]
        dof = world.dof

        # The 12 moves: +1 or -1 step on one joint. np.eye(6) is the 6x6 identity matrix,
        # so row j is all zeros except a 1 at position j.
        moves = []
        for j in range(dof):
            for direction in (+1, -1):
                moves.append(tuple(np.eye(dof, dtype=int)[j] * direction))

        def to_pose(cell):
            """Grid coordinates -> joint angles."""
            return start + np.array(cell) * step

        use_manhattan = self.settings["heuristic"].lower().startswith("man")

        def heuristic(cell):
            """Estimated cost from `cell` to the goal (times the weight).
            euclidean: straight-line distance. Never overestimates -> optimal on the grid,
                       but it is a weak guess for a grid where you move one joint at a
                       time, so A* explores many extra cells.
            manhattan: sum of the absolute joint differences = exactly what one-joint-at-
                       a-time moves must cover, so it is a much better guess and A*
                       explores far fewer cells. (It can overestimate the very last
                       straight hop to the goal by a little, so optimality is "almost".)"""
            diff = to_pose(cell) - goal
            if use_manhattan:
                return weight * float(np.sum(np.abs(diff)))
            return weight * float(np.linalg.norm(diff))

        start_cell = (0,) * dof                # (0, 0, 0, 0, 0, 0). Tuples can be dictionary keys.
        g = {start_cell: 0.0}                  # g[cell]      = best known cost to reach cell
        parent = {start_cell: None}            # parent[cell] = the cell we came from
        closed = set()                         # cells already fully explored
        log_index = {}                         # cell -> node number in the SearchLog (GUI only)
        if self.log is not None:
            log_index[start_cell] = self.log.add_node(start, -1)

        # Open list entries are (f, tiebreak, cell). heapq compares tuples item by item;
        # the tiebreak counter means equal f values are taken in insertion order.
        counter = itertools.count()
        open_list = [(heuristic(start_cell), next(counter), start_cell)]

        while open_list:
            if self.out_of_time():
                return None

            _f, _tie, cell = heapq.heappop(open_list)   # the most promising cell
            if cell in closed:              # a cell can be queued twice; skip the old copy
                continue
            closed.add(cell)
            self.iterations += 1
            self.nodes_stored = len(g)
            self.report_progress()
            pose = to_pose(cell)

            # GOAL TEST: the goal is usually not exactly on the grid, so we accept a cell
            # that is within one step of the goal on every joint AND can move straight to it.
            if np.max(np.abs(pose - goal)) <= step and world.is_motion_free(pose, goal):
                path = [goal]
                while cell is not None:      # follow the parents back to the start
                    path.append(to_pose(cell))
                    cell = parent[cell]
                path = path[::-1]            # reverse: start -> goal
                self.report_solution(path)
                return path

            # EXPAND: try the 12 neighbors.
            for move in moves:
                neighbor = tuple(c + m for c, m in zip(cell, move))
                if neighbor in closed:
                    continue
                new_g = g[cell] + step
                # Only pay for the (expensive) collision check if this route is better
                # than anything we already know. ("lazy" collision checking)
                # g.get(x, inf) = g[x] if we have seen x, otherwise infinity.
                if new_g < g.get(neighbor, np.inf):
                    neighbor_pose = to_pose(neighbor)
                    if world.is_motion_free(pose, neighbor_pose):
                        g[neighbor] = new_g
                        parent[neighbor] = cell
                        heapq.heappush(open_list, (new_g + heuristic(neighbor), next(counter), neighbor))
                        if self.log is not None:            # diary for the GUI replay
                            if neighbor in log_index:       # seen before, found a cheaper way in
                                self.log.rewire(log_index[neighbor], log_index[cell])
                            else:
                                log_index[neighbor] = self.log.add_node(neighbor_pose, log_index[cell])
                    elif self.log is not None:
                        self.log.reject(neighbor_pose)

        # The open list ran empty: no path exists on this grid.
        self.stop_reason = "grid exhausted (no path at this step size)"
        return None
