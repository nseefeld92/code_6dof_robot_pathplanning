"""
results.py -- what a planner hands back after planning.

Two small classes:

PlanResult  : the numbers we compare (time, path cost, collision checks, memory, ...)
              plus the path itself. Every planner returns one of these, so the
              benchmark and the GUI can treat all planners the same way.

SearchLog   : an optional, step-by-step diary of the search ("added node 5 with
              parent 2", "tried this pose but it collided", ...). The GUI replays this
              diary to animate the search. The benchmark turns it OFF, because writing
              the diary costs time and memory and would make the timing unfair.
"""

from dataclasses import dataclass, field
import numpy as np


def path_length(path):
    """Length of a path in joint space (radians): the sum of the straight-line
    distances between neighbouring waypoints. This is the "path cost" we compare.
    Smaller = the joints rotate less in total."""
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        total += float(np.linalg.norm(b - a))
    return total


@dataclass
class PlanResult:
    """Everything we measure about one planning run.

    (@dataclass is a Python shortcut: it writes the boring __init__ for us, so
    PlanResult(planner="RRT", success=True, ...) just stores those values.)
    """
    planner: str                         # e.g. "RRT*"
    success: bool                        # did it find a path?
    path: list = field(default_factory=list)    # list of poses (numpy arrays), start ... goal
    time_s: float = 0.0                  # total planning time (seconds)
    first_solution_s: float = float("nan")  # time when the FIRST path was found
    collision_checks: int = 0            # single-pose collision checks used ("work done")
    nodes_stored: int = 0                # poses kept in memory (our SPACE measure)
    iterations: int = 0                  # loop iterations (RRT/RRT*) or expansions (A*)
    peak_memory_kb: float = float("nan") # measured memory, only if asked for (see base.py)
    stop_reason: str = ""                # "goal reached", "time limit", "iteration limit", ...
    settings: dict = field(default_factory=dict)  # the settings the planner used
    # (time, cost) every time a better path was found -> "path cost vs time" graph
    cost_history: list = field(default_factory=list)
    # (time, nodes_stored, collision_checks) sampled during the search -> growth graphs
    progress: list = field(default_factory=list)
    search_log: object = None            # a SearchLog, or None when recording was off

    @property
    def path_cost(self):
        """Path length in radians (NaN if no path). @property lets you write
        result.path_cost without brackets, like a normal variable."""
        return path_length(self.path) if self.success else float("nan")

    def summary(self):
        """One human-readable line, e.g. for the GUI status bar."""
        if not self.success:
            return (f"{self.planner}: NO PATH ({self.stop_reason}) after {self.time_s:.2f} s, "
                    f"{self.nodes_stored:,} nodes, {self.collision_checks:,} collision checks")
        first = ""
        if self.first_solution_s == self.first_solution_s and self.first_solution_s < 0.95 * self.time_s:
            first = f" (first path at {self.first_solution_s:.2f} s)"   # x == x is False only for NaN
        return (f"{self.planner}: {self.time_s:.2f} s{first}, cost {self.path_cost:.2f} rad, "
                f"{len(self.path)} waypoints, {self.nodes_stored:,} nodes, "
                f"{self.collision_checks:,} collision checks")


class SearchLog:
    """A diary of the search, in the order things happened, for the GUI replay.

    nodes  : list of poses. A node's "index" is its position in this list.
    events : list of tuples, one per thing that happened:
        ("node",   child_index, parent_index)  a new pose joined the tree/grid
        ("reject", pose)                       a pose/move was tried but collided
        ("rewire", child_index, new_parent)    RRT* gave a node a cheaper parent
        ("path",   list_of_poses, cost)        a (better) path to the goal was found
    """

    def __init__(self):
        self.nodes = []
        self.events = []

    def add_node(self, pose, parent_index):
        """Record a new node and return its index."""
        self.nodes.append(np.array(pose, dtype=float))
        index = len(self.nodes) - 1
        self.events.append(("node", index, parent_index))
        return index

    def reject(self, pose):
        self.events.append(("reject", np.array(pose, dtype=float)))

    def rewire(self, child_index, new_parent_index):
        self.events.append(("rewire", child_index, new_parent_index))

    def found_path(self, path, cost):
        self.events.append(("path", [np.array(q) for q in path], cost))
