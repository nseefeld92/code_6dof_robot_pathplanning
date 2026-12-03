"""
base.py -- the parent class every planner is built on.

WHY A PARENT CLASS?
-------------------
All planners need the same boring bookkeeping: start a stopwatch, enforce the
time limit, count collision checks, remember when the first path was found,
package everything into a PlanResult, ... That code lives HERE, once.

A new planner only has to:
  1. say `class MyPlanner(Planner):`   ("MyPlanner is a kind of Planner")
  2. fill in NAME, LABEL, DESCRIPTION and SETTINGS
  3. write ONE method:  search(self, start, goal)  that returns a path (a list of
     poses from start to goal) or None if it failed.
Inside search() it can use the helpers below: self.out_of_time(),
self.report_solution(path), self.report_progress(), self.steer(...), self.log, ...

This "the parent runs the show and calls the child's search()" idea is called
the TEMPLATE METHOD pattern.
"""

import time
import tracemalloc
import numpy as np

from ..results import PlanResult, SearchLog, path_length


class Planner:
    NAME = "base"           # short id used on the command line, e.g. "rrt_star"
    LABEL = "Base"          # pretty name used in plots and the GUI, e.g. "RRT*"
    DESCRIPTION = ""        # one line shown in the GUI
    # Tunable settings: {name: (default value, help text)}. The GUI automatically shows
    # an input box for each one, and the benchmark lets you change them from the
    # command line. The type of the default (int / float / bool) is the type used.
    SETTINGS = {}
    # Does the planner use random numbers? A* does not (same answer every run), so the
    # benchmark runs it only once per scenario instead of once per trial.
    USES_RANDOMNESS = True

    def __init__(self, world, time_limit=30.0, seed=0, record_search=False, **settings):
        """
        world         : the RobotWorld used for collision checks.
        time_limit    : give up after this many seconds.
        seed          : random seed (same seed -> same result, for repeatable experiments).
        record_search : True = keep a SearchLog diary for the GUI animation.
        **settings    : any of the names in SETTINGS, e.g. step_size=0.3
                        (** collects "name=value" arguments into a dictionary).
        """
        self.world = world
        self.time_limit = float(time_limit)
        self.seed = seed
        self.rng = np.random.default_rng(seed)        # our own random number generator
        self.record_search = record_search
        self.cancel_requested = False                 # the GUI sets this to stop early

        # Start from the defaults, then overwrite with whatever the caller passed in.
        self.settings = {}
        for name, (default, _help_text) in self.SETTINGS.items():
            value = settings.pop(name, default)       # pop = take it out of the dictionary
            self.settings[name] = type(default)(value)  # e.g. float("0.3") -> 0.3
        if settings:                                  # anything left over is a typo
            raise ValueError(f"{self.LABEL} has no setting(s) {list(settings)}; "
                             f"valid settings are {list(self.SETTINGS)}")

    # ======================================================================
    # The method the benchmark and GUI call. Child classes do NOT change this.
    # ======================================================================
    def plan(self, start, goal, measure_memory=False):
        """Plan a path from pose `start` to pose `goal`. Returns a PlanResult.

        measure_memory=True also measures peak memory with Python's `tracemalloc`.
        That makes Python noticeably slower, so it is off by default and the
        benchmark only uses it when you ask for --memory.
        """
        start = np.array(start, dtype=float)
        goal = np.array(goal, dtype=float)

        # Reset the bookkeeping for this run.
        self.log = SearchLog() if self.record_search else None
        self.first_solution_s = float("nan")
        self.cost_history = []           # (time, cost) each time a better path is found
        self.progress = []               # (time, nodes_stored, collision_checks)
        self.nodes_stored = 0            # child planners keep this up to date
        self.iterations = 0              # child planners keep this up to date
        self.stop_reason = ""
        self._last_progress_time = -1.0

        # A planner can't do anything if the start or goal itself is blocked.
        if not self.world.is_pose_free(start) or not self.world.is_pose_free(goal):
            return PlanResult(self.LABEL, False, stop_reason="start or goal pose is in collision",
                              settings=dict(self.settings))

        if measure_memory:
            tracemalloc.start()
        self._checks_at_start = self.world.collision_checks
        self._t0 = time.perf_counter()           # start the stopwatch (precise clock)

        path = self.search(start, goal)          # <-- the actual algorithm (child class)

        elapsed = self.elapsed()
        peak_kb = float("nan")
        if measure_memory:
            peak_kb = tracemalloc.get_traced_memory()[1] / 1024.0   # [1] = peak bytes
            tracemalloc.stop()

        self.report_progress(force=True)         # one last sample at the very end
        success = path is not None and len(path) > 0
        if success and not self.stop_reason:
            self.stop_reason = "goal reached"
        return PlanResult(
            planner=self.LABEL,
            success=success,
            path=[np.array(q) for q in path] if success else [],
            time_s=elapsed,
            first_solution_s=self.first_solution_s,
            collision_checks=self.world.collision_checks - self._checks_at_start,
            nodes_stored=self.nodes_stored,
            iterations=self.iterations,
            peak_memory_kb=peak_kb,
            stop_reason=self.stop_reason,
            settings=dict(self.settings),
            cost_history=list(self.cost_history),
            progress=list(self.progress),
            search_log=self.log,
        )

    def search(self, start, goal):
        """Child classes write this. Return a list of poses (start ... goal) or None."""
        raise NotImplementedError("every planner must define search(start, goal)")

    # ======================================================================
    # Helpers child planners can use
    # ======================================================================
    def elapsed(self):
        """Seconds since planning started."""
        return time.perf_counter() - self._t0

    def out_of_time(self):
        """True if the time limit is used up (or the GUI pressed Cancel).
        Call this once per loop iteration."""
        if self.cancel_requested:
            self.stop_reason = "cancelled"
            return True
        if self.elapsed() > self.time_limit:
            self.stop_reason = "time limit"
            return True
        return False

    def report_solution(self, path):
        """Call this every time the search finds a path (or a BETTER path).
        It remembers the first-solution time and builds the cost-vs-time history."""
        cost = path_length(path)
        now = self.elapsed()
        if not self.cost_history:                # empty list = this is the first solution
            self.first_solution_s = now
        if not self.cost_history or cost < self.cost_history[-1][1] - 1e-9:
            self.cost_history.append((now, cost))
            if self.log is not None:
                self.log.found_path(path, cost)

    def report_progress(self, force=False):
        """Sample (time, nodes stored, collision checks) about 20 times a second.
        These samples make the "how does work grow with tree size" graphs."""
        now = self.elapsed()
        if force or now - self._last_progress_time >= 0.05:
            checks = self.world.collision_checks - self._checks_at_start
            self.progress.append((now, self.nodes_stored, checks))
            self._last_progress_time = now

    @staticmethod
    def distance(a, b):
        """Straight-line distance between two poses in joint space (radians).
        (@staticmethod = a plain function that lives inside the class; no `self` needed.)"""
        return float(np.linalg.norm(b - a))

    @staticmethod
    def steer(q_from, q_toward, max_step):
        """Move from q_from toward q_toward, but at most `max_step` radians.
        If q_toward is closer than max_step, just return q_toward."""
        d = float(np.linalg.norm(q_toward - q_from))
        if d <= max_step:
            return np.array(q_toward, dtype=float)
        return q_from + (q_toward - q_from) * (max_step / d)
