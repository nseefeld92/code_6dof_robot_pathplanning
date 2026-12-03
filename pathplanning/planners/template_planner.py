"""
template_planner.py -- a COPY-ME example showing how to write a new planner.

This example ("Straight line") is the simplest possible planner: it just tries to
move in a straight line from start to goal. It succeeds in the empty scene and fails
as soon as something is in the way -- a nice sanity check / baseline.

TO MAKE YOUR OWN PLANNER
  1. Copy this file to a new name, e.g. planners/rrt_connect.py
  2. Rename the class, and change NAME / LABEL / DESCRIPTION / SETTINGS
  3. Write your algorithm inside search()
  4. Register it: add ("rrt_connect", "RRTConnect"), to REGISTER in planners/__init__.py

WHAT YOU GET FOR FREE FROM THE Planner PARENT CLASS (see base.py)
  self.world.is_pose_free(q)          is pose q collision-free?
  self.world.is_motion_free(q1, q2)   is the straight move q1 -> q2 collision-free?
  self.world.random_pose(self.rng)    a random pose inside the joint limits
  self.settings["name"]               the value of one of your SETTINGS
  self.out_of_time()                  call once per loop; True = stop now (time limit / Cancel)
  self.report_solution(path)          call whenever you find a (better) path
  self.report_progress()              call once per loop (feeds the growth graphs)
  self.nodes_stored = ...             how many poses you keep in memory (space measure)
  self.iterations += 1                count your loop iterations
  self.steer(q_from, q_to, max_step)  step from q_from toward q_to by at most max_step
  self.log                            the GUI diary, or None when not recording:
                                         if self.log is not None:
                                             i = self.log.add_node(q, parent_index)
                                             self.log.reject(q)
  Timing, collision-check counting, memory measuring and building the PlanResult are
  all done for you.
"""

from .base import Planner


class StraightLine(Planner):
    NAME = "straight_line"
    LABEL = "Straight line"
    DESCRIPTION = "Example planner: tries only the direct move (template for new planners)"
    USES_RANDOMNESS = False   # deterministic: same result every run
    SETTINGS = {
        # "my_setting": (default_value, "help text shown in the GUI"),
    }

    def search(self, start, goal):
        self.iterations = 1
        self.nodes_stored = 2
        if self.log is not None:
            self.log.add_node(start, -1)

        if self.world.is_motion_free(start, goal):
            path = [start, goal]
            if self.log is not None:
                self.log.add_node(goal, 0)
            self.report_solution(path)
            return path

        if self.log is not None:
            self.log.reject(goal)
        self.stop_reason = "straight move is blocked"
        return None
