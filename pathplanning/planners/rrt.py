"""
rrt.py -- RRT, the Rapidly-exploring Random Tree (LaValle, 1998).

THE IDEA (think "throwing darts")
---------------------------------
Instead of a grid, grow a TREE of collision-free poses outward from the start by
random sampling. Every loop iteration:

  1. SAMPLE  : pick a random pose. 10% of the time ("goal bias") pick the goal
               itself instead, which pulls the tree toward the goal.
  2. NEAREST : find the tree node closest to that sample.
  3. STEER   : take a step of at most `step_size` radians from that node toward
               the sample -> the new pose q_new.
  4. CHECK   : if the move nearest -> q_new is collision-free, add q_new to the tree
               (its parent is the nearest node). Otherwise throw it away.
  5. GOAL?   : if q_new is close to the goal and can move straight to it, done.

RRT stops at its FIRST path. It is fast, but the path is usually zig-zaggy and
long, because each node simply attaches to whatever was nearest (RRT* fixes this).

PROPERTIES
    probabilistically complete: if a path exists, the chance of finding it goes to
    100% as the number of iterations grows. NOT optimal.

COMPLEXITY (n = number of nodes in the tree)
    time  : O(n^2) with brute-force nearest neighbor (O(n) per iteration);
            O(n log n) with a k-d tree
    space : O(n)
"""

from .base import Planner
from .tree import Tree


class RRT(Planner):
    NAME = "rrt"
    LABEL = "RRT"
    DESCRIPTION = "Random tree, stops at the first path (fast, not optimal)"
    SETTINGS = {
        "step_size": (0.2, "max distance (rad) the tree grows per iteration"),
        "goal_bias": (0.1, "chance (0..1) of sampling the goal instead of a random pose"),
        "goal_connect_distance": (0.5, "try to connect to the goal from nodes this close (rad)"),
        "max_iterations": (100000, "stop after this many iterations"),
    }

    def search(self, start, goal):
        world = self.world
        s = self.settings
        tree = Tree(start)
        if self.log is not None:
            self.log.add_node(start, -1)        # node 0 in the diary = the start

        for _ in range(s["max_iterations"]):    # "_" = we don't need the loop counter
            if self.out_of_time():
                return None
            self.iterations += 1

            # 1. SAMPLE (rng.random() is a random number between 0 and 1)
            if self.rng.random() < s["goal_bias"]:
                sample = goal
            else:
                sample = world.random_pose(self.rng)

            # 2. NEAREST and 3. STEER
            i_near = tree.nearest(sample)
            q_near = tree.poses[i_near]
            q_new = self.steer(q_near, sample, s["step_size"])

            # 4. CHECK the move; skip to the next iteration if it collides
            if not world.is_motion_free(q_near, q_new):
                if self.log is not None:
                    self.log.reject(q_new)
                continue
            i_new = tree.add(q_new, i_near)
            if self.log is not None:
                self.log.add_node(q_new, i_near)
            self.nodes_stored = tree.size
            self.report_progress()

            # 5. GOAL? (close enough, and the last straight move is collision-free)
            if self.distance(q_new, goal) <= s["goal_connect_distance"] and \
                    world.is_motion_free(q_new, goal):
                path = tree.path_to(i_new) + [goal]
                self.report_solution(path)
                return path

        self.stop_reason = "iteration limit"
        return None
