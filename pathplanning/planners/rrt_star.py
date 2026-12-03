"""
rrt_star.py -- RRT* ("RRT star", Karaman & Frazzoli, 2011).

THE IDEA: RRT + "tidying up the tree"
-------------------------------------
RRT* grows a tree exactly like RRT (sample -> nearest -> steer -> check), but adds
two extra steps that make paths SHORTER the longer it runs:

  CHOOSE BEST PARENT: instead of attaching q_new to the nearest node, look at all
      nodes within a radius r of q_new and attach it to the one that gives the
      cheapest total path from the start (cost-to-come), if that move is free.

  REWIRE: then look at those same nearby nodes again. If going THROUGH q_new would
      give one of them a cheaper route from the start, switch its parent to q_new
      (and update the costs of everything below it in the tree).

RRT* also does NOT stop at the first path: it keeps sampling until the iteration
or time limit ("anytime" algorithm), and the best path keeps improving. That is
why the "path cost vs. time" graph is interesting for RRT*.

THE NEIGHBOR RADIUS
    The theory says r should shrink as the tree grows:
        r = gamma * (log(n) / n) ^ (1/d)        (n = nodes, d = 6 joints)
    For a 6-joint arm, gamma from the theory is large (~5.5), so this formula gives
    r > 1 rad for any tree we can grow in a few seconds. Huge radii mean checking
    many long moves, so the radius is CAPPED at `max_radius`. In practice the cap is
    what you get -- mention this as a simplification in the report.

PROPERTIES
    probabilistically complete AND asymptotically optimal: as iterations -> infinity
    the path cost approaches the best possible.

COMPLEXITY (n = nodes)
    time  : O(n^2) with brute-force neighbor search (O(n) per iteration, plus a few
            extra edge checks per iteration for choose-parent and rewire);
            O(n log n) with a k-d tree
    space : O(n)
"""

import numpy as np

from .base import Planner
from .tree import Tree


class RRTStar(Planner):
    NAME = "rrt_star"
    LABEL = "RRT*"
    DESCRIPTION = "Random tree + rewiring; keeps improving the path until the limit (optimal in the limit)"
    SETTINGS = {
        "step_size": (0.2, "max distance (rad) the tree grows per iteration"),
        "goal_bias": (0.1, "chance (0..1) of sampling the goal instead of a random pose"),
        "goal_connect_distance": (0.5, "try to connect to the goal from nodes this close (rad)"),
        "max_iterations": (5000, "refinement budget: stop after this many iterations once a path exists (the time limit always applies)"),
        "gamma": (5.5, "neighbor-radius constant in r = gamma*(log n / n)^(1/6)"),
        "max_radius": (0.5, "cap on the neighbor radius (rad)"),
        "stop_at_first_solution": (False, "True = stop like RRT once any path is found"),
    }

    def neighbor_radius(self, n):
        """Radius used for choose-parent and rewire (see THE NEIGHBOR RADIUS above)."""
        d = self.world.dof
        r = self.settings["gamma"] * (np.log(n + 1) / (n + 1)) ** (1.0 / d)
        r = min(r, self.settings["max_radius"])
        return max(r, self.settings["step_size"])    # never smaller than one step

    def sample(self, start, goal, best_cost):
        """Pick the pose to grow toward. RRT*: the goal 10% of the time, otherwise a
        uniformly random pose. (Informed RRT* replaces only this method -- see
        informed_rrt_star.py. best_cost = cost of the best path so far, or infinity.)"""
        if self.rng.random() < self.settings["goal_bias"]:
            return goal
        return self.world.random_pose(self.rng)

    def search(self, start, goal):
        world = self.world
        s = self.settings
        tree = Tree(start)
        if self.log is not None:
            self.log.add_node(start, -1)

        goal_nodes = []          # nodes that can move straight to the goal
        best_cost = np.inf       # cost of the best path found so far

        while True:
            if self.out_of_time():
                break
            # max_iterations is the REFINEMENT budget: it only counts once a path exists.
            # Until then RRT* keeps searching up to the time limit, exactly like RRT does
            # (otherwise an unlucky random run could be cut off long before the time limit,
            # making RRT* look less reliable than RRT, which it is not).
            if self.iterations >= s["max_iterations"] and goal_nodes:
                self.stop_reason = "iteration limit"
                break
            self.iterations += 1

            # ---- 1-3. SAMPLE, NEAREST, STEER (same as RRT) ----
            sample = self.sample(start, goal, best_cost)
            i_nearest = tree.nearest(sample)
            q_new = self.steer(tree.poses[i_nearest], sample, s["step_size"])
            if not world.is_pose_free(q_new):
                if self.log is not None:
                    self.log.reject(q_new)
                continue

            # ---- 4. CHOOSE BEST PARENT among the nearby nodes ----
            near_ids, near_dist = tree.near(q_new, self.neighbor_radius(tree.size))
            # cost through each candidate = its cost-to-come + distance to q_new
            cost_via = [tree.cost[j] + d for j, d in zip(near_ids, near_dist)]
            best_parent = None
            for k in np.argsort(cost_via):            # cheapest candidate first
                j = int(near_ids[k])
                if world.is_motion_free(tree.poses[j], q_new):
                    best_parent = j                   # the first free one is the cheapest
                    break
            if best_parent is None:
                if self.log is not None:
                    self.log.reject(q_new)
                continue
            i_new = tree.add(q_new, best_parent)
            if self.log is not None:
                self.log.add_node(q_new, best_parent)   # diary numbers match tree numbers

            # ---- 5. REWIRE: does going through q_new help any neighbor? ----
            for j, d in zip(near_ids, near_dist):
                j = int(j)
                if j == best_parent:
                    continue
                if tree.cost[i_new] + d < tree.cost[j] - 1e-9 and \
                        world.is_motion_free(q_new, tree.poses[j]):
                    tree.change_parent(j, i_new)
                    if self.log is not None:
                        self.log.rewire(j, i_new)

            self.nodes_stored = tree.size
            self.report_progress()

            # ---- 6. GOAL: remember nodes that can reach the goal ----
            if self.distance(q_new, goal) <= s["goal_connect_distance"] and \
                    world.is_motion_free(q_new, goal):
                goal_nodes.append(i_new)

            # Best path so far = cheapest (cost-to-come + last hop to goal) over goal_nodes.
            # Re-checked every iteration because rewiring can make old goal nodes cheaper.
            if goal_nodes:
                totals = [tree.cost[i] + self.distance(tree.poses[i], goal) for i in goal_nodes]
                k = int(np.argmin(totals))
                if totals[k] < best_cost - 1e-9:
                    best_cost = totals[k]
                    self.report_solution(tree.path_to(goal_nodes[k]) + [goal])
                    if s["stop_at_first_solution"]:
                        break

        if not goal_nodes:
            return None
        totals = [tree.cost[i] + self.distance(tree.poses[i], goal) for i in goal_nodes]
        return tree.path_to(goal_nodes[int(np.argmin(totals))]) + [goal]
