"""
informed_rrt_star.py -- Informed RRT* (Gammell, Srinivasa & Barfoot, 2014).

WHY IT EXISTS (what our RRT* results showed)
--------------------------------------------
Plain RRT* samples the WHOLE 6-D joint space (+/-180 deg on every joint). Once it has
a path, the chance that a random sample lands close enough to that path to shorten it
is tiny in 6-D (roughly 1 in 100,000 per iteration here), so in practice RRT* almost
never improves its first path within a few thousand iterations.

THE FIX: "only throw darts where they can help"
-----------------------------------------------
Suppose the best path so far costs c_best. Any pose q that could be on a SHORTER path
must satisfy
        distance(start, q) + distance(q, goal) < c_best
(the straight lines through q are the cheapest way to visit q). Those poses form an
ELLIPSOID with the start and goal as its two focal points. So once a path exists,
Informed RRT* samples only inside that ellipsoid. As the path gets shorter, the
ellipsoid shrinks and the search focuses even more.

Before the first path is found it behaves exactly like RRT*.

This file is also an example of how to add a planner by changing ONE method:
it inherits everything from RRTStar and only replaces sample().
"""

import numpy as np

from .rrt_star import RRTStar


class InformedRRTStar(RRTStar):
    NAME = "informed_rrt_star"
    LABEL = "Informed RRT*"
    DESCRIPTION = "RRT* that, after the first path, samples only where a shorter path is possible"
    SETTINGS = dict(RRTStar.SETTINGS)          # same settings as RRT*

    def sample(self, start, goal, best_cost):
        if not np.isfinite(best_cost):         # no path yet -> exactly like RRT*
            return super().sample(start, goal, best_cost)
        # Keep trying until the ellipsoid sample is inside the joint limits.
        for _ in range(100):
            q = self.sample_ellipsoid(start, goal, best_cost)
            if self.world.within_limits(q):
                return q
        return super().sample(start, goal, best_cost)

    def sample_ellipsoid(self, start, goal, c_best):
        """A uniformly random point inside the ellipsoid with foci start and goal whose
        "string length" is c_best. Recipe:
          1. pick a random point in a unit ball (6-D),
          2. stretch it: c_best/2 along the start->goal axis, r_other on every other axis,
          3. rotate the stretched ball so its long axis points from start to goal,
          4. move it so its center is halfway between start and goal."""
        d = len(start)
        c_min = float(np.linalg.norm(goal - start))       # the straight-line (best possible) cost
        center = (start + goal) / 2.0
        # 1. uniform point in the unit ball: random direction * radius^(1/d)
        x = self.rng.normal(size=d)
        x *= self.rng.random() ** (1.0 / d) / np.linalg.norm(x)
        # 2. stretch (radii of the ellipsoid)
        r_long = c_best / 2.0
        r_other = np.sqrt(max(c_best ** 2 - c_min ** 2, 0.0)) / 2.0
        x = x * np.array([r_long] + [r_other] * (d - 1))
        # 3. rotate: build a rotation whose first column is the start->goal direction
        #    (a "Householder reflection" maps the first axis onto that direction).
        a = (goal - start) / max(c_min, 1e-12)
        e1 = np.zeros(d)
        e1[0] = 1.0
        v = e1 - a
        if np.linalg.norm(v) > 1e-12:
            v /= np.linalg.norm(v)
            x = x - 2.0 * v * np.dot(v, x)
        # 4. shift to the center
        return center + x
