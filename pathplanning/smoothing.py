"""
smoothing.py -- make a planner's path shorter and smoother AFTER planning.

WHY
---
Raw planner paths are jagged: RRT zig-zags because every node is a random step, and
A* makes "staircases" because it moves one joint at a time. Smoothing is a cheap
post-processing step that fixes most of that. It works the same for EVERY planner,
because it only needs the path and the collision checker.

Two steps (pick them with the `method` argument):

  1. SHORTCUT ("pull the string tight")
     Densify the path (a point every 0.1 rad), then walk along it: from the current
     point, find the FARTHEST later point we can reach in a straight, collision-free
     move, jump there, repeat. Everything in between is thrown away.
     Result: a few long straight moves with sharp corners.

  2. ROUND CORNERS (Chaikin's corner cutting)
     At every corner, cut it off: replace the corner by two points, 1/4 of the way
     back along each neighbouring segment, but only if the new short "chord" between
     them is collision-free (if not, try a smaller 1/8 or 1/16 cut; if every cut
     collides, the corner stays). Repeat a few rounds and
     the corners become smooth curves made of many short segments.
     That is why a smoothed path has MANY waypoints: the GUI therefore lets the arm
     slide continuously along the path instead of jumping waypoint to waypoint.

Every move of the returned path is collision-checked exactly as it is (not just
"it lies on an old free move": the checker tests poses every 0.05 rad, so a piece of a
free move is re-tested at new spots). The smoothed path is never longer than the raw one.

SAFETY GAP ("clearance", default 1 cm)
--------------------------------------
The collision checker only tests one pose every 0.05 rad, and the arm can clip the
corner of a box BETWEEN two tested poses for a split second. Raw planner paths rarely
do that (they are made of short random steps), but shortcutting does: "pulling the
string tight" makes long straight moves that skim right past obstacle corners -- exactly
where such a hidden collision can be.
So smoothing asks for more than "not touching": every tested pose of a new move must
stay at least `clearance` meters away from obstacles and the floor. Then the arm would
have to move that far between two tested poses to hit anything.
Two exceptions keep smoothing from giving up in tight spots:
  * the END pose of a move only has to be collision-free -- it is a waypoint and may
    sit in a tight spot (the shelf goal pose is only ~2 mm from the shelf);
  * a move that lies ON the original path keeps the normal "not touching" test: the
    planner already accepted it, and sometimes there is no room for anything else.
So in a tight spot the smoothed path simply follows the raw path, and it smooths
everywhere else.
(Self-collision keeps the normal "not touching" test: some arm links sit within a
few millimeters of each other by design.)

methods: "none", "shortcut", "shortcut+round"

COMPLEXITY (m = points after densifying, k = rounding passes)
    shortcut : O(m^2) straight-move checks in the worst case (usually ~m)
    round    : O(m * 2^k) chord checks
"""

import time
import numpy as np

from .results import path_length

METHODS = ["none", "shortcut", "shortcut+round"]
DEFAULT_CLEARANCE = 0.01      # meters (1 cm) -- see "SAFETY GAP" above


def lies_on_segment(x, p, q, tol=1e-9):
    """True if point x lies on the straight segment p -> q (in joint space)."""
    d = q - p
    length2 = float(np.dot(d, d))
    if length2 == 0.0:
        return bool(np.linalg.norm(x - p) <= tol)
    t = float(np.dot(x - p, d)) / length2          # where x projects onto the segment
    if t < -tol or t > 1 + tol:
        return False
    return bool(np.linalg.norm(p + t * d - x) <= tol)


class MoveChecker:
    """Decides whether one straight move a -> b is allowed in the smoothed path.

      * A move that lies ON the original (raw) path: normal check ("not touching").
        The planner already accepted that move, and near tight spots smoothing may
        have no choice but to keep it.
      * Any NEW move (a shortcut or a rounded corner): every tested pose on the way
        must keep the safety gap. Only the END pose just has to be collision-free:
        it is a waypoint, and it may sit in a tight spot (like the shelf goal).
    """

    def __init__(self, world, raw_path, clearance):
        self.world = world
        self.raw = [np.array(q, dtype=float) for q in raw_path]
        self.clearance = clearance

    def on_raw_path(self, a, b):
        return any(lies_on_segment(a, p, q) and lies_on_segment(b, p, q)
                   for p, q in zip(self.raw[:-1], self.raw[1:]))

    def __call__(self, a, b):
        world = self.world
        if self.clearance <= 0 or self.on_raw_path(a, b):
            return world.is_motion_free(a, b)
        # Same stepping as RobotWorld.is_motion_free, but with the gap on the way.
        if not world.within_limits(b):
            return False
        n_steps = max(1, int(np.ceil(np.max(np.abs(b - a)) / world.edge_resolution)))
        for i in range(1, n_steps):
            if not world.is_pose_free(a + (i / n_steps) * (b - a), self.clearance):
                return False
        return world.is_pose_free(b)


def densify(path, spacing):
    """Add points along each segment so no two neighbours are more than `spacing` apart."""
    points = [np.array(path[0], dtype=float)]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        for i in range(1, n + 1):
            points.append(a + (i / n) * (b - a))
    return points


def shortcut(move_ok, path, spacing=0.1):
    """Greedy shortcutting: from each kept point, jump to the farthest point that can be
    reached in a straight allowed move. move_ok = a MoveChecker."""
    points = densify(path, spacing)
    result = [points[0]]
    i = 0
    last = len(points) - 1
    while i < last:
        # Try the farthest point first, then closer ones. The neighbour (i + 1) is
        # normally reachable because it lies on the original (collision-free) path.
        for j in range(last, i, -1):
            if move_ok(points[i], points[j]):
                result.append(points[j])
                i = j
                break
        else:
            # Not even the next point checked out (the original path only just grazed
            # past an obstacle between its check points). Keep the original step.
            result.append(points[i + 1])
            i += 1
    return result


def all_moves_ok(move_ok, path):
    """True if every straight move of the path is allowed."""
    return all(move_ok(a, b) for a, b in zip(path[:-1], path[1:]))


def round_corners(move_ok, path, passes=4, cut=0.25):
    """Chaikin corner cutting with collision checks (see the top of this file)."""
    path = [np.array(q, dtype=float) for q in path]
    for _ in range(passes):
        if len(path) < 3:
            break
        new_path = [path[0]]
        for k in range(1, len(path) - 1):
            a, c, b = path[k - 1], path[k], path[k + 1]
            # Try a 1/4 cut first; near obstacles a big cut may collide, so also try
            # smaller cuts (1/8, 1/16) that stay closer to the original corner.
            for fraction in (cut, cut / 2, cut / 4):
                q1 = c + fraction * (a - c)     # a bit back toward the previous point
                q2 = c + fraction * (b - c)     # a bit toward the next point
                # Check the move INTO q1 and the new chord q1-q2. (The collision check
                # tests poses every 0.05 rad, so even a piece of an old "free" move must
                # be re-checked: its test poses land in different places.)
                if move_ok(new_path[-1], q1) and move_ok(q1, q2):
                    new_path.extend([q1, q2])
                    break
            else:
                new_path.append(c)          # every cut would hit something: keep the corner
        new_path.append(path[-1])
        # Accept this round only if EVERY move of the new path is allowed;
        # otherwise keep the previous (fully checked) path and stop rounding.
        if not all_moves_ok(move_ok, new_path):
            break
        path = new_path
    return path


def smooth_path(world, path, method="shortcut+round", clearance=DEFAULT_CLEARANCE):
    """Smooth a path. Returns (new_path, info) where info has the time used, the
    collision checks used and the cost before and after.
    clearance = safety gap in meters (see the top of this file); 0 turns it off."""
    info = {"method": method, "raw_cost": path_length(path), "time_s": 0.0, "checks": 0,
            "clearance": clearance}
    if method == "none" or len(path) < 3:
        info["cost"] = info["raw_cost"]
        return [np.array(q) for q in path], info
    if method not in METHODS:
        raise ValueError(f"unknown smoothing method '{method}', choose from {METHODS}")

    checks_before = world.collision_checks
    t0 = time.perf_counter()
    move_ok = MoveChecker(world, path, clearance)
    new_path = shortcut(move_ok, path)
    if method == "shortcut+round":
        new_path = round_corners(move_ok, new_path)
    info["cost"] = path_length(new_path)
    # Safety net: never return something longer, or something that fails the check.
    if info["cost"] > info["raw_cost"] or not all_moves_ok(move_ok, new_path):
        new_path, info["cost"] = [np.array(q) for q in path], info["raw_cost"]
    info["time_s"] = time.perf_counter() - t0
    info["checks"] = world.collision_checks - checks_before
    return new_path, info
