"""
robot_world.py -- the simulated world: the UR5e arm, the floor and the obstacles.

WHAT THIS FILE DOES
-------------------
It loads the robot and the obstacles into PyBullet and answers ONE question
for the planners:

        "Is this arm pose (or this straight move) collision-free?"

The planners (A*, RRT, RRT*) never call PyBullet themselves. They only call
    world.is_pose_free(q)          -> True / False
    world.is_motion_free(q1, q2)   -> True / False
That keeps the comparison FAIR: every algorithm pays exactly the same price for
a collision check, and every check is counted in `world.collision_checks`, so we
can compare algorithms by "work done" and not only by seconds (seconds depend on
how fast the computer is -- a Jetson is slower than a desktop PC).

WORDS USED EVERYWHERE IN THIS PROJECT
-------------------------------------
q (a "pose" or "configuration"):
    a numpy array of the 6 joint angles in RADIANS, in this order:
    [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]
    Example: np.array([0, -1.57, 0, -1.57, 0, 0])  (arm pointing straight up)
joint space / configuration space (C-space):
    the 6-D "map" whose points are poses q. The planners search in this space,
    not in normal x-y-z space.
tool tip / end effector:
    the end of the arm. Only used for drawing pictures.

PYTHON NOTES FOR BEGINNERS
--------------------------
- A "class" bundles data and functions. `world = RobotWorld()` creates one object.
- Functions inside a class are "methods"; their first argument `self` means
  "this particular object". `self.robot` is a variable stored on the object.
- `__init__` runs automatically when the object is created (setup code).
"""

import os
import numpy as np
import pybullet as p

# Path to the robot file, built so it works no matter which folder you run from.
#   __file__            = this file:  .../code_6dof_robot_pathplanning/pathplanning/robot_world.py
#   dirname twice       = go up two folders to the project folder
PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOT_URDF = os.path.join(PROJECT_FOLDER, "robots", "ur5e_simplified.urdf")

OBSTACLE_COLOR = (0.85, 0.30, 0.30, 0.9)   # red-ish (red, green, blue, opacity), each 0..1
FLOOR_COLOR = (0.85, 0.85, 0.85, 1.0)      # light grey


class RobotWorld:
    """The UR5e + floor + obstacles inside one PyBullet simulation."""

    def __init__(self, gui=False, edge_resolution=0.05, window_size=(1000, 750)):
        """
        gui             : True opens a 3-D window (used by the GUI).
                          False runs invisibly (much faster; used for planning & benchmarks).
        edge_resolution : when checking a straight move, test one pose every this many
                          radians (0.05 rad = about 3 degrees).
        """
        # Start PyBullet. It returns a "client id" -- a handle for THIS simulation.
        # We pass it to every PyBullet call so several simulations can exist at once
        # (the GUI uses one visible world for drawing and one invisible world for planning).
        if gui:
            w, h = window_size
            self.client = p.connect(p.GUI, options=f"--width={w} --height={h}")
        else:
            self.client = p.connect(p.DIRECT)
        self.gui = gui

        # Load the robot. useFixedBase=True bolts its base to the ground.
        self.robot = p.loadURDF(ROBOT_URDF, useFixedBase=True, physicsClientId=self.client)

        # The URDF has 7 joints: 6 rotating ("revolute") + 1 fixed joint for the tool tip.
        # Keep only the 6 rotating ones. getJointInfo(...)[2] is the joint type.
        n_joints = p.getNumJoints(self.robot, physicsClientId=self.client)
        self.joint_ids = []
        for j in range(n_joints):
            if p.getJointInfo(self.robot, j, physicsClientId=self.client)[2] == p.JOINT_REVOLUTE:
                self.joint_ids.append(j)
        self.tool_link = n_joints - 1          # the last link is "tool0" (the tool tip)
        self.dof = len(self.joint_ids)         # degrees of freedom = 6

        # Joint limits. The real UR5e allows +/-360 deg on most joints, but we clamp
        # every joint to +/-180 deg (+/-pi). Reason: A* lays a grid over joint space and
        # the grid must be finite; using the same limits for every planner keeps it fair.
        self.lower = np.full(self.dof, -np.pi)
        self.upper = np.full(self.dof, np.pi)

        self.edge_resolution = edge_resolution

        # A thin floor slab so the arm cannot swing through the ground.
        self.floor = self._make_box(center=(0, 0, -0.01), size=(3.0, 3.0, 0.02), color=FLOOR_COLOR)
        self.obstacle_ids = []                 # filled by set_obstacles()

        # Self-collision: which pairs of robot links should we test against each other?
        # Links are numbered -1 (the base), 0, 1, 2, ... Neighbouring links touch at their
        # joint by design (that would always look like a "collision"), so we only test
        # pairs that are at least 2 links apart.
        links = [-1] + list(range(n_joints))
        self.self_collision_pairs = []
        for i, a in enumerate(links):
            for b in links[i + 2:]:
                self.self_collision_pairs.append((a, b))

        # Counter of single-pose collision checks. Planners read it before and after
        # planning to know how many checks they used.
        self.collision_checks = 0

    # ------------------------------------------------------------------ obstacles
    def _make_box(self, center, size, color):
        """Create a fixed (non-moving) box and return its PyBullet id.
        center = (x, y, z) in meters, size = full (length, width, height) in meters."""
        half = [s / 2 for s in size]           # PyBullet wants HALF sizes
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color,
                                  physicsClientId=self.client)
        # mass 0 = static object
        return p.createMultiBody(0, col, vis, basePosition=center, physicsClientId=self.client)

    def set_obstacles(self, boxes):
        """Remove the old obstacles and add new ones.
        boxes = list of dictionaries like {"center": (x, y, z), "size": (sx, sy, sz)}."""
        for body in self.obstacle_ids:
            p.removeBody(body, physicsClientId=self.client)
        self.obstacle_ids = [self._make_box(b["center"], b["size"], OBSTACLE_COLOR) for b in boxes]

    # ------------------------------------------------------------------ poses
    def set_pose(self, q):
        """Teleport the arm to joint angles q (no physics, no motion -- just place it)."""
        for joint, angle in zip(self.joint_ids, q):
            p.resetJointState(self.robot, joint, float(angle), physicsClientId=self.client)

    def within_limits(self, q):
        """True if every joint angle is inside its allowed range."""
        return bool(np.all(q >= self.lower) and np.all(q <= self.upper))

    def random_pose(self, rng):
        """A random pose: every joint uniformly random between its limits (used by RRT/RRT*).
        rng is a numpy random generator; giving it a fixed "seed" makes runs repeatable."""
        return rng.uniform(self.lower, self.upper)

    # ------------------------------------------------------------------ collision checks
    def is_pose_free(self, q, clearance=0.0):
        """THE key function: True if pose q is inside the joint limits and the arm
        touches nothing (obstacles, floor, or itself).

        clearance (meters): also count it as blocked if the arm comes CLOSER than this
        to an obstacle or the floor. The planners use 0 (touching = blocked); path
        smoothing asks for a small safety gap (see smoothing.py).

        Every planner calls this thousands of times -- it is where most of the
        planning time goes.
        """
        if not self.within_limits(q):
            return False                       # out of range: not counted as a collision check
        self.collision_checks += 1
        self.set_pose(q)

        # Robot vs. obstacles and floor. getClosestPoints(a, b, d) returns the points
        # where the two bodies are closer than d meters (d = 0: where they touch).
        # An empty list means "not that close".
        for body in self.obstacle_ids + [self.floor]:
            for contact in p.getClosestPoints(self.robot, body, clearance,
                                              physicsClientId=self.client):
                # contact[3] = which robot link touched. Link -1 is the base, which sits on
                # the floor on purpose, so we ignore it.
                if contact[3] != -1:
                    return False

        # Robot vs. itself (e.g. the wrist hitting the base).
        for link_a, link_b in self.self_collision_pairs:
            if p.getClosestPoints(self.robot, self.robot, 0.0, link_a, link_b,
                                  physicsClientId=self.client):
                return False
        return True

    def is_motion_free(self, q_from, q_to, clearance=0.0):
        """True if moving in a straight line (in joint space) from q_from to q_to is
        collision-free.

        We cannot check infinitely many poses, so we check one pose every
        `edge_resolution` radians along the way. Example: if the biggest joint change
        is 1.0 rad and the resolution is 0.05 rad, we check 20 poses.
        q_from is NOT re-checked (the planner already knows it is free).

        A collision can still hide BETWEEN two checked poses: the arm can clip the
        corner of a box for a split second. `clearance` (meters, see is_pose_free)
        guards against that by keeping a gap at every checked pose (smoothing.py does
        this for the new moves it makes).
        """
        if not self.within_limits(q_to):
            return False
        biggest_change = np.max(np.abs(q_to - q_from))
        n_steps = max(1, int(np.ceil(biggest_change / self.edge_resolution)))
        for i in range(1, n_steps + 1):
            t = i / n_steps                                # fraction of the way: 0 < t <= 1
            if not self.is_pose_free(q_from + t * (q_to - q_from), clearance):
                return False                               # stop at the first blocked pose
        return True

    # ------------------------------------------------------------------ drawing helpers
    def tool_position(self, q):
        """(x, y, z) of the tool tip in meters when the arm is at pose q (forward kinematics)."""
        self.set_pose(q)
        state = p.getLinkState(self.robot, self.tool_link, computeForwardKinematics=True,
                               physicsClientId=self.client)
        return np.array(state[4])              # item [4] = world position of the link frame

    def tool_path(self, path, spacing=0.05):
        """Tool-tip points along a whole path, with extra points between waypoints
        (every `spacing` radians) so that curved tool motion is drawn smoothly."""
        if len(path) == 0:
            return np.zeros((0, 3))
        points = [self.tool_position(path[0])]
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / spacing)))
            for i in range(1, n + 1):
                points.append(self.tool_position(a + (i / n) * (b - a)))
        return np.array(points)

    def close(self):
        """Shut down this simulation."""
        if p.isConnected(self.client):
            p.disconnect(self.client)
