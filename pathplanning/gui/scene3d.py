"""
scene3d.py -- everything that is DRAWN in the PyBullet 3-D window.

The control panel (app.py) decides WHAT to show; this file knows HOW to show it:
    - the real arm (tinted red when it is in collision)
    - two see-through "ghost" arms: BLUE = start pose, RED = goal pose
    - small spheres at the start (blue) and goal (red) tool tips
    - the search tree (thin orange lines between tool-tip positions)
    - rejected tries (small crimson dots)
    - the path of the tool tip (thick green line), and the other path (raw or smoothed)
      thin and pale
    - one line of text floating above the robot (planner, time, cost)

PyBullet "debug items" (lines, points, text) are the cheap way to draw extra things.
Each one gets an id number; we keep the ids so we can remove or replace them later.
"""

import numpy as np
import pybullet as p

from ..robot_world import RobotWorld, ROBOT_URDF

COLLISION_TINT = [1.0, 0.1, 0.1, 1.0]
START_GHOST = [0.15, 0.35, 0.95, 0.30]
GOAL_GHOST = [0.95, 0.20, 0.20, 0.30]
TREE_RGB = [0.95, 0.62, 0.15]
REJECT_RGB = [0.75, 0.05, 0.25]
PATH_RGB = [0.07, 0.6, 0.17]
RAW_PATH_RGB = [0.55, 0.8, 0.55]


class Scene3D:
    def __init__(self, window_size=(960, 720)):
        # The visible world. (Planning happens in a separate, invisible world, so the
        # arm on screen does not jump around while the planner tests poses.)
        self.world = RobotWorld(gui=True, window_size=window_size)
        self.client = self.world.client
        c = self.client
        # Hide PyBullet's own side panels (the empty camera previews and slider panel)
        # -- all controls live in our control panel instead.
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=c)
        # Stop PyBullet's built-in keyboard shortcuts (e.g. 'w' = wireframe) from
        # clashing with ours.
        p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0, physicsClientId=c)
        p.resetDebugVisualizerCamera(1.7, 50, -28, [0.15, 0.0, 0.35], physicsClientId=c)

        # Remember the arm's normal colors so we can undo the red collision tint.
        self.normal_colors = {}
        for shape in p.getVisualShapeData(self.world.robot, physicsClientId=c):
            self.normal_colors[shape[1]] = shape[7]       # [1] = link index, [7] = rgba
        self.tinted = False

        # Ghost arms: extra copies of the robot that are see-through and collide with nothing.
        self.start_ghost = self._make_ghost(START_GHOST)
        self.goal_ghost = self._make_ghost(GOAL_GHOST)
        # Marker spheres at the start and goal tool tips (visual only, no collision).
        self.start_marker = self._make_sphere([0.15, 0.35, 0.95, 1])
        self.goal_marker = self._make_sphere([0.95, 0.2, 0.2, 1])

        self.tree_ids = {}          # node number -> debug line id
        self.reject_ids = []
        self.path_ids = []
        self.raw_path_ids = []
        self.text_id = -1
        self.text = ""
        self.text_visible = True    # the "text label in 3-D view" checkbox

    # ------------------------------------------------------------------ setup helpers
    def _make_ghost(self, rgba):
        c = self.client
        ghost = p.loadURDF(ROBOT_URDF, useFixedBase=True, physicsClientId=c)
        for link in range(-1, p.getNumJoints(ghost, physicsClientId=c)):
            p.changeVisualShape(ghost, link, rgbaColor=rgba, physicsClientId=c)
            p.setCollisionFilterGroupMask(ghost, link, 0, 0, physicsClientId=c)
        return ghost

    def _make_sphere(self, rgba, radius=0.025):
        c = self.client
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=rgba, physicsClientId=c)
        return p.createMultiBody(0, -1, vis, basePosition=[0, 0, -1], physicsClientId=c)

    def connected(self):
        """False once the user closes the PyBullet window."""
        return p.isConnected(self.client)

    # ------------------------------------------------------------------ arm & ghosts
    def show_arm(self, q, check_collision=True):
        """Put the real arm at pose q. If check_collision, tint it red when it collides.
        Returns True if the pose is collision-free (or not checked)."""
        free = self.world.is_pose_free(q) if check_collision else True
        self.world.set_pose(q)
        if free == self.tinted:                   # only recolor when the state changes
            for link, rgba in self.normal_colors.items():
                p.changeVisualShape(self.world.robot, link, rgbaColor=rgba if free else COLLISION_TINT,
                                    physicsClientId=self.client)
            self.tinted = not free
        return free

    def set_start_goal(self, start, goal, start_xyz, goal_xyz, ghosts_visible):
        """Move the ghost arms and marker spheres to the start and goal poses."""
        c = self.client
        for ghost, q in [(self.start_ghost, start), (self.goal_ghost, goal)]:
            for joint, angle in zip(self.world.joint_ids, q):
                p.resetJointState(ghost, joint, float(angle), physicsClientId=c)
        self.set_ghosts_visible(ghosts_visible)
        p.resetBasePositionAndOrientation(self.start_marker, start_xyz, [0, 0, 0, 1], physicsClientId=c)
        p.resetBasePositionAndOrientation(self.goal_marker, goal_xyz, [0, 0, 0, 1], physicsClientId=c)

    def set_ghosts_visible(self, visible):
        """Show or hide the ghost arms (hiding = make them fully transparent)."""
        c = self.client
        for ghost, rgba in [(self.start_ghost, START_GHOST), (self.goal_ghost, GOAL_GHOST)]:
            color = rgba if visible else [0, 0, 0, 0]
            for link in range(-1, p.getNumJoints(ghost, physicsClientId=c)):
                p.changeVisualShape(ghost, link, rgbaColor=color, physicsClientId=c)

    # ------------------------------------------------------------------ debug drawings
    def clear_drawings(self):
        """Remove every line, dot and text we drew (not the arms or obstacles)."""
        # Dots drawn with addUserDebugPoints are removed one batch at a time first,
        # because removeAllUserDebugItems does not always remove them.
        for i in self.reject_ids:
            p.removeUserDebugItem(i, physicsClientId=self.client)
        p.removeAllUserDebugItems(physicsClientId=self.client)
        self.tree_ids, self.reject_ids, self.path_ids, self.raw_path_ids = {}, [], [], []
        self.text_id = -1
        self.set_text(self.text)

    def set_text(self, text):
        """The line of text floating above the robot. (It is placed in the 3-D world, so
        it can move off-screen when the camera turns; the control panel's Path info box
        always shows the same numbers.)"""
        self.text = text
        shown = text if self.text_visible else ""
        self.text_id = p.addUserDebugText(shown, [-0.3, 0, 1.3], [0.1, 0.1, 0.1], 1.3,
                                          replaceItemUniqueId=self.text_id, physicsClientId=self.client)

    def draw_tree_node(self, node, segment, max_lines):
        """Draw (or redraw after RRT* rewiring) the line from a node's parent to the node.
        At most `max_lines` lines are drawn in 3-D (thousands of 3-D lines get slow);
        the flat view always shows everything."""
        if segment is None:
            return
        a, b = segment
        if node in self.tree_ids:
            p.addUserDebugLine(a, b, TREE_RGB, 1, replaceItemUniqueId=self.tree_ids[node],
                               physicsClientId=self.client)
        elif len(self.tree_ids) < max_lines:
            self.tree_ids[node] = p.addUserDebugLine(a, b, TREE_RGB, 1, physicsClientId=self.client)

    def draw_rejects(self, points):
        """Draw a batch of rejected tool positions as dots (one call for many dots)."""
        if len(points) == 0:
            return
        pts = [list(map(float, q)) for q in points]
        self.reject_ids.append(p.addUserDebugPoints(pts, [REJECT_RGB] * len(pts), 3,
                                                    physicsClientId=self.client))

    def draw_path(self, points, pale=False):
        """Replace the green tool-path line (pale=True: the thin pale 'other path' line)."""
        old = self.raw_path_ids if pale else self.path_ids
        for i in old:
            p.removeUserDebugItem(i, physicsClientId=self.client)
        new = []
        color, width = (RAW_PATH_RGB, 1.5) if pale else (PATH_RGB, 3)
        for a, b in zip(points[:-1], points[1:]):
            new.append(p.addUserDebugLine(a, b, color, width, physicsClientId=self.client))
        if pale:
            self.raw_path_ids = new
        else:
            self.path_ids = new

    def pause_rendering(self, paused):
        """Pause / resume drawing frames. While rendering runs, EVERY PyBullet drawing call
        waits for the next frame (~17 ms per line on a slow computer!); while paused, the
        same call takes ~0.06 ms. So we pause, make all of this tick's changes, resume.
        Calls can be nested: rendering resumes when the outermost pause ends."""
        self._pause_depth = getattr(self, "_pause_depth", 0) + (1 if paused else -1)
        self._pause_depth = max(self._pause_depth, 0)
        if paused and self._pause_depth == 1:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=self.client)
        elif not paused and self._pause_depth == 0:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.client)

    def keyboard_events(self):
        """Keys pressed in the 3-D window since the last call: a list of key codes."""
        events = p.getKeyboardEvents(physicsClientId=self.client)
        return [key for key, state in events.items() if state & p.KEY_WAS_TRIGGERED]

    def close(self):
        self.world.close()
